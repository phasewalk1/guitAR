"""Extract diverse keyframes from recorded `.mp4` clips, auto-propose 8 keypoints via ONNX,
and refine with a fast interactive OpenCV click-to-nudge GUI (or `--auto-only` headless mode).

Outputs canonical labels ready for `ml/finetune_real.py`:
  - `<out-dir>/frames/kf_000.png` ... extracted keyframes
  - `<out-dir>/keyframes_labels.json` — full-resolution pixel coordinates, visibility (`0/1/2`),
    source video & frame index metadata
  - `<out-dir>/keyframes_labels.npz` — letterboxed `(N, 192, 320, 3)` uint8 RGB arrays +
    normalized `kps_norm (N, 8, 2)` + `vis (N, 8)` ready for mixed-batch fine-tuning

Interactive GUI controls:
  - Keys `0`–`7`      : Select keypoint KP0..KP7 (Nut/F5/F12/F17 Low-E & High-E)
  - Left-click        : Place / nudge selected keypoint (or click near any KP to drag/select it)
  - Right-click / `v` : Toggle occluded (`v=2` visible <-> `v=1` occluded; `x` marks `v=0` oob)
  - `a`               : Reset frame back to ONNX auto-proposal
  - `s` or `Enter`    : Save frame & advance to next keyframe
  - `b` or `Backspace`: Previous keyframe
  - `q` or `Esc`      : Save all progress & quit

Usage:
    # Interactive labeling on Day-1 recorded clips in fixtures/:
    .venv/bin/python ml/label_keyframes.py --input fixtures/ --num-frames 25 --out-dir fixtures/labeled_real

    # Headless CI / auto-proposal mode:
    .venv/bin/python ml/label_keyframes.py --input scratch/synth_riff_am_pent/video.mp4 \
        --num-frames 12 --out-dir scratch/auto_labeled --auto-only
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import cv2
import numpy as np
import onnxruntime as ort

from ml.synth_data.geometry import canonical_keypoints, fret_u, load_guitar_profile, project_points
from ml.train_pose import (
    DEFAULT_IN_H,
    DEFAULT_IN_W,
    NUM_KEYPOINTS,
    letterbox_image,
    unletterbox_keypoints,
)

KP_NAMES = [
    "0:Nut-LowE",
    "1:Nut-HighE",
    "2:F5-LowE",
    "3:F5-HighE",
    "4:F12-LowE",
    "5:F12-HighE",
    "6:F17-LowE",
    "7:F17-HighE",
]


def discover_videos(input_path: Path) -> list[Path]:
    """Find `.mp4` / `.mov` / `.mkv` clips from a file path or directory tree."""
    if input_path.is_file():
        return [input_path]
    if not input_path.exists():
        raise FileNotFoundError(f"Input path not found: {input_path}")
    vids = sorted(
        p
        for p in input_path.rglob("*")
        if p.is_file() and p.suffix.lower() in (".mp4", ".mov", ".mkv", ".avi")
    )
    if not vids:
        raise FileNotFoundError(f"No video files found under {input_path}")
    return vids


def extract_diverse_keyframes(
    video_paths: list[Path],
    num_frames: int = 25,
    candidate_multiplier: int = 5,
) -> list[dict[str, Any]]:
    """Extract `num_frames` visually diverse keyframes across one or more video clips.

    Samples an evenly spaced candidate pool (`num_frames * candidate_multiplier`), computes
    compact 64x36 grayscale appearance descriptors, and runs farthest-point greedy selection
    so the chosen keyframes span distinct neck angles, hand positions, and lighting conditions.
    """
    candidates: list[dict[str, Any]] = []
    per_video_cands = max(num_frames, int(np.ceil((num_frames * candidate_multiplier) / len(video_paths))))

    for vpath in video_paths:
        cap = cv2.VideoCapture(str(vpath))
        if not cap.isOpened():
            continue
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0:
            # Fallback: read sequentially if container lacks frame count metadata.
            frames_tmp: list[tuple[int, np.ndarray]] = []
            idx = 0
            while True:
                ok, bgr = cap.read()
                if not ok:
                    break
                frames_tmp.append((idx, bgr))
                idx += 1
            cap.release()
            if not frames_tmp:
                continue
            pick_indices = np.linspace(0, len(frames_tmp) - 1, min(per_video_cands, len(frames_tmp)), dtype=int)
            for pi in np.unique(pick_indices):
                f_idx, bgr = frames_tmp[int(pi)]
                thumb = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (64, 36)).astype(np.float32).ravel()
                candidates.append({"video": vpath, "frame_idx": f_idx, "bgr": bgr, "feat": thumb})
            continue

        pick_indices = np.unique(np.linspace(0, max(0, total - 1), min(per_video_cands, total), dtype=int))
        for f_idx in pick_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(f_idx))
            ok, bgr = cap.read()
            if not ok or bgr is None:
                continue
            thumb = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (64, 36)).astype(np.float32).ravel()
            candidates.append({"video": vpath, "frame_idx": int(f_idx), "bgr": bgr, "feat": thumb})
        cap.release()

    if not candidates:
        raise RuntimeError(f"Failed to read any frames from {video_paths}")

    target_n = min(num_frames, len(candidates))
    if target_n == len(candidates):
        selected = candidates
    else:
        # Farthest-point greedy diversity selection starting from the first frame.
        feats = np.stack([c["feat"] for c in candidates], axis=0)
        chosen = [0]
        min_dists = np.linalg.norm(feats - feats[0], axis=1)
        for _ in range(1, target_n):
            next_idx = int(np.argmax(min_dists))
            chosen.append(next_idx)
            d = np.linalg.norm(feats - feats[next_idx], axis=1)
            min_dists = np.minimum(min_dists, d)
        chosen.sort()
        selected = [candidates[i] for i in chosen]

    for item in selected:
        item.pop("feat", None)
    return selected


class OnnxPoseProposer:
    """Runs `models/fretboard_pose.onnx` to auto-propose initial 8 keypoints + visibility flags."""

    def __init__(
        self,
        onnx_path: Path,
        in_w: int = DEFAULT_IN_W,
        in_h: int = DEFAULT_IN_H,
        vis_thresh: float = 0.45,
        occ_thresh: float = 0.15,
    ) -> None:
        if not onnx_path.exists():
            raise FileNotFoundError(f"Pose ONNX model not found: {onnx_path}")
        self.in_w = in_w
        self.in_h = in_h
        self.vis_thresh = vis_thresh
        self.occ_thresh = occ_thresh

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])

    def propose(self, bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return `(keypoints_px [8,2], visibility [8], confidences [8])`."""
        src_h, src_w = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        lb, _, _, _ = letterbox_image(rgb, dst_w=self.in_w, dst_h=self.in_h)
        inp = (lb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
        pred = self.sess.run(["keypoints"], {"images": inp})[0][0]  # (8, 3)

        px = unletterbox_keypoints(pred, src_w, src_h, dst_w=self.in_w, dst_h=self.in_h)
        kps_px = px[:, :2].astype(np.float64)
        confs = np.clip(pred[:, 2].astype(np.float64), 0.0, 1.0)

        vis = np.zeros((NUM_KEYPOINTS,), dtype=np.int64)
        for i in range(NUM_KEYPOINTS):
            in_bounds = 0.0 <= kps_px[i, 0] < src_w and 0.0 <= kps_px[i, 1] < src_h
            if not in_bounds or confs[i] < self.occ_thresh:
                vis[i] = 0
            elif confs[i] >= self.vis_thresh:
                vis[i] = 2
            else:
                vis[i] = 1
        return kps_px, vis, confs


def _draw_labeler_canvas(
    bgr: np.ndarray,
    kps_px: np.ndarray,
    vis: np.ndarray,
    selected_kp: int,
    frame_idx_pos: int,
    total_frames: int,
    source_desc: str,
    ref_fret: int = 17,
    num_frets: int = 22,
) -> np.ndarray:
    """Render keypoints, visibility badges, and live RANSAC homography fret wireframe preview."""
    canvas = bgr.copy()
    canon = canonical_keypoints(ref_fret=ref_fret)

    # Live homography wireframe preview if >= 4 in-frame keypoints exist.
    valid_idx = [i for i in range(NUM_KEYPOINTS) if vis[i] > 0]
    if len(valid_idx) >= 4:
        src = canon[valid_idx].astype(np.float32)
        dst = kps_px[valid_idx].astype(np.float32)
        H, _ = cv2.findHomography(src, dst, cv2.RANSAC, 6.0)
        if H is not None and np.all(np.isfinite(H)):
            u_max = float(fret_u(num_frets, ref_fret))
            # Rails
            rails = project_points(H, np.array([[0.0, 0.0], [u_max, 0.0], [0.0, 1.0], [u_max, 1.0]]))
            cv2.line(canvas, tuple(rails[0].astype(int)), tuple(rails[1].astype(int)), (240, 210, 40), 1, cv2.LINE_AA)
            cv2.line(canvas, tuple(rails[2].astype(int)), tuple(rails[3].astype(int)), (240, 210, 40), 1, cv2.LINE_AA)
            for f in range(num_frets + 1):
                uf = float(fret_u(f, ref_fret))
                pts = project_points(H, np.array([[uf, 0.0], [uf, 1.0]]))
                col = (90, 224, 255) if f in (0, 5, 12, ref_fret) else (150, 175, 190)
                thick = 2 if f in (0, 5, 12, ref_fret) else 1
                cv2.line(canvas, tuple(pts[0].astype(int)), tuple(pts[1].astype(int)), col, thick, cv2.LINE_AA)

    # Draw keypoints 0..7.
    for i in range(NUM_KEYPOINTS):
        v = int(vis[i])
        x, y = int(round(kps_px[i, 0])), int(round(kps_px[i, 1]))
        col = (60, 235, 120) if v == 2 else ((40, 195, 255) if v == 1 else (70, 70, 235))
        radius = 9 if i == selected_kp else 6
        if i == selected_kp:
            cv2.circle(canvas, (x, y), radius + 4, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.circle(canvas, (x, y), radius, col, -1 if v > 0 else 2, cv2.LINE_AA)
        cv2.putText(
            canvas,
            f"{i}(v{v})",
            (x + 10, y - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            f"{i}(v{v})",
            (x + 10, y - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            col,
            1,
            cv2.LINE_AA,
        )

    # Top status banner.
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 42), (16, 20, 28), -1)
    header = (
        f"[{frame_idx_pos + 1}/{total_frames}] {source_desc} | "
        f"Active: {KP_NAMES[selected_kp]} | "
        "LClick:Move  RClick:Occ(v1/v2)  0-7:Select  a:Reset  s/Enter:Save  q:Quit"
    )
    cv2.putText(canvas, header, (12, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 245, 255), 1, cv2.LINE_AA)
    return canvas


def save_canonical_labels(
    out_dir: Path,
    records: list[dict[str, Any]],
    in_w: int = DEFAULT_IN_W,
    in_h: int = DEFAULT_IN_H,
) -> tuple[Path, Path]:
    """Save extracted keyframe PNGs, canonical `keyframes_labels.json`, and `keyframes_labels.npz`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = out_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    json_entries: list[dict[str, Any]] = []
    lb_imgs: list[np.ndarray] = []
    lb_kps: list[np.ndarray] = []
    lb_vis: list[np.ndarray] = []

    for idx, rec in enumerate(records):
        bgr: np.ndarray = rec["bgr"]
        kps_px: np.ndarray = np.asarray(rec["keypoints_px"], dtype=np.float64)
        vis: np.ndarray = np.asarray(rec["visibility"], dtype=np.int64)
        src_h, src_w = bgr.shape[:2]

        img_rel = f"frames/kf_{idx:03d}.png"
        cv2.imwrite(str(out_dir / img_rel), bgr)

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        lb_rgb, scale, pad_x, pad_y = letterbox_image(rgb, dst_w=in_w, dst_h=in_h)
        kps_norm = np.zeros((NUM_KEYPOINTS, 2), dtype=np.float32)
        for k in range(NUM_KEYPOINTS):
            if vis[k] > 0:
                xn = (kps_px[k, 0] * scale + pad_x) / float(in_w)
                yn = (kps_px[k, 1] * scale + pad_y) / float(in_h)
                kps_norm[k, 0] = float(np.clip(xn, 0.0, 1.0))
                kps_norm[k, 1] = float(np.clip(yn, 0.0, 1.0))

        lb_imgs.append(lb_rgb)
        lb_kps.append(kps_norm)
        lb_vis.append(vis)

        json_entries.append(
            {
                "id": idx,
                "image": img_rel,
                "source_video": str(rec["video"]),
                "frame_idx": int(rec["frame_idx"]),
                "width": src_w,
                "height": src_h,
                "keypoints_px": [[round(float(x), 2), round(float(y), 2)] for x, y in kps_px],
                "visibility": [int(v) for v in vis],
                "auto_proposed": bool(rec.get("auto_proposed", True)),
            }
        )

    json_path = out_dir / "keyframes_labels.json"
    payload = {
        "schema": "fretsight_keyframes_v1",
        "num_keypoints": NUM_KEYPOINTS,
        "keypoint_names": KP_NAMES,
        "letterbox_hw": [in_h, in_w],
        "num_frames": len(json_entries),
        "frames": json_entries,
    }
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    npz_path = out_dir / "keyframes_labels.npz"
    np.savez_compressed(
        npz_path,
        images=np.stack(lb_imgs, axis=0),
        kps_norm=np.stack(lb_kps, axis=0),
        vis=np.stack(lb_vis, axis=0),
    )
    return json_path, npz_path


def run_interactive_gui(
    records: list[dict[str, Any]],
    ref_fret: int = 17,
    num_frets: int = 22,
) -> list[dict[str, Any]]:
    """Interactive OpenCV click-to-nudge GUI for refining ONNX auto-proposed 8 keypoints."""
    win_name = "FretSight Keyframe Labeler"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)

    state = {"idx": 0, "selected_kp": 0}

    def on_mouse(event: int, x: int, y: int, flags: int, param: Any) -> None:
        rec = records[state["idx"]]
        kps = rec["keypoints_px"]
        vis = rec["visibility"]
        if event == cv2.EVENT_LBUTTONDOWN:
            # If user clicks close to an existing keypoint, select it; otherwise move selected KP here.
            dists = np.linalg.norm(kps - np.array([x, y], dtype=np.float64), axis=1)
            nearest = int(np.argmin(dists))
            if dists[nearest] < 16.0:
                state["selected_kp"] = nearest
            kp_i = state["selected_kp"]
            kps[kp_i, 0] = float(x)
            kps[kp_i, 1] = float(y)
            if vis[kp_i] == 0:
                vis[kp_i] = 2
            rec["auto_proposed"] = False
        elif event == cv2.EVENT_RBUTTONDOWN:
            dists = np.linalg.norm(kps - np.array([x, y], dtype=np.float64), axis=1)
            nearest = int(np.argmin(dists))
            target = nearest if dists[nearest] < 24.0 else state["selected_kp"]
            state["selected_kp"] = target
            # Toggle between visible (2) and occluded (1).
            vis[target] = 1 if vis[target] == 2 else 2
            rec["auto_proposed"] = False

    cv2.setMouseCallback(win_name, on_mouse)

    while 0 <= state["idx"] < len(records):
        rec = records[state["idx"]]
        vis_img = _draw_labeler_canvas(
            rec["bgr"],
            rec["keypoints_px"],
            rec["visibility"],
            state["selected_kp"],
            state["idx"],
            len(records),
            f"{rec['video'].name}#f{rec['frame_idx']}",
            ref_fret=ref_fret,
            num_frets=num_frets,
        )
        cv2.imshow(win_name, vis_img)
        key = cv2.waitKey(20) & 0xFF
        if key == 255:
            continue
        if ord("0") <= key <= ord("7"):
            state["selected_kp"] = key - ord("0")
        elif key == ord("v"):
            k = state["selected_kp"]
            rec["visibility"][k] = (int(rec["visibility"][k]) + 2) % 3  # 2 -> 1 -> 0 -> 2
            rec["auto_proposed"] = False
        elif key == ord("x"):
            k = state["selected_kp"]
            rec["visibility"][k] = 0
            rec["auto_proposed"] = False
        elif key == ord("a"):
            rec["keypoints_px"] = rec["auto_kps"].copy()
            rec["visibility"] = rec["auto_vis"].copy()
            rec["auto_proposed"] = True
        elif key in (ord("s"), 13, 10):  # s or Enter -> save & advance
            state["idx"] += 1
        elif key in (ord("b"), 8):  # b or Backspace -> previous
            state["idx"] = max(0, state["idx"] - 1)
        elif key in (ord("q"), 27):  # q or Esc -> save & exit
            break

    cv2.destroyAllWindows()
    return records


def label_keyframes(
    input_path: Path,
    out_dir: Path,
    pose_model: Path,
    num_frames: int = 25,
    auto_only: bool = False,
    profile_path: Path | None = None,
) -> tuple[Path, Path]:
    """Extract diverse keyframes, auto-propose 8 keypoints via ONNX, optionally refine via GUI, and save."""
    profile = load_guitar_profile(profile_path)
    videos = discover_videos(input_path)
    keyframes = extract_diverse_keyframes(videos, num_frames=num_frames)
    proposer = OnnxPoseProposer(pose_model)

    records: list[dict[str, Any]] = []
    for kf in keyframes:
        kps_px, vis, confs = proposer.propose(kf["bgr"])
        records.append(
            {
                "video": kf["video"],
                "frame_idx": kf["frame_idx"],
                "bgr": kf["bgr"],
                "keypoints_px": kps_px,
                "visibility": vis,
                "auto_kps": kps_px.copy(),
                "auto_vis": vis.copy(),
                "confidences": confs,
                "auto_proposed": True,
            }
        )

    if not auto_only:
        records = run_interactive_gui(records, ref_fret=profile.ref_fret, num_frets=profile.num_frets)

    return save_canonical_labels(out_dir, records)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract diverse keyframes from .mp4 clips and auto-propose / label 8 fretboard keypoints."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("fixtures"),
        help="Recorded .mp4 clip or directory containing fixture .mp4 clips",
    )
    parser.add_argument(
        "--pose-model",
        type=Path,
        default=Path("models/fretboard_pose.onnx"),
        help="ONNX fretboard pose model for auto-proposal",
    )
    parser.add_argument("--num-frames", type=int, default=25, help="Number of diverse keyframes to extract")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("fixtures/labeled_real"),
        help="Output directory for frames/, keyframes_labels.json, and keyframes_labels.npz",
    )
    parser.add_argument("--profile", type=Path, default=None, help="Optional guitar_profile.toml path")
    parser.add_argument(
        "--auto-only",
        action="store_true",
        help="Headless mode: skip interactive OpenCV GUI and save ONNX auto-proposals directly",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    json_path, npz_path = label_keyframes(
        input_path=args.input,
        out_dir=args.out_dir,
        pose_model=args.pose_model,
        num_frames=args.num_frames,
        auto_only=args.auto_only,
        profile_path=args.profile,
    )
    print(f"[label] Saved canonical labels:\n  JSON : {json_path}\n  NPZ  : {npz_path}")


if __name__ == "__main__":
    main()
