"""End-to-end FretSight evaluation harness & ablation benchmark runner.

Invokes the compiled Rust binary (`target/release/fretsight-app replay`) across 3 modes on a
fixture directory (`video.mp4`, `audio.wav`, `meta.json`):
  1. Full Multimodal Pipeline (ONNX Pose + RANSAC + Kalman + HandZone + Audio Fusion)
  2. No-Kalman Ablation (`--no-kalman`) -> measures RMS corner jitter reduction
  3. Audio-Only Ablation (`--audio-only`) -> measures exact `(string, fret)` disambiguation gain

Prints a clean Markdown benchmark report matching `SPEC.md` Section 5.

Usage:
    .venv/bin/python ml/eval_harness.py \
        --fixture scratch/synth_riff_am_pent \
        --pose-model models/fretboard_pose.onnx \
        --hand-model models/hand_zone.onnx
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import subprocess
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np


def run_rust_replay(
    binary: Path,
    fixture_dir: Path,
    profile: Path,
    pose_model: Path,
    hand_model: Path | None,
    scale: str,
    metrics_out: Path,
    video_out: Path,
    *,
    no_kalman: bool = False,
    audio_only: bool = False,
    no_video_out: bool = True,
    snapshot_frame: int | None = None,
    snapshot_out: Path | None = None,
) -> dict[str, Any]:
    """Invoke `fretsight-app replay` and return the parsed telemetry JSON."""
    cmd = [
        str(binary),
        "replay",
        "--video",
        str(fixture_dir / "video.mp4"),
        "--audio",
        str(fixture_dir / "audio.wav"),
        "--profile",
        str(profile),
        "--pose-model",
        str(pose_model),
        "--scale",
        scale,
        "--out",
        str(video_out),
        "--metrics-out",
        str(metrics_out),
    ]
    if hand_model is not None and hand_model.exists():
        cmd.extend(["--hand-model", str(hand_model)])
    if no_kalman:
        cmd.append("--no-kalman")
    if audio_only:
        cmd.append("--audio-only")
    if no_video_out:
        cmd.append("--no-video-out")
    if snapshot_frame is not None and snapshot_out is not None:
        cmd.extend(["--snapshot-frame", str(snapshot_frame), "--snapshot-out", str(snapshot_out)])

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"fretsight-app failed (exit {proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return json.loads(metrics_out.read_text(encoding="utf-8"))


def compute_geometry_metrics(
    report: dict[str, Any],
    frames_gt: list[dict[str, Any]],
) -> dict[str, float]:
    """Compute corner reprojection error, keypoint L2 error, RMS temporal jitter, and occlusion survival."""
    pred_frames = report["frames"]
    n = min(len(pred_frames), len(frames_gt))

    kp_errs_all: list[float] = []
    kp_errs_vis: list[float] = []
    corner_errs: list[float] = []
    jitter_sq: list[float] = []

    occluded_total = 0
    occluded_tracked = 0
    tracked_total = 0

    prev_corners: np.ndarray | None = None
    prev_gt_corners: np.ndarray | None = None

    for i in range(n):
        pf = pred_frames[i]
        gt = frames_gt[i]
        gt_kps = np.asarray(gt["keypoints_px"], dtype=np.float64)
        gt_vis = gt["visibility"]
        gt_corners = np.asarray(gt["corners_px"], dtype=np.float64)

        has_occlusion = any(v == 1 for v in gt_vis)
        if has_occlusion:
            occluded_total += 1
            if pf["tracked"]:
                occluded_tracked += 1
        if pf["tracked"]:
            tracked_total += 1

        # Raw pose keypoint error vs GT.
        pred_kps = pf["keypoints"]
        for k in range(min(8, len(pred_kps))):
            if gt_vis[k] > 0:
                err = math.hypot(pred_kps[k]["x"] - gt_kps[k, 0], pred_kps[k]["y"] - gt_kps[k, 1])
                kp_errs_all.append(err)
                if gt_vis[k] == 2:
                    kp_errs_vis.append(err)

        # Projected fretboard corner error + temporal velocity jitter relative to GT motion.
        corners = pf["smoothed_corners"]
        if corners is not None:
            c_arr = np.asarray(corners, dtype=np.float64)
            for c_idx in range(4):
                corner_errs.append(float(np.linalg.norm(c_arr[c_idx] - gt_corners[c_idx])))

            if prev_corners is not None and prev_gt_corners is not None:
                pred_delta = c_arr - prev_corners
                gt_delta = gt_corners - prev_gt_corners
                vel_err = pred_delta - gt_delta
                for c_idx in range(4):
                    jitter_sq.append(float(vel_err[c_idx, 0] ** 2 + vel_err[c_idx, 1] ** 2))

            prev_corners = c_arr
            prev_gt_corners = gt_corners
        else:
            prev_corners = None
            prev_gt_corners = None

    return {
        "tracking_rate_pct": round(100.0 * tracked_total / max(1, n), 2),
        "occlusion_survival_pct": round(
            100.0 * occluded_tracked / max(1, occluded_total), 2
        )
        if occluded_total > 0
        else round(100.0 * tracked_total / max(1, n), 2),
        "occluded_frames": occluded_total,
        "mean_kp_err_vis_px": round(float(np.mean(kp_errs_vis)), 3) if kp_errs_vis else 0.0,
        "mean_kp_err_all_px": round(float(np.mean(kp_errs_all)), 3) if kp_errs_all else 0.0,
        "mean_corner_err_px": round(float(np.mean(corner_errs)), 3) if corner_errs else 0.0,
        "median_corner_err_px": round(float(np.median(corner_errs)), 3) if corner_errs else 0.0,
        "jitter_rms_px": round(math.sqrt(float(np.mean(jitter_sq))), 3) if jitter_sq else 0.0,
    }


def compute_fusion_metrics(
    report: dict[str, Any],
    meta: dict[str, Any],
) -> dict[str, Any]:
    """Compute exact `(string, fret)` accuracy at both frame level and note-event level."""
    pred_frames = report["frames"]
    frames_gt = meta.get("frames_gt", [])
    notes_gt = meta.get("notes_gt", [])

    # Frame-level accuracy on all frames where audio detected a pitch matching the GT pitch
    # (and overall across all voiced frames).
    voiced_total = 0
    pitch_correct = 0
    pos_correct_voiced = 0
    hand_errs: list[float] = []

    n = min(len(pred_frames), len(frames_gt))
    for i in range(n):
        pf = pred_frames[i]
        gt = frames_gt[i]
        if pf["hand_zone"] is not None and gt.get("hand_fret") is not None:
            hand_errs.append(abs(float(pf["hand_zone"]["center_fret"]) - float(gt["hand_fret"])))

        an = pf["active_note"]
        if an is not None:
            voiced_total += 1
            if int(an["midi_pitch"]) == int(gt["active_midi"]):
                pitch_correct += 1
            if int(an["string"]) == int(gt["active_string"]) and int(an["fret"]) == int(gt["active_fret"]):
                pos_correct_voiced += 1

    # Note-event level accuracy (majority-vote `(string, fret)` inside each ground-truth note window).
    note_total = len(notes_gt)
    note_correct = 0
    note_details = []
    for ng in notes_gt:
        s_f = int(ng["start_frame"])
        e_f = min(len(pred_frames), int(ng["end_frame"]))
        votes: Counter[tuple[int, int]] = Counter()
        for fi in range(s_f, e_f):
            an = pred_frames[fi]["active_note"]
            if an is not None:
                votes[(int(an["string"]), int(an["fret"]))] += 1
        pred_pos = votes.most_common(1)[0][0] if votes else None
        gt_pos = (int(ng["string"]), int(ng["fret"]))
        ok = pred_pos == gt_pos
        if ok:
            note_correct += 1
        note_details.append(
            {
                "note": ng["note_name"],
                "gt": list(gt_pos),
                "pred": list(pred_pos) if pred_pos else None,
                "correct": ok,
            }
        )

    return {
        "voiced_frames": voiced_total,
        "pitch_acc_pct": round(100.0 * pitch_correct / max(1, voiced_total), 2),
        "frame_pos_acc_pct": round(100.0 * pos_correct_voiced / max(1, voiced_total), 2),
        "note_pos_acc_pct": round(100.0 * note_correct / max(1, note_total), 2),
        "notes_correct": note_correct,
        "notes_total": note_total,
        "mean_hand_fret_err": round(float(np.mean(hand_errs)), 3) if hand_errs else None,
        "note_details": note_details,
    }


def format_markdown_report(
    fixture_name: str,
    full_rep: dict[str, Any],
    full_geom: dict[str, float],
    nokal_geom: dict[str, float],
    full_fusion: dict[str, Any],
    audio_fusion: dict[str, Any],
) -> str:
    """Format a clean SPEC Section 5 Markdown benchmark + ablation report."""
    jitter_reduction = (
        100.0 * (1.0 - full_geom["jitter_rms_px"] / max(1e-6, nokal_geom["jitter_rms_px"]))
        if nokal_geom["jitter_rms_px"] > 0
        else 0.0
    )
    fusion_gain_note = full_fusion["note_pos_acc_pct"] - audio_fusion["note_pos_acc_pct"]
    fusion_gain_frame = full_fusion["frame_pos_acc_pct"] - audio_fusion["frame_pos_acc_pct"]

    lines = [
        f"# FretSight End-to-End Evaluation Report (`{fixture_name}`)",
        "",
        "## 1. Core Pipeline Benchmarks (`fretsight-app replay`, Release Build)",
        "",
        "| Metric | Measured | SPEC v1 Target | Status |",
        "|---|---:|---:|:---:|",
        f"| **Corner Reprojection Error (720p)** | `{full_geom['mean_corner_err_px']:.2f} px` (med `{full_geom['median_corner_err_px']:.2f} px`) | `< 4.0 px` | {'PASS' if full_geom['mean_corner_err_px'] < 4.0 else 'WARN'} |",
        f"| **Visible Keypoint Error (720p)** | `{full_geom['mean_kp_err_vis_px']:.2f} px` | `< 4.0 px` | {'PASS' if full_geom['mean_kp_err_vis_px'] < 4.0 else 'WARN'} |",
        f"| **Temporal Jitter RMS (Kalman)** | `{full_geom['jitter_rms_px']:.2f} px/frame` | `< 1.2 px/frame` | {'PASS' if full_geom['jitter_rms_px'] < 1.2 else 'WARN'} |",
        f"| **Occlusion Survival Rate** | `{full_geom['occlusion_survival_pct']:.1f}%` ({full_geom['occluded_frames']} occluded frames) | `> 95%` | {'PASS' if full_geom['occlusion_survival_pct'] > 95.0 else 'WARN'} |",
        f"| **Fret Disambiguation (Note-Level)** | `{full_fusion['note_pos_acc_pct']:.1f}%` ({full_fusion['notes_correct']}/{full_fusion['notes_total']} notes) | `> 92%` | {'PASS' if full_fusion['note_pos_acc_pct'] > 92.0 else 'WARN'} |",
        f"| **Fret Disambiguation (Frame-Level)** | `{full_fusion['frame_pos_acc_pct']:.1f}%` ({full_fusion['voiced_frames']} voiced frames) | `> 92%` | {'PASS' if full_fusion['frame_pos_acc_pct'] > 92.0 else 'WARN'} |",
        f"| **End-to-End Rust Pipeline FPS (CPU)** | `{full_rep['pipeline_fps']:.1f} FPS` (`{full_rep['avg_frame_compute_ms']:.2f} ms/frame`) | `>= 45 FPS` | {'PASS' if full_rep['pipeline_fps'] >= 45.0 else 'WARN'} |",
        "",
        "## 2. Latency Breakdown (Per-Frame Mean, 720p CPU)",
        "",
        "| Stage | Mean Latency (ms) |",
        "|---|---:|",
        f"| Pose ONNX Inference (`ort`, 320x192) | `{full_rep['avg_infer_ms']:.2f} ms` |",
        f"| Hand-Zone Estimation (`H^-1` ROI) | `{full_rep['avg_hand_ms']:.2f} ms` |",
        f"| Audio Pitch + Onset DSP (`fretsight-audio`) | `{full_rep['avg_audio_ms']:.2f} ms` |",
        f"| AR Overlay + HUD Render (`fretsight-app`) | `{full_rep['avg_render_ms']:.2f} ms` |",
        f"| **Total Compute / Frame** | **`{full_rep['avg_frame_compute_ms']:.2f} ms` ({full_rep['pipeline_fps']:.1f} FPS)** |",
        "",
        "## 3. Ablation Studies",
        "",
        "### 3.1 Kalman Corner Smoother Ablation",
        "",
        "| Mode | Corner Error (px) | Temporal Jitter RMS (px/frame) | Jitter Reduction |",
        "|---|---:|---:|---:|",
        f"| Raw RANSAC Homography (`--no-kalman`) | `{nokal_geom['mean_corner_err_px']:.2f} px` | `{nokal_geom['jitter_rms_px']:.3f} px/frame` | baseline |",
        f"| **RANSAC + Constant-Velocity Kalman** | **`{full_geom['mean_corner_err_px']:.2f} px`** | **`{full_geom['jitter_rms_px']:.3f} px/frame`** | **`{jitter_reduction:+.1f}%`** |",
        "",
        "### 3.2 Audio-Visual Sensor Fusion vs. Audio-Only Ablation",
        "",
        "| Mode | Pitch Acc (%) | Frame `(string, fret)` Acc | Note `(string, fret)` Acc | Gain vs. Audio-Only |",
        "|---|---:|---:|---:|---:|",
        f"| Audio-Only Baseline (`--audio-only`) | `{audio_fusion['pitch_acc_pct']:.1f}%` | `{audio_fusion['frame_pos_acc_pct']:.1f}%` | `{audio_fusion['note_pos_acc_pct']:.1f}%` ({audio_fusion['notes_correct']}/{audio_fusion['notes_total']}) | baseline |",
        f"| **Audio + Vision Fusion (HandZone)** | **`{full_fusion['pitch_acc_pct']:.1f}%`** | **`{full_fusion['frame_pos_acc_pct']:.1f}%`** | **`{full_fusion['note_pos_acc_pct']:.1f}%` ({full_fusion['notes_correct']}/{full_fusion['notes_total']})** | **`{fusion_gain_note:+.1f}%` note / `{fusion_gain_frame:+.1f}%` frame** |",
    ]
    if full_fusion["mean_hand_fret_err"] is not None:
        lines.append("")
        lines.append(
            f"> Mean fretting-hand zone estimation error: `{full_fusion['mean_hand_fret_err']:.2f}` frets."
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run FretSight end-to-end Rust evaluation & ablations.")
    parser.add_argument(
        "--fixture",
        type=Path,
        default=Path("scratch/synth_riff_am_pent"),
        help="Fixture directory containing video.mp4, audio.wav, meta.json",
    )
    parser.add_argument(
        "--binary",
        type=Path,
        default=Path("target/release/fretsight-app"),
        help="Path to compiled fretsight-app binary",
    )
    parser.add_argument("--profile", type=Path, default=Path("configs/guitar_profile.toml"))
    parser.add_argument("--pose-model", type=Path, default=Path("models/fretboard_pose.onnx"))
    parser.add_argument("--hand-model", type=Path, default=Path("models/hand_zone.onnx"))
    parser.add_argument("--work-dir", type=Path, default=Path("scratch/eval_runs"))
    parser.add_argument("--out-md", type=Path, default=None, help="Optional Markdown report output path")
    parser.add_argument("--out-json", type=Path, default=None, help="Optional JSON summary output path")
    args = parser.parse_args()

    meta_path = args.fixture / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"Fixture meta.json not found at {meta_path}. Run scripts/make_synthetic_clip.py first."
        )
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    scale = meta.get("scale", "a-minor-pentatonic")
    args.work_dir.mkdir(parents=True, exist_ok=True)

    hand_model = args.hand_model if args.hand_model.exists() else None

    # 1. Full Multimodal Pipeline
    full_rep = run_rust_replay(
        args.binary,
        args.fixture,
        args.profile,
        args.pose_model,
        hand_model,
        scale,
        metrics_out=args.work_dir / "metrics_full.json",
        video_out=args.work_dir / "debug_full.mp4",
        no_kalman=False,
        audio_only=False,
        no_video_out=True,
    )

    # 2. No-Kalman Ablation
    nokal_rep = run_rust_replay(
        args.binary,
        args.fixture,
        args.profile,
        args.pose_model,
        hand_model,
        scale,
        metrics_out=args.work_dir / "metrics_no_kalman.json",
        video_out=args.work_dir / "debug_nokal.mp4",
        no_kalman=True,
        audio_only=False,
        no_video_out=True,
    )

    # 3. Audio-Only Ablation
    audio_rep = run_rust_replay(
        args.binary,
        args.fixture,
        args.profile,
        args.pose_model,
        hand_model,
        scale,
        metrics_out=args.work_dir / "metrics_audio_only.json",
        video_out=args.work_dir / "debug_audio_only.mp4",
        no_kalman=False,
        audio_only=True,
        no_video_out=True,
    )

    frames_gt = meta.get("frames_gt", [])
    full_geom = compute_geometry_metrics(full_rep, frames_gt)
    nokal_geom = compute_geometry_metrics(nokal_rep, frames_gt)
    full_fusion = compute_fusion_metrics(full_rep, meta)
    audio_fusion = compute_fusion_metrics(audio_rep, meta)

    md = format_markdown_report(
        meta.get("name", args.fixture.name),
        full_rep,
        full_geom,
        nokal_geom,
        full_fusion,
        audio_fusion,
    )
    print(md)

    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md, encoding="utf-8")

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        summary = {
            "fixture": meta.get("name", args.fixture.name),
            "pipeline_fps": round(full_rep["pipeline_fps"], 2),
            "avg_frame_compute_ms": round(full_rep["avg_frame_compute_ms"], 3),
            "avg_infer_ms": round(full_rep["avg_infer_ms"], 3),
            "avg_hand_ms": round(full_rep["avg_hand_ms"], 3),
            "avg_audio_ms": round(full_rep["avg_audio_ms"], 3),
            "avg_render_ms": round(full_rep["avg_render_ms"], 3),
            "full_geom": full_geom,
            "no_kalman_geom": nokal_geom,
            "full_fusion": full_fusion,
            "audio_only_fusion": audio_fusion,
        }
        args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
