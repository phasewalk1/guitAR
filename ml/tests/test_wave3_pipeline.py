"""Pytest suite for Wave 3: keyframe auto-labeler, mixed-batch real fine-tuning,
and interactive `fretsight-app stream --framed` live protocol + hotkeys."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
import onnxruntime as ort

from ml.finetune_real import augment_real_sample, finetune_pose_model, load_real_labels
from ml.label_keyframes import label_keyframes, save_canonical_labels
from ml.synth_data.generator import FretboardSynthGenerator
from ml.synth_data.geometry import load_guitar_profile
from ml.train_pose import DEFAULT_IN_H, DEFAULT_IN_W, NUM_KEYPOINTS
from scripts.run_live import map_cv2_key_to_command, pack_live_frame, unpack_live_response

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_tiny_video(path: Path, num_frames: int = 12, width: int = 640, height: int = 360) -> None:
    """Write a tiny synthetic Epiphone LP Jr clip for headless labeler testing."""
    profile = load_guitar_profile()
    gen = FretboardSynthGenerator(profile=profile)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 15.0, (width, height))
    assert writer.isOpened(), f"failed to open VideoWriter at {path}"
    for i in range(num_frames):
        sample = gen.generate_sample(seed=900 + i * 7)
        frame = cv2.resize(sample.image_bgr, (width, height), interpolation=cv2.INTER_AREA)
        writer.write(frame)
    writer.release()


def test_label_keyframes_auto_only_headless(tmp_path: Path) -> None:
    pose_model = REPO_ROOT / "models" / "fretboard_pose.onnx"
    assert pose_model.exists(), "models/fretboard_pose.onnx must exist"

    video_path = tmp_path / "mini_clip.mp4"
    _make_tiny_video(video_path, num_frames=10)

    out_dir = tmp_path / "labeled_out"
    json_path, npz_path = label_keyframes(
        input_path=video_path,
        out_dir=out_dir,
        pose_model=pose_model,
        num_frames=5,
        auto_only=True,
    )

    assert json_path.exists()
    assert npz_path.exists()

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["schema"] == "fretsight_keyframes_v1"
    assert payload["num_keypoints"] == NUM_KEYPOINTS
    assert payload["num_frames"] == 5
    assert len(payload["frames"]) == 5

    for entry in payload["frames"]:
        assert (out_dir / entry["image"]).exists()
        assert len(entry["keypoints_px"]) == NUM_KEYPOINTS
        assert len(entry["visibility"]) == NUM_KEYPOINTS
        assert all(v in (0, 1, 2) for v in entry["visibility"])

    imgs, kps, vis = load_real_labels(npz_path)
    assert imgs.shape == (5, DEFAULT_IN_H, DEFAULT_IN_W, 3)
    assert kps.shape == (5, NUM_KEYPOINTS, 2)
    assert vis.shape == (5, NUM_KEYPOINTS)

    # Also verify loading directly from JSON produces identical shapes.
    imgs_j, kps_j, vis_j = load_real_labels(json_path)
    assert imgs_j.shape == imgs.shape
    assert np.allclose(kps_j, kps, atol=1e-3)
    assert np.array_equal(vis_j, vis)


def test_augment_real_sample_preserves_valid_keypoint_bounds() -> None:
    rng = np.random.default_rng(123)
    img = rng.integers(20, 230, size=(DEFAULT_IN_H, DEFAULT_IN_W, 3), dtype=np.uint8)
    kps = np.array(
        [
            [0.20, 0.40],
            [0.20, 0.60],
            [0.40, 0.40],
            [0.40, 0.60],
            [0.60, 0.40],
            [0.60, 0.60],
            [0.80, 0.40],
            [0.80, 0.60],
        ],
        dtype=np.float32,
    )
    vis = np.array([2, 2, 1, 1, 2, 2, 2, 2], dtype=np.int64)

    for _ in range(15):
        out_img, out_kps, out_vis = augment_real_sample(img, kps, vis, rng)
        assert out_img.shape == (DEFAULT_IN_H, DEFAULT_IN_W, 3)
        assert out_img.dtype == np.float32
        assert float(out_img.min()) >= 0.0 and float(out_img.max()) <= 1.0
        for k in range(NUM_KEYPOINTS):
            if out_vis[k] > 0:
                assert 0.0 <= float(out_kps[k, 0]) < 1.0
                assert 0.0 <= float(out_kps[k, 1]) < 1.0
            else:
                assert float(out_kps[k, 0]) == 0.0 and float(out_kps[k, 1]) == 0.0


def test_finetune_real_end_to_end_pseudo_real(tmp_path: Path) -> None:
    """End-to-end test of mixed-batch (80% synth / 20% real) fine-tuning + ONNX re-export."""
    profile = load_guitar_profile()
    gen = FretboardSynthGenerator(profile=profile)

    # Create a tiny 8-frame synthetic "pseudo-real" labeled dataset.
    records = []
    for i in range(8):
        sample = gen.generate_sample(seed=3000 + i * 19)
        records.append(
            {
                "video": Path(f"pseudo_real_{i}.mp4"),
                "frame_idx": i * 10,
                "bgr": sample.image_bgr,
                "keypoints_px": sample.keypoints_px,
                "visibility": sample.visibility,
                "auto_proposed": False,
            }
        )

    labels_dir = tmp_path / "pseudo_real_labels"
    _, npz_path = save_canonical_labels(labels_dir, records)

    out_onnx = tmp_path / "finetuned_pose.onnx"
    save_ckpt = tmp_path / "finetuned_pose.pt"
    metrics_json = tmp_path / "finetune_metrics.json"

    report = finetune_pose_model(
        real_labels_path=npz_path,
        out_onnx=out_onnx,
        ckpt_path=None,
        save_ckpt=save_ckpt,
        metrics_out=metrics_json,
        synth_samples=8,
        synth_val_samples=4,
        real_fraction=0.25,
        real_val_fraction=0.25,
        epochs=2,
        steps_per_epoch=2,
        batch_size=4,
        lr=1e-3,
        fpn_dim=48,
        device_str="cpu",
        workers=1,
        seed=42,
        pretrained_backbone=False,
    )

    assert out_onnx.exists()
    assert save_ckpt.exists()
    assert metrics_json.exists()
    assert report["real_train_count"] == 6
    assert report["real_val_count"] == 2
    assert np.isfinite(report["before_real_val"]["mean_err_720p_all_px"])
    assert np.isfinite(report["after_real_val"]["mean_err_720p_all_px"])
    assert len(report["history"]) == 2

    # Verify exported ONNX runs cleanly in onnxruntime.
    sess = ort.InferenceSession(str(out_onnx), providers=["CPUExecutionProvider"])
    dummy = np.random.rand(1, 3, DEFAULT_IN_H, DEFAULT_IN_W).astype(np.float32)
    out = sess.run(["keypoints"], {"images": dummy})[0]
    assert out.shape == (1, NUM_KEYPOINTS, 3)


def test_run_live_hotkeys_and_rust_stream_framed_roundtrip(tmp_path: Path) -> None:
    """Verify live hotkey mapping and full Python <-> Rust `fretsight-app stream --framed` protocol."""
    assert map_cv2_key_to_command(ord("1")) == "1"
    assert map_cv2_key_to_command(ord("9")) == "9"
    assert map_cv2_key_to_command(ord("r")) == "r"
    assert map_cv2_key_to_command(ord("R")) == "R"
    assert map_cv2_key_to_command(ord("k")) == "k"
    assert map_cv2_key_to_command(ord("f")) == "f"
    assert map_cv2_key_to_command(ord(" ")) == "space"

    binary = REPO_ROOT / "target" / "release" / "fretsight-app"
    pose_model = REPO_ROOT / "models" / "fretboard_pose.onnx"
    hand_model = REPO_ROOT / "models" / "hand_zone.onnx"
    profile_toml = REPO_ROOT / "configs" / "guitar_profile.toml"
    assert binary.exists(), "Build release binary first with cargo build --release --workspace"

    w, h = 640, 360
    rec_dir = tmp_path / "live_recs"
    cmd = [
        str(binary),
        "stream",
        "--framed",
        "--width",
        str(w),
        "--height",
        str(h),
        "--fps",
        "15",
        "--sample-rate",
        "48000",
        "--profile",
        str(profile_toml),
        "--pose-model",
        str(pose_model),
        "--hand-model",
        str(hand_model),
        "--scale",
        "a-minor-pentatonic",
        "--record-dir",
        str(rec_dir),
        "--threads",
        "1",
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None and proc.stdout is not None

    # Synthetic guitar frame + 440 Hz A4 audio slice.
    gen = FretboardSynthGenerator(profile=load_guitar_profile())
    sample = gen.generate_sample(seed=42)
    rgb = cv2.resize(cv2.cvtColor(sample.image_bgr, cv2.COLOR_BGR2RGB), (w, h), interpolation=cv2.INTER_AREA)
    t = np.arange(3200, dtype=np.float32) / 48000.0
    audio_a4 = (0.4 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)

    # Frame sequence exercising: (0) default, (1) Blues + start REC, (2) root next + KF off + Fusion off, (3) stop REC
    sequence = ["", "6,space", "r,k,f", "space"]
    statuses = []
    try:
        for cmd_str in sequence:
            proc.stdin.write(pack_live_frame(rgb, audio_a4, cmd_str))
            proc.stdin.flush()
            out_rgb, status = unpack_live_response(proc.stdout, w, h)
            assert out_rgb.shape == (h, w, 3)
            statuses.append(status)
    finally:
        proc.stdin.close()
        stderr_out = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        rc = proc.wait(timeout=15)
        assert rc == 0, f"fretsight-app stream exited {rc}: {stderr_out}"

    assert statuses[0]["scale_label"] == "A Minor Pentatonic"
    assert statuses[0]["kalman_enabled"] is True
    assert statuses[0]["fusion_enabled"] is True
    assert statuses[0]["recording"] is False

    assert statuses[1]["scale_label"] == "A Blues"
    assert statuses[1]["recording"] is True
    assert statuses[1]["recording_take"] == 1

    assert statuses[2]["scale_label"] == "A# Blues"
    assert statuses[2]["kalman_enabled"] is False
    assert statuses[2]["fusion_enabled"] is False
    assert statuses[2]["recording"] is True

    assert statuses[3]["recording"] is False
    mp4_files = list(rec_dir.glob("*.mp4"))
    assert len(mp4_files) == 1 and mp4_files[0].stat().st_size > 1000
