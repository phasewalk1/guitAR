"""Pytest suite for Wave 2: FretboardPoseNet ONNX export, hand-zone ONNX, and eval helpers."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from ml.eval_harness import compute_fusion_metrics, compute_geometry_metrics
from ml.export_hand_onnx import ROI_H, ROI_W, export_hand_onnx
from ml.train_pose import (
    DEFAULT_IN_H,
    DEFAULT_IN_W,
    FretboardPoseNet,
    compute_pose_loss,
    export_onnx_model,
    letterbox_image,
    unletterbox_keypoints,
)
from scripts.make_synthetic_clip import midi_to_freq, synthesize_karplus_strong


def test_letterbox_unletterbox_exact_roundtrip() -> None:
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    lb, scale, pad_x, pad_y = letterbox_image(img, dst_w=DEFAULT_IN_W, dst_h=DEFAULT_IN_H)
    assert lb.shape == (DEFAULT_IN_H, DEFAULT_IN_W, 3)
    assert math.isclose(scale, 0.25, rel_tol=1e-9)
    assert pad_x == 0 and pad_y == 6

    pts_720 = np.array(
        [[180.0, 410.0], [1020.0, 220.0], [640.0, 360.0], [1279.0, 719.0]] * 2,
        dtype=np.float64,
    )
    kps_norm = np.zeros((8, 3), dtype=np.float32)
    kps_norm[:, 0] = (pts_720[:, 0] * scale + pad_x) / float(DEFAULT_IN_W)
    kps_norm[:, 1] = (pts_720[:, 1] * scale + pad_y) / float(DEFAULT_IN_H)
    kps_norm[:, 2] = 0.95

    recovered = unletterbox_keypoints(kps_norm, 1280, 720, dst_w=DEFAULT_IN_W, dst_h=DEFAULT_IN_H)
    assert float(np.max(np.abs(recovered[:, :2] - pts_720))) < 1e-3


def test_fretboard_pose_net_budget_loss_and_onnx_parity(tmp_path: Path) -> None:
    torch.manual_seed(7)
    model = FretboardPoseNet(
        in_w=DEFAULT_IN_W, in_h=DEFAULT_IN_H, fpn_dim=64, pretrained=False
    ).eval()

    params = sum(p.numel() for p in model.parameters())
    assert params < 2_500_000, f"Pose net exceeded 2.5M param budget: {params}"

    x = torch.rand(2, 3, DEFAULT_IN_H, DEFAULT_IN_W)
    coords, vis_logits, hm_logits, probs = model.forward_features(x)
    assert coords.shape == (2, 8, 2)
    assert vis_logits.shape == (2, 8)
    assert hm_logits.shape == (2, 8, DEFAULT_IN_H // 4, DEFAULT_IN_W // 4)
    assert torch.all((coords >= 0.0) & (coords <= 1.0))

    gt_kps = torch.rand(2, 8, 2)
    gt_vis = torch.tensor([[2, 2, 1, 1, 2, 2, 2, 0], [2, 2, 2, 2, 1, 1, 2, 2]], dtype=torch.long)
    loss, parts = compute_pose_loss(
        coords, vis_logits, hm_logits, gt_kps, gt_vis, DEFAULT_IN_W, DEFAULT_IN_H
    )
    assert torch.isfinite(loss)
    assert parts["total"] > 0.0

    # Export to ONNX and verify PyTorch vs ONNX Runtime parity < 1e-4.
    onnx_path = tmp_path / "pose_test.onnx"
    export_onnx_model(model, onnx_path, in_w=DEFAULT_IN_W, in_h=DEFAULT_IN_H)
    assert onnx_path.exists()
    assert onnx_path.stat().st_size < 6 * 1024 * 1024

    with torch.no_grad():
        x1 = torch.rand(1, 3, DEFAULT_IN_H, DEFAULT_IN_W)
        pt_out = model(x1).numpy()

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_out = sess.run(["keypoints"], {"images": x1.numpy()})[0]
    assert ort_out.shape == (1, 8, 3)
    assert float(np.max(np.abs(pt_out - ort_out))) < 1e-4


def test_hand_zone_onnx_export_and_inference(tmp_path: Path) -> None:
    onnx_path = tmp_path / "hand_zone_test.onnx"
    export_hand_onnx(onnx_path)
    assert onnx_path.exists()
    assert onnx_path.stat().st_size < 100 * 1024

    # Construct synthetic dark fretboard ROI with a warm skin patch centered at u_norm = 0.45.
    roi = np.full((1, 3, ROI_H, ROI_W), 24.0 / 255.0, dtype=np.float32)
    c0 = int(0.38 * ROI_W)
    c1 = int(0.52 * ROI_W)
    roi[:, 0, 4:28, c0:c1] = 204.0 / 255.0  # R
    roi[:, 1, 4:28, c0:c1] = 152.0 / 255.0  # G
    roi[:, 2, 4:28, c0:c1] = 118.0 / 255.0  # B

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    out = sess.run(["hand_zone"], {"roi": roi})[0][0]
    assert out.shape == (3,)
    assert abs(float(out[0]) - 0.45) < 0.05
    assert float(out[2]) > 0.7


def test_karplus_strong_synth_produces_clean_voiced_audio() -> None:
    sr = 48_000
    freq = midi_to_freq(57.0)  # A3 = 220 Hz
    sig = synthesize_karplus_strong(freq, sample_rate=sr, duration_sec=0.25, seed=123)
    assert sig.shape == (int(0.25 * sr),)
    assert float(np.max(np.abs(sig))) > 0.4
    # Verify dominant FFT bin matches 220 Hz closely.
    window = sig[1000:5096] * np.hanning(4096)
    spec = np.abs(np.fft.rfft(window))
    freqs = np.fft.rfftfreq(4096, d=1.0 / sr)
    peak_hz = float(freqs[int(np.argmax(spec))])
    assert abs(peak_hz - freq) < 12.0


def test_eval_harness_metric_helpers() -> None:
    gt_corners = [[100.0, 200.0], [100.0, 300.0], [800.0, 300.0], [800.0, 200.0]]
    gt_kps = [[100.0, 200.0]] * 8
    frames_gt = [
        {
            "frame_idx": i,
            "keypoints_px": gt_kps,
            "corners_px": gt_corners,
            "visibility": [2, 2, 1, 1, 2, 2, 2, 2],
            "hand_fret": 6.5,
            "active_string": 0,
            "active_fret": 5,
            "active_midi": 45,
        }
        for i in range(4)
    ]
    report = {
        "frames": [
            {
                "tracked": True,
                "keypoints": [{"x": 101.0, "y": 200.0, "confidence": 0.95}] * 8,
                "smoothed_corners": [[c[0] + 1.0, c[1]] for c in gt_corners],
                "hand_zone": {"center_fret": 6.3, "min_fret": 5.0, "max_fret": 7.6, "confidence": 0.9},
                "active_note": {"string": 0, "fret": 5, "midi_pitch": 45, "confidence": 0.95},
            }
            for _ in range(4)
        ]
    }
    meta = {
        "frames_gt": frames_gt,
        "notes_gt": [{"note_name": "A2", "start_frame": 0, "end_frame": 4, "string": 0, "fret": 5}],
    }
    g = compute_geometry_metrics(report, frames_gt)
    f = compute_fusion_metrics(report, meta)
    assert g["tracking_rate_pct"] == 100.0
    assert g["occlusion_survival_pct"] == 100.0
    assert math.isclose(g["mean_corner_err_px"], 1.0, abs_tol=1e-6)
    assert g["jitter_rms_px"] == 0.0
    assert f["note_pos_acc_pct"] == 100.0
    assert f["frame_pos_acc_pct"] == 100.0
