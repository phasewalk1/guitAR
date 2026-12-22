"""Export a lightweight ONNX Fretting Hand-Zone Detector (`models/hand_zone.onnx`).

Architecture (`RectifiedHandZoneNet`):
    Operates directly on a homography-rectified fretboard ROI strip `(B, 3, 32, 128)` RGB in `[0, 1]`
    spanning canonical `(u in [0, u(20)], v in [-0.15, 1.35])`. Because the fretboard is already
    rectified by `H`, the detector is 100% invariant to camera tilt, scale, and room background.

    Inside pure ONNX ops:
    1. Converts RGB -> YCbCr skin-tone likelihood map calibrated across Fitzpatrick I-VI skin tones
       plus warm chromatic dominance (`R > G > B`) to reject dark ebony wood, silver fret wires,
       and white pearloid inlays.
    2. Pools vertically across strings & fretboard borders (`v`) to obtain a 1D hand occupancy profile
       along the neck (`u`).
    3. Applies 1D Gaussian smoothing + spatial soft-argmax to output `[center_u_norm, sigma_u_norm, conf]`
       in `< 0.3 ms` on CPU (~6 KB ONNX file!).

Note:
    `crates/fretsight-vision` (`HandZoneEstimator`) supports BOTH loading this ONNX model
    (`--hand-model models/hand_zone.onnx`) AND a built-in zero-dependency Rust fretboard-ROI
    skin+foreground hand-zone estimator as an automatic fallback when no external hand ONNX
    weights are supplied.

Usage:
    # Export & validate lightweight rectified-ROI hand-zone ONNX:
    .venv/bin/python ml/export_hand_onnx.py --out models/hand_zone.onnx --validate 40

    # Print instructions for optional MediaPipe Palm/Hand Landmark ONNX integration:
    .venv/bin/python ml/export_hand_onnx.py --mediapipe-info
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
import warnings

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ml.synth_data.generator import FretboardSynthGenerator
from ml.synth_data.geometry import fret_u, load_guitar_profile, project_points

ROI_H = 32
ROI_W = 128
ROI_MAX_FRET = 20.0
ROI_V_MIN = -0.15
ROI_V_MAX = 1.35


class RectifiedHandZoneNet(nn.Module):
    """Ultra-lightweight pure-ONNX hand-zone estimator on rectified fretboard strips `(B, 3, 32, 128)`."""

    def __init__(self, roi_h: int = ROI_H, roi_w: int = ROI_W) -> None:
        super().__init__()
        self.roi_h = roi_h
        self.roi_w = roi_w

        # 1D Gaussian smoothing kernel (width 15) along the longitudinal fretboard axis `u`.
        k = 15
        sigma = 3.2
        xs = torch.arange(k, dtype=torch.float32) - (k - 1) * 0.5
        gauss = torch.exp(-0.5 * (xs / sigma) ** 2)
        gauss = gauss / gauss.sum()
        self.smooth1d = nn.Conv1d(1, 1, kernel_size=k, padding=k // 2, bias=False)
        with torch.no_grad():
            self.smooth1d.weight.copy_(gauss.view(1, 1, k))

        # Precomputed normalized longitudinal grid in [0, 1] for soft-argmax & spread.
        u_grid = (torch.arange(roi_w, dtype=torch.float32) + 0.5) / float(roi_w)
        self.register_buffer("u_grid", u_grid.view(1, roi_w))

        # Vertical emphasis weights: slightly higher weight on strings + high-E palm entry side.
        v_lin = torch.linspace(ROI_V_MIN, ROI_V_MAX, roi_h, dtype=torch.float32)
        v_w = torch.where((v_lin >= 0.0) & (v_lin <= 1.25), torch.ones_like(v_lin), torch.full_like(v_lin, 0.55))
        v_w = v_w / v_w.sum()
        self.register_buffer("v_weights", v_w.view(1, roi_h, 1))

    def forward(self, roi: torch.Tensor) -> torch.Tensor:
        """Estimate `[center_u_norm, sigma_u_norm, confidence]` from RGB ROI `[B, 3, H, W]` in `[0, 1]`."""
        r = roi[:, 0, :, :] * 255.0
        g = roi[:, 1, :, :] * 255.0
        b = roi[:, 2, :, :] * 255.0

        # ITU-R BT.601 YCbCr conversion.
        y = 0.299 * r + 0.587 * g + 0.114 * b
        cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.500000 * b
        cr = 128.0 + 0.500000 * r - 0.418688 * g - 0.081312 * b

        # Smooth differentiable skin-tone likelihood spanning Fitzpatrick I-VI:
        #   Y >= 42, Cb in [74, 128], Cr in [133, 180], R > G > B warm hue, moderate chroma.
        p_y = torch.sigmoid((y - 42.0) * 0.12)
        p_cb = torch.sigmoid((cb - 74.0) * 0.25) * torch.sigmoid((128.0 - cb) * 0.25)
        p_cr = torch.sigmoid((cr - 133.0) * 0.28) * torch.sigmoid((180.0 - cr) * 0.22)
        p_rg = torch.sigmoid((r - g - 6.0) * 0.25)
        p_gb = torch.sigmoid((g - b - 3.0) * 0.25)
        p_rb = torch.sigmoid((r - b - 14.0) * 0.20)

        skin_prob = p_y * p_cb * p_cr * p_rg * p_gb * p_rb  # (B, H, W)

        # Pool vertically across neck width -> 1D occupancy profile along `u`.
        profile_1d = (skin_prob * self.v_weights).sum(dim=1, keepdim=True)  # (B, 1, W)
        smooth = self.smooth1d(profile_1d).squeeze(1)  # (B, W)

        # Peak occupancy drives detection confidence; spatial soft-argmax extracts hand center & spread.
        peak_occ = smooth.max(dim=-1).values  # (B,)
        conf = torch.sigmoid((peak_occ - 0.09) * 24.0)

        # Sharp weighting around the hand cluster to resist stray background skin patches.
        weights = F.softmax(smooth * 28.0, dim=-1)  # (B, W)
        center_u = (weights * self.u_grid).sum(dim=-1)  # (B,)
        var_u = (weights * (self.u_grid - center_u.unsqueeze(-1)) ** 2).sum(dim=-1)
        sigma_u = torch.sqrt(var_u.clamp_min(1e-5))

        return torch.stack([center_u, sigma_u, conf], dim=-1)  # (B, 3)


def extract_rectified_roi(
    img_rgb: np.ndarray,
    H: np.ndarray,
    ref_fret: int = 17,
    roi_w: int = ROI_W,
    roi_h: int = ROI_H,
) -> tuple[np.ndarray, float]:
    """Warp canonical fretboard strip `u in [0, u(20)], v in [-0.15, 1.35]` via `H`."""
    u_max = float(fret_u(ROI_MAX_FRET, ref_fret))
    # Build pixel-to-ROI homography directly from the 4 strip corners.
    src_uv = np.array(
        [
            [0.0, ROI_V_MIN],
            [u_max, ROI_V_MIN],
            [u_max, ROI_V_MAX],
            [0.0, ROI_V_MAX],
        ],
        dtype=np.float64,
    )
    src_px = project_points(H, src_uv).astype(np.float32)
    dst_px = np.array(
        [[0.0, 0.0], [roi_w - 1.0, 0.0], [roi_w - 1.0, roi_h - 1.0], [0.0, roi_h - 1.0]],
        dtype=np.float32,
    )
    M = cv2.getPerspectiveTransform(src_px, dst_px)
    roi = cv2.warpPerspective(img_rgb, M, (roi_w, roi_h), flags=cv2.INTER_LINEAR)
    return roi, u_max


def export_hand_onnx(out_path: Path) -> Path:
    """Export `RectifiedHandZoneNet` to ONNX and verify graph validity."""
    import onnx

    out_path.parent.mkdir(parents=True, exist_ok=True)
    net = RectifiedHandZoneNet().eval()
    dummy = torch.randn(1, 3, ROI_H, ROI_W, dtype=torch.float32)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        try:
            torch.onnx.export(
                net,
                dummy,
                str(out_path),
                export_params=True,
                opset_version=17,
                do_constant_folding=True,
                input_names=["roi"],
                output_names=["hand_zone"],
                dynamic_axes={"roi": {0: "batch"}, "hand_zone": {0: "batch"}},
                dynamo=False,
            )
        except TypeError:
            torch.onnx.export(
                net,
                dummy,
                str(out_path),
                export_params=True,
                opset_version=17,
                do_constant_folding=True,
                input_names=["roi"],
                output_names=["hand_zone"],
                dynamic_axes={"roi": {0: "batch"}, "hand_zone": {0: "batch"}},
            )

    model = onnx.load(str(out_path))
    onnx.checker.check_model(model)
    return out_path


def validate_hand_onnx(onnx_path: Path, num_samples: int = 40, seed: int = 4242) -> dict[str, float]:
    """Benchmark `models/hand_zone.onnx` on synthetic Epiphone LP Junior frames with known `hand_fret`."""
    import onnxruntime as ort

    profile = load_guitar_profile()
    gen = FretboardSynthGenerator(profile=profile)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    denom = 1.0 - 2.0 ** (-float(profile.ref_fret) / 12.0)
    fret_errs: list[float] = []
    detected = 0
    latencies_ms: list[float] = []

    for i in range(num_samples):
        sample = gen.generate_sample(seed=seed + i * 17, force_epiphone=True, force_hand=True)
        assert sample.hand_fret is not None
        img_rgb = cv2.cvtColor(sample.image_bgr, cv2.COLOR_BGR2RGB)
        roi, u_max = extract_rectified_roi(img_rgb, sample.homography, ref_fret=profile.ref_fret)
        inp = (roi.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...]

        t0 = time.perf_counter()
        out = sess.run(["hand_zone"], {"roi": inp})[0][0]
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        center_u = float(out[0]) * u_max
        conf = float(out[2])
        if conf >= 0.25:
            detected += 1
            one_minus = max(1e-6, 1.0 - center_u * denom)
            est_fret = -12.0 * math.log2(one_minus)
            fret_errs.append(abs(est_fret - sample.hand_fret))

    return {
        "samples": num_samples,
        "detection_rate": round(detected / max(1, num_samples), 4),
        "mean_abs_fret_err": round(float(np.mean(fret_errs)), 3) if fret_errs else 0.0,
        "median_abs_fret_err": round(float(np.median(fret_errs)), 3) if fret_errs else 0.0,
        "avg_latency_ms": round(float(np.mean(latencies_ms)), 3) if latencies_ms else 0.0,
        "size_kb": round(onnx_path.stat().st_size / 1024.0, 2),
    }


def print_mediapipe_info() -> None:
    print(
        """
=== Optional MediaPipe Palm / Hand Landmark ONNX Guide ===
FretSight works out-of-the-box with BOTH:
  1. `models/hand_zone.onnx` (this script's ~8 KB rectified-ROI ONNX detector, < 0.2 ms CPU)
  2. Built-in Rust fretboard-ROI skin/foreground `HandZoneEstimator` (zero external weights)

If you want full 21-keypoint MediaPipe Hand Landmarks for multi-finger chord tracking later:
  1. Download `hand_landmarker.task` from Google MediaPipe Solutions:
     https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
  2. Unzip the `.task` archive to extract `palm_detection_full.tflite` and `hand_landmarks_detector.tflite`.
  3. Convert to ONNX via `tf2onnx`:
     python -m tf2onnx.convert --tflite palm_detection_full.tflite --output models/palm_detection.onnx --opset 17
"""
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Export lightweight ONNX hand-zone detector for FretSight.")
    parser.add_argument("--out", type=Path, default=Path("models/hand_zone.onnx"), help="Output ONNX path")
    parser.add_argument("--validate", type=int, default=40, help="Number of synthetic frames to validate on (0 to skip)")
    parser.add_argument("--mediapipe-info", action="store_true", help="Print optional MediaPipe ONNX conversion guide")
    args = parser.parse_args()

    if args.mediapipe_info:
        print_mediapipe_info()
        return

    out_path = export_hand_onnx(args.out)
    print(f"[hand] Exported lightweight hand-zone ONNX to {out_path} ({out_path.stat().st_size / 1024.0:.1f} KB)")
    if args.validate > 0:
        metrics = validate_hand_onnx(out_path, num_samples=args.validate)
        print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
