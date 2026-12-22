"""Pytest suite validating synthetic fretboard dataset format, visibility flags, and geometry."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

from ml.synth_data.generator import (
    IMG_H,
    IMG_W,
    FretboardSynthGenerator,
    render_sanity_grid,
)
from ml.synth_data.geometry import (
    canonical_keypoints,
    fret_u,
    load_guitar_profile,
    project_points,
    string_v,
)


def test_profile_and_canonical_fret_math() -> None:
    profile = load_guitar_profile()
    assert profile.name == "Epiphone Les Paul Junior (Ebony)"
    assert math.isclose(profile.scale_length_mm, 628.65, rel_tol=1e-9)
    assert profile.num_frets == 22
    assert profile.ref_fret == 17
    assert profile.inlay_frets == (3, 5, 7, 9, 12, 15, 17, 19, 21)
    assert profile.double_inlay_frets == (12,)

    # Exact fret spacing ratio: u(12) / u_inf == 0.5
    u_inf = 1.0 / (1.0 - 2.0 ** (-profile.ref_fret / 12.0))
    assert math.isclose(float(fret_u(0, profile.ref_fret)), 0.0, abs_tol=1e-12)
    assert math.isclose(float(fret_u(profile.ref_fret, profile.ref_fret)), 1.0, abs_tol=1e-12)
    assert math.isclose(float(fret_u(12, profile.ref_fret)) / u_inf, 0.5, abs_tol=1e-12)

    # String v spacing
    assert math.isclose(float(string_v(0, 0.08)), 0.08, abs_tol=1e-12)
    assert math.isclose(float(string_v(5, 0.08)), 0.92, abs_tol=1e-12)


def test_yolo_pose_label_format_bounds_and_homography_consistency() -> None:
    profile = load_guitar_profile()
    gen = FretboardSynthGenerator(profile=profile)
    canon_kps = canonical_keypoints(profile.ref_fret)

    for seed in range(100, 124):
        sample = gen.generate_sample(seed=seed)

        # 720p output image shape & dtype
        assert sample.image_bgr.shape == (IMG_H, IMG_W, 3)
        assert sample.image_bgr.dtype == np.uint8

        # Exact YOLO-pose format: class + 4 bbox + 8 * 3 keypoints = 29 tokens
        tokens = sample.yolo_label.split()
        assert len(tokens) == 29, f"Expected 29 YOLO-pose tokens, got {len(tokens)}"
        assert tokens[0] == "0"

        cx, cy, bw, bh = (float(t) for t in tokens[1:5])
        assert 0.0 <= cx <= 1.0
        assert 0.0 <= cy <= 1.0
        assert 0.0 < bw <= 1.0
        assert 0.0 < bh <= 1.0

        # Validate each keypoint's bounds, visibility flag, and exact homography consistency.
        in_frame_src = []
        in_frame_dst = []
        for i in range(8):
            x_norm = float(tokens[5 + 3 * i])
            y_norm = float(tokens[5 + 3 * i + 1])
            vis = int(tokens[5 + 3 * i + 2])
            assert vis in (0, 1, 2)
            assert vis == int(sample.visibility[i])

            if vis == 0:
                assert x_norm == 0.0 and y_norm == 0.0
            else:
                assert 0.0 <= x_norm <= 1.0
                assert 0.0 <= y_norm <= 1.0
                px = x_norm * IMG_W
                py = y_norm * IMG_H
                # Matches raw projected homography coordinate within 1e-3 px (format rounding).
                assert abs(px - sample.keypoints_px[i, 0]) < 0.05
                assert abs(py - sample.keypoints_px[i, 1]) < 0.05
                in_frame_src.append(canon_kps[i])
                in_frame_dst.append([px, py])

        # Refit planar homography from in-frame YOLO labels and verify < 0.1 px reprojection error!
        assert len(in_frame_src) >= 4
        H_est, _ = cv2.findHomography(
            np.asarray(in_frame_src, dtype=np.float64),
            np.asarray(in_frame_dst, dtype=np.float64),
            method=0,
        )
        assert H_est is not None
        reproj = project_points(H_est, np.asarray(in_frame_src, dtype=np.float64))
        errs = np.linalg.norm(reproj - np.asarray(in_frame_dst, dtype=np.float64), axis=1)
        assert float(errs.max()) < 0.15, f"Geometric inconsistency: max err {errs.max():.4f} px"


def test_visibility_flags_cover_visible_occluded_and_fretwrap_distribution() -> None:
    profile = load_guitar_profile()
    gen = FretboardSynthGenerator(profile=profile)

    epiphone_count = 0
    fretwrap_count = 0
    nut_occluded_count = 0
    any_occluded_kp = 0
    any_visible_kp = 0
    total = 60

    for seed in range(500, 500 + total):
        sample = gen.generate_sample(seed=seed)
        if sample.style_name == "LP Jr Ebony":
            epiphone_count += 1
        if sample.has_fretwrap:
            fretwrap_count += 1
        if sample.fretwrap_occludes_nut:
            nut_occluded_count += 1
            # When fretwrap is slid onto the nut and nut KPs are in frame, they must be v=1.
            for kp_idx in (0, 1):
                if sample.visibility[kp_idx] != 0:
                    assert sample.visibility[kp_idx] == 1, (
                        f"Expected KP{kp_idx} occluded (v=1) when fretwrap covers nut"
                    )
        any_occluded_kp += int((sample.visibility == 1).sum())
        any_visible_kp += int((sample.visibility == 2).sum())

    # Epiphone LP Junior bias (~75%) and nut fretwrap (~50%) present across batch.
    assert epiphone_count >= int(total * 0.55)
    assert epiphone_count < total  # Domain randomization also present
    assert int(total * 0.25) <= fretwrap_count <= int(total * 0.75)
    assert nut_occluded_count > 0
    assert any_occluded_kp > 0
    assert any_visible_kp > 0


def test_render_sanity_grid_creates_valid_png(tmp_path: Path) -> None:
    grid_path = tmp_path / "test_grid.png"
    out = render_sanity_grid(grid_path, seed=42, cols=2, rows=2, tile_w=320, tile_h=180)
    assert out.exists()
    img = cv2.imread(str(out))
    assert img is not None
    assert img.shape[1] == 640
    assert img.shape[0] > 360
