"""Exact canonical fretboard geometry and 3D pinhole camera homography projection."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import tomllib

import numpy as np


@dataclass(frozen=True)
class GuitarProfileConfig:
    """Python mirror of `configs/guitar_profile.toml`."""

    name: str = "Epiphone Les Paul Junior (Ebony)"
    scale_length_mm: float = 628.65
    num_frets: int = 22
    ref_fret: int = 17
    tuning_midi: tuple[int, ...] = (40, 45, 50, 55, 59, 64)
    string_margin_ratio: float = 0.08
    inlay_frets: tuple[int, ...] = (3, 5, 7, 9, 12, 15, 17, 19, 21)
    double_inlay_frets: tuple[int, ...] = (12,)
    fretboard_style: str = "dark_unbound"


def load_guitar_profile(path: str | Path | None = None) -> GuitarProfileConfig:
    """Load `GuitarProfileConfig` from `configs/guitar_profile.toml` if present."""
    if path is None:
        default_path = Path(__file__).resolve().parents[2] / "configs" / "guitar_profile.toml"
        if not default_path.exists():
            return GuitarProfileConfig()
        path = default_path
    with open(path, "rb") as f:
        data = tomllib.load(f)
    return GuitarProfileConfig(
        name=str(data["name"]),
        scale_length_mm=float(data["scale_length_mm"]),
        num_frets=int(data["num_frets"]),
        ref_fret=int(data["ref_fret"]),
        tuning_midi=tuple(int(x) for x in data["tuning_midi"]),
        string_margin_ratio=float(data["string_margin_ratio"]),
        inlay_frets=tuple(int(x) for x in data["inlay_frets"]),
        double_inlay_frets=tuple(int(x) for x in data["double_inlay_frets"]),
        fretboard_style=str(data["fretboard_style"]),
    )


def fret_u(fret: float | np.ndarray, ref_fret: int = 17) -> float | np.ndarray:
    """Exact canonical longitudinal position u(n) = (1 - 2^(-n/12)) / (1 - 2^(-N_ref/12))."""
    denom = 1.0 - 2.0 ** (-float(ref_fret) / 12.0)
    return (1.0 - np.power(2.0, -np.asarray(fret, dtype=np.float64) / 12.0)) / denom


def string_v(string_idx: float | np.ndarray, margin: float = 0.08) -> float | np.ndarray:
    """Exact canonical transverse string coordinate v(s) = m + (1 - 2m) * s / 5."""
    return margin + (1.0 - 2.0 * margin) * (np.asarray(string_idx, dtype=np.float64) / 5.0)


def canonical_keypoints(ref_fret: int = 17) -> np.ndarray:
    """Return the 8 canonical keypoints KP0..KP7 in `(u, v)` space with shape `(8, 2)`."""
    u0 = float(fret_u(0.0, ref_fret))
    u5 = float(fret_u(5.0, ref_fret))
    u12 = float(fret_u(12.0, ref_fret))
    u_ref = float(fret_u(float(ref_fret), ref_fret))
    return np.array(
        [
            [u0, 0.0],
            [u0, 1.0],
            [u5, 0.0],
            [u5, 1.0],
            [u12, 0.0],
            [u12, 1.0],
            [u_ref, 0.0],
            [u_ref, 1.0],
        ],
        dtype=np.float64,
    )


def project_points(H: np.ndarray, uv_pts: np.ndarray) -> np.ndarray:
    """Project `(N, 2)` points through 3x3 homography `H` -> `(N, 2)` pixel coordinates."""
    pts = np.asarray(uv_pts, dtype=np.float64)
    ones = np.ones((pts.shape[0], 1), dtype=np.float64)
    hom = np.hstack([pts, ones]) @ H.T
    w = np.where(np.abs(hom[:, 2:3]) < 1e-12, 1e-12, hom[:, 2:3])
    return hom[:, :2] / w


def sample_camera_homography(
    rng: np.random.Generator,
    img_w: int = 1280,
    img_h: int = 720,
    neck_aspect: float = 0.128,
    flip_horizontal: bool = False,
    allow_edge_crop: bool = True,
) -> np.ndarray:
    """Sample a physically grounded 3D pinhole camera homography `H: (u, v) -> (x_px, y_px)`.

    Maps the canonical plane `u in [0, 1]` (Nut -> Fret 17), `v in [0, 1]` (Low-E -> High-E)
    placed at `Z = 0` in 3D world space into a `img_w x img_h` webcam image with realistic
    3D yaw/pitch/roll perspective foreshortening.
    """
    # Physical world coordinates on Z=0 plane centered near mid-neck (u = 0.55, v = 0.5):
    # X = (u - 0.55) * L_world * sign, Y = (v - 0.5) * (L_world * neck_aspect)
    l_world = 1.0
    w_world = l_world * neck_aspect
    x_sign = -1.0 if flip_horizontal else 1.0

    # Affine map from canonical (u, v, 1) -> 3D plane (X, Y, 1)
    m_uv_to_plane = np.array(
        [
            [x_sign * l_world, 0.0, -0.55 * x_sign * l_world],
            [0.0, w_world, -0.5 * w_world],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    # Pinhole camera intrinsics (typical 60-78 deg horizontal FoV webcam).
    focal = rng.uniform(0.85, 1.30) * img_w
    K = np.array(
        [
            [focal, 0.0, img_w * 0.5],
            [0.0, focal, img_h * 0.5],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    # Sample 3D rotations:
    # - roll (in-plane neck tilt): mostly -34..+34 deg, occasionally steeper
    if rng.random() < 0.85:
        roll_deg = rng.uniform(-34.0, 34.0)
    else:
        roll_deg = rng.uniform(-52.0, 52.0)
    # - yaw (neck angled toward/away from webcam): -36..+36 deg
    yaw_deg = rng.uniform(-36.0, 36.0)
    # - pitch (tilting fretboard face slightly up/down toward camera): -28..+28 deg
    pitch_deg = rng.uniform(-28.0, 28.0)

    rx = np.deg2rad(pitch_deg)
    ry = np.deg2rad(yaw_deg)
    rz = np.deg2rad(roll_deg)

    Rx = np.array(
        [[1.0, 0.0, 0.0], [0.0, np.cos(rx), -np.sin(rx)], [0.0, np.sin(rx), np.cos(rx)]]
    )
    Ry = np.array(
        [[np.cos(ry), 0.0, np.sin(ry)], [0.0, 1.0, 0.0], [-np.sin(ry), 0.0, np.cos(ry)]]
    )
    Rz = np.array(
        [[np.cos(rz), -np.sin(rz), 0.0], [np.sin(rz), np.cos(rz), 0.0], [0.0, 0.0, 1.0]]
    )
    R = Rz @ Ry @ Rx

    # Distance Z controls apparent neck width in image (~40% to ~95% of frame width).
    z_dist = rng.uniform(1.18, 2.35)
    if allow_edge_crop and rng.random() < 0.22:
        # Occasionally allow partial neck cropping at frame edges so v=0 out-of-frame is learned.
        tx = rng.uniform(-0.34, 0.34) * z_dist
        ty = rng.uniform(-0.22, 0.22) * z_dist
    else:
        tx = rng.uniform(-0.16, 0.16) * z_dist
        ty = rng.uniform(-0.15, 0.15) * z_dist

    t = np.array([[tx], [ty], [z_dist]], dtype=np.float64)

    # Planar homography from plane (X, Y, 1) -> image pixels: H_plane = K @ [r1, r2, t]
    H_plane = K @ np.hstack([R[:, 0:2], t])
    H = H_plane @ m_uv_to_plane
    H /= H[2, 2]
    return H
