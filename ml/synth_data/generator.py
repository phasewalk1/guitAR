"""Procedural synthetic 720p fretboard dataset generator with exact YOLO-pose 8-KP labels.

Biased (~75%) toward the Epiphone Les Paul Junior (Ebony) — dark matte unbound ebony/laurel
fretboard, white pearloid dot inlays at [3, 5, 7, 9, double-12, 15, 17, 19, 21], metallic
fret wires, 6 tapered strings, gloss-black body cutout with white-bevel black pickguard and
cream humbucker/dogear ring near frets 16-22, and a randomized black Ernie Ball-style nut
fretwrap (~50% of images) — plus ~25% domain randomization across maple/rosewood/bound necks.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import math

import cv2
import numpy as np
from PIL import Image

from ml.synth_data.geometry import (
    GuitarProfileConfig,
    canonical_keypoints,
    fret_u,
    load_guitar_profile,
    project_points,
    sample_camera_homography,
    string_v,
)

IMG_W = 1280
IMG_H = 720

# Canonical guitar canvas dimensions and exact affine mapping from (u, v) -> canvas (cx, cy).
# u = 0 (nut) maps to cx = 230; u = 1 (fret 17) maps to cx = 1030 (800 px span).
# v = 0 (Low-E) maps to cy = 228; v = 1 (High-E) maps to cy = 332 (104 px span).
CANON_W = 1660
CANON_H = 600
CANON_U0_X = 230.0
CANON_U_SPAN = 800.0
CANON_V0_Y = 248.0
CANON_V_SPAN = 104.0


def _uv_to_canvas_matrix() -> np.ndarray:
    return np.array(
        [
            [CANON_U_SPAN, 0.0, CANON_U0_X],
            [0.0, CANON_V_SPAN, CANON_V0_Y],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


M_UV_TO_CANVAS = _uv_to_canvas_matrix()
M_CANVAS_TO_UV = np.linalg.inv(M_UV_TO_CANVAS)


@dataclass(frozen=True)
class GuitarAppearance:
    """Visual styling parameters for a single procedural guitar render."""

    preset_name: str
    is_epiphone_lp_jr: bool
    wood_bgr_dark: tuple[int, int, int]
    wood_bgr_light: tuple[int, int, int]
    has_binding: bool
    binding_bgr: tuple[int, int, int]
    inlay_bgr: tuple[int, int, int]
    inlay_shape: str  # "dot" or "trapezoid"
    body_bgr: tuple[int, int, int]
    body_gloss: float
    pickguard_bgr: tuple[int, int, int]
    pickguard_bevel_bgr: tuple[int, int, int] | None
    pickup_ring_bgr: tuple[int, int, int]
    nut_bgr: tuple[int, int, int]
    headstock_bgr: tuple[int, int, int]


@dataclass
class SynthSample:
    """One rendered 720p synthetic frame with exact ground-truth geometry and YOLO-pose labels."""

    image_bgr: np.ndarray
    homography: np.ndarray
    keypoints_px: np.ndarray  # shape (8, 2), raw projected image coordinates
    visibility: np.ndarray  # shape (8,), int values in {0, 1, 2}
    bbox_norm: tuple[float, float, float, float]  # (cx, cy, w, h) in [0, 1]
    yolo_label: str
    style_name: str
    has_fretwrap: bool
    fretwrap_occludes_nut: bool
    has_hand: bool
    hand_fret: float | None
    has_motion_blur: bool


def _sample_appearance(rng: np.random.Generator) -> GuitarAppearance:
    """Sample Epiphone LP Junior (Ebony) ~75% of the time, else domain-randomized finishes."""
    u = rng.random()
    if u < 0.75:
        # Epiphone Les Paul Junior (Ebony): dark unbound ebony/laurel, pearloid dots,
        # gloss-black body, white-bevel black pickguard, cream humbucker/dogear ring.
        tone_jit = rng.integers(-6, 7, size=3)
        wood_dark = tuple(int(np.clip(c + j, 14, 52)) for c, j in zip((22, 26, 32), tone_jit))
        wood_light = tuple(int(np.clip(c + j, 28, 74)) for c, j in zip((38, 46, 56), tone_jit))
        body_jit = int(rng.integers(-5, 9))
        body_c = tuple(int(np.clip(c + body_jit, 10, 32)) for c in (17, 17, 19))
        nut_bgr = (228, 236, 240) if rng.random() < 0.75 else (34, 34, 38)
        return GuitarAppearance(
            preset_name="LP Jr Ebony",
            is_epiphone_lp_jr=True,
            wood_bgr_dark=wood_dark,
            wood_bgr_light=wood_light,
            has_binding=False,
            binding_bgr=(220, 225, 225),
            inlay_bgr=(226, 230, 234),
            inlay_shape="dot",
            body_bgr=body_c,
            body_gloss=float(rng.uniform(0.65, 1.0)),
            pickguard_bgr=(24, 24, 27),
            pickguard_bevel_bgr=(232, 236, 240),
            pickup_ring_bgr=(190, 222, 238),  # warm vintage cream (BGR)
            nut_bgr=nut_bgr,
            headstock_bgr=(19, 19, 22),
        )
    if u < 0.85:
        # Maple unbound neck (black dot inlays, varied body colors).
        body_choices = [
            (28, 45, 145),   # Fiesta/candy red
            (180, 215, 232), # Vintage cream
            (130, 82, 34),   # Lake placid blue
            (32, 32, 36),    # Black
        ]
        body_bgr = body_choices[int(rng.integers(0, len(body_choices)))]
        return GuitarAppearance(
            preset_name="Maple Unbound",
            is_epiphone_lp_jr=False,
            wood_bgr_dark=(122, 168, 206),
            wood_bgr_light=(154, 198, 232),
            has_binding=False,
            binding_bgr=(225, 230, 232),
            inlay_bgr=(30, 32, 36),
            inlay_shape="dot",
            body_bgr=body_bgr,
            body_gloss=float(rng.uniform(0.45, 0.85)),
            pickguard_bgr=(232, 236, 238),
            pickguard_bevel_bgr=(35, 35, 38),
            pickup_ring_bgr=(230, 232, 234),
            nut_bgr=(230, 236, 240),
            headstock_bgr=(140, 184, 218),
        )
    if u < 0.94:
        # Rosewood bound neck (cream edge binding, pearloid dot/trapezoid inlays).
        body_choices = [
            (26, 56, 138),   # Cherry burst
            (32, 92, 172),   # Honey/tobacco burst
            (215, 225, 232), # Alpine white
        ]
        body_bgr = body_choices[int(rng.integers(0, len(body_choices)))]
        return GuitarAppearance(
            preset_name="Rosewood Bound",
            is_epiphone_lp_jr=False,
            wood_bgr_dark=(36, 48, 72),
            wood_bgr_light=(56, 76, 108),
            has_binding=True,
            binding_bgr=(202, 224, 238),
            inlay_bgr=(224, 230, 234),
            inlay_shape="trapezoid" if rng.random() < 0.45 else "dot",
            body_bgr=body_bgr,
            body_gloss=float(rng.uniform(0.55, 0.95)),
            pickguard_bgr=(198, 224, 238),
            pickguard_bevel_bgr=None,
            pickup_ring_bgr=(196, 224, 238),
            nut_bgr=(215, 232, 240),
            headstock_bgr=(26, 24, 28),
        )
    # Pau Ferro / Walnut unbound neck.
    return GuitarAppearance(
        preset_name="Walnut Unbound",
        is_epiphone_lp_jr=False,
        wood_bgr_dark=(42, 54, 68),
        wood_bgr_light=(68, 86, 108),
        has_binding=False,
        binding_bgr=(210, 220, 228),
        inlay_bgr=(215, 225, 230),
        inlay_shape="dot",
        body_bgr=(58, 62, 68),
        body_gloss=float(rng.uniform(0.35, 0.75)),
        pickguard_bgr=(28, 30, 34),
        pickguard_bevel_bgr=(218, 222, 226),
        pickup_ring_bgr=(34, 34, 38),
        nut_bgr=(224, 230, 234),
        headstock_bgr=(38, 44, 52),
    )


def _generate_wood_grain(
    rng: np.random.Generator,
    width: int,
    height: int,
    bgr_dark: tuple[int, int, int],
    bgr_light: tuple[int, int, int],
) -> np.ndarray:
    """Generate realistic horizontal anisotropic wood grain texture `(height, width, 3)` uint8."""
    # Multi-scale horizontal fiber streaks by stretching smooth random noise horizontally.
    coarse = rng.random((max(4, height // 4), max(8, width // 48)), dtype=np.float32)
    coarse = cv2.resize(coarse, (width, height), interpolation=cv2.INTER_CUBIC)

    medium = rng.random((max(8, height // 2), max(16, width // 20)), dtype=np.float32)
    medium = cv2.resize(medium, (width, height), interpolation=cv2.INTER_LINEAR)

    # Subtle wavy grain modulation along y.
    y_idx = np.linspace(0.0, rng.uniform(2.0, 5.0) * math.pi, height, dtype=np.float32)[:, None]
    x_idx = np.linspace(0.0, rng.uniform(1.0, 3.0) * math.pi, width, dtype=np.float32)[None, :]
    wave = 0.5 + 0.5 * np.sin(y_idx + 0.35 * np.sin(x_idx + rng.uniform(0.0, 6.28)))

    # Fine wood pores (horizontal dashes).
    pores = rng.random((height, max(32, width // 6)), dtype=np.float32)
    pores = cv2.resize(pores, (width, height), interpolation=cv2.INTER_LINEAR)
    pores = (pores > 0.88).astype(np.float32) * 0.25

    t = np.clip(0.45 * coarse + 0.35 * medium + 0.20 * wave - pores, 0.0, 1.0)
    dark = np.array(bgr_dark, dtype=np.float32)[None, None, :]
    light = np.array(bgr_light, dtype=np.float32)[None, None, :]
    tex = dark * (1.0 - t[:, :, None]) + light * t[:, :, None]
    return np.clip(tex, 0, 255).astype(np.uint8)


def _render_canonical_guitar(
    rng: np.random.Generator,
    profile: GuitarProfileConfig,
    appearance: GuitarAppearance,
    has_fretwrap: bool,
    fretwrap_occludes_nut: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Render the complete guitar assembly in canonical canvas coordinates.

    Returns:
        canon_bgr: `(CANON_H, CANON_W, 3)` uint8 guitar appearance
        canon_alpha: `(CANON_H, CANON_W)` uint8 mask (255 on guitar, 0 background)
        canon_fretwrap_occ: `(CANON_H, CANON_W)` uint8 mask (255 where fretwrap covers fretboard)
    """
    canvas = np.zeros((CANON_H, CANON_W, 3), dtype=np.uint8)
    alpha = np.zeros((CANON_H, CANON_W), dtype=np.uint8)
    fretwrap_occ = np.zeros((CANON_H, CANON_W), dtype=np.uint8)

    u_to_x = lambda u: int(round(CANON_U0_X + float(u) * CANON_U_SPAN))
    v_to_y = lambda v: int(round(CANON_V0_Y + float(v) * CANON_V_SPAN))

    u_end = float(fret_u(profile.num_frets, profile.ref_fret))
    x_nut = u_to_x(0.0)
    x_f16 = u_to_x(fret_u(16.0, profile.ref_fret))
    x_end = u_to_x(u_end)
    y_top = v_to_y(0.0)
    y_bot = v_to_y(1.0)

    # 1. Guitar body silhouette around frets 16..22+ (smooth curved Les Paul Junior single-cutaway).
    body_pts = np.array(
        [
            [x_f16 - 10, y_top - 4],
            [x_f16 + 22, y_top - 58],
            [x_f16 + 85, y_top - 128],
            [x_f16 + 180, y_top - 178],
            [x_f16 + 315, y_top - 208],
            [x_f16 + 445, y_top - 222],
            [x_f16 + 565, y_top - 200],
            [x_f16 + 635, y_top - 125],
            [x_f16 + 662, (y_top + y_bot) // 2],
            [x_f16 + 635, y_bot + 135],
            [x_f16 + 560, y_bot + 210],
            [x_f16 + 430, y_bot + 232],
            [x_f16 + 295, y_bot + 218],
            [x_f16 + 155, y_bot + 195],
            [x_f16 + 68, y_bot + 152],
            [x_f16 + 24, y_bot + 95],
            [x_f16 + 48, y_bot + 54],  # classic Les Paul single cutaway horn dip
            [x_f16 + 18, y_bot + 14],
            [x_f16 - 4, y_bot + 3],
        ],
        dtype=np.int32,
    )
    body_pts[:, 0] = np.clip(body_pts[:, 0], 0, CANON_W - 1)
    body_pts[:, 1] = np.clip(body_pts[:, 1], 0, CANON_H - 1)
    body_mask = np.zeros((CANON_H, CANON_W), dtype=np.uint8)
    cv2.fillPoly(body_mask, [body_pts], 255)
    cv2.fillPoly(canvas, [body_pts], appearance.body_bgr)
    cv2.fillPoly(alpha, [body_pts], 255)

    # Subtle body edge rim highlight for realistic gloss-black depth.
    rim_col = tuple(min(255, c + 36) for c in appearance.body_bgr)
    cv2.polylines(canvas, [body_pts], True, rim_col, 2, cv2.LINE_AA)

    # Gloss lacquer specular sweep across the guitar body.
    if appearance.body_gloss > 0.1:
        yy, xx = np.mgrid[0:CANON_H, 0:CANON_W].astype(np.float32)
        angle = rng.uniform(0.35, 1.15)
        offset = rng.uniform(0.60, 0.92) * CANON_W
        band = np.exp(-(((xx * math.cos(angle) + yy * math.sin(angle)) - offset) / 85.0) ** 2)
        spec_strength = appearance.body_gloss * rng.uniform(36.0, 72.0)
        body_bool = body_mask > 0
        for c in range(3):
            chan = canvas[:, :, c].astype(np.float32)
            chan[body_bool] += band[body_bool] * spec_strength
            canvas[:, :, c] = np.clip(chan, 0, 255).astype(np.uint8)

    # 2. Pickguard (for Epiphone LP Jr: black pickguard with crisp white bevel edge on High-E side).
    pg_pts = np.array(
        [
            [x_f16 + 22, y_bot + 6],
            [x_end + 10, y_bot + 5],
            [x_end + 12, y_bot + 42],
            [x_end + 165, y_bot + 34],
            [x_end + 225, y_bot + 115],
            [x_end + 125, y_bot + 166],
            [x_f16 + 68, y_bot + 128],
            [x_f16 + 50, y_bot + 62],
        ],
        dtype=np.int32,
    )
    if appearance.pickguard_bevel_bgr is not None:
        cv2.fillPoly(canvas, [pg_pts], appearance.pickguard_bevel_bgr)
        cv2.polylines(canvas, [pg_pts], True, appearance.pickguard_bevel_bgr, 5, cv2.LINE_AA)
    cv2.fillPoly(canvas, [pg_pts], appearance.pickguard_bgr)
    if appearance.pickguard_bevel_bgr is not None:
        cv2.polylines(canvas, [pg_pts], True, appearance.pickguard_bevel_bgr, 3, cv2.LINE_AA)
    for sx, sy in [(x_f16 + 44, y_bot + 26), (x_end + 88, y_bot + 138), (x_end + 184, y_bot + 84)]:
        if 0 <= sx < CANON_W and 0 <= sy < CANON_H:
            cv2.circle(canvas, (sx, sy), 3, (195, 200, 205), -1, cv2.LINE_AA)

    # 3. Cream humbucker / dogear pickup mounting ring + chrome wraparound bridge & control knobs.
    pu_x1 = min(CANON_W - 8, x_end + 28)
    pu_x2 = min(CANON_W - 2, x_end + 126)
    pu_y1 = y_top - 22
    pu_y2 = y_bot + 22
    if pu_x2 > pu_x1 + 20:
        cv2.rectangle(canvas, (pu_x1, pu_y1), (pu_x2, pu_y2), appearance.pickup_ring_bgr, -1)
        cv2.rectangle(canvas, (pu_x1, pu_y1), (pu_x2, pu_y2), (95, 110, 118), 2, cv2.LINE_AA)
        bob_x1, bob_x2 = pu_x1 + 14, pu_x2 - 14
        bob_y1, bob_y2 = pu_y1 + 12, pu_y2 - 12
        cv2.rectangle(canvas, (bob_x1, bob_y1), (bob_x2, bob_y2), (22, 22, 26), -1)
        pole_x = (bob_x1 + bob_x2) // 2
        for s in range(6):
            py = v_to_y(string_v(s, profile.string_margin_ratio))
            cv2.circle(canvas, (pole_x, py), 5, (195, 202, 210), -1, cv2.LINE_AA)
            cv2.circle(canvas, (pole_x - 1, py - 1), 2, (240, 244, 248), -1, cv2.LINE_AA)
        for sx in (pu_x1 + 6, pu_x2 - 6):
            for sy in (pu_y1 + 6, pu_y2 - 6):
                cv2.circle(canvas, (sx, sy), 3, (175, 180, 185), -1, cv2.LINE_AA)

    # Chrome wraparound bridge bar at the scale bridge position (~x_nut + u_inf * span).
    br_x = min(CANON_W - 50, u_to_x(1.0 / (1.0 - 2.0 ** (-profile.ref_fret / 12.0))))
    cv2.rectangle(canvas, (br_x - 14, y_top - 12), (br_x + 14, y_bot + 12), (182, 188, 195), -1)
    cv2.rectangle(canvas, (br_x - 14, y_top - 12), (br_x + 14, y_bot + 12), (110, 116, 122), 2)
    cv2.circle(canvas, (br_x, y_top - 6), 8, (220, 226, 232), -1, cv2.LINE_AA)
    cv2.circle(canvas, (br_x, y_bot + 6), 8, (220, 226, 232), -1, cv2.LINE_AA)
    # Two black top-hat volume/tone knobs on lower bout.
    for kx, ky in [(br_x - 32, y_bot + 128), (br_x + 48, y_bot + 150)]:
        if 0 <= kx < CANON_W and 0 <= ky < CANON_H:
            cv2.circle(canvas, (kx, ky), 20, (32, 34, 38), -1, cv2.LINE_AA)
            cv2.circle(canvas, (kx, ky), 20, (92, 96, 102), 2, cv2.LINE_AA)
            cv2.circle(canvas, (kx, ky), 11, (54, 58, 64), -1, cv2.LINE_AA)

    # 4. Headstock behind the nut (u < 0).
    hs_pts = np.array(
        [
            [x_nut + 2, y_top - 1],
            [x_nut - 35, y_top - 10],
            [x_nut - 185, y_top - 24],
            [x_nut - 195, y_bot + 24],
            [x_nut - 35, y_bot + 10],
            [x_nut + 2, y_bot + 1],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(canvas, [hs_pts], appearance.headstock_bgr)
    cv2.fillPoly(alpha, [hs_pts], 255)
    # 3+3 Gibson/Epiphone style tuning posts.
    for idx in range(3):
        tx = x_nut - 62 - idx * 46
        cv2.circle(canvas, (tx, y_top - 8), 7, (170, 174, 180), -1, cv2.LINE_AA)
        cv2.circle(canvas, (tx, y_bot + 8), 7, (170, 174, 180), -1, cv2.LINE_AA)
        cv2.circle(canvas, (tx, y_top - 8), 3, (90, 94, 98), -1, cv2.LINE_AA)
        cv2.circle(canvas, (tx, y_bot + 8), 3, (90, 94, 98), -1, cv2.LINE_AA)

    # 5. Fretboard wood texture covering [x_nut, x_end] x [y_top, y_bot].
    fb_w = x_end - x_nut
    fb_h = y_bot - y_top
    wood_tex = _generate_wood_grain(
        rng, fb_w, fb_h, appearance.wood_bgr_dark, appearance.wood_bgr_light
    )
    # Subtle fretboard radius cylindrical shading (slightly brighter along centerline v=0.5).
    v_prof = np.linspace(-1.0, 1.0, fb_h, dtype=np.float32)[:, None, None]
    radius_shade = 0.88 + 0.16 * (1.0 - v_prof * v_prof)
    wood_tex = np.clip(wood_tex.astype(np.float32) * radius_shade, 0, 255).astype(np.uint8)

    canvas[y_top:y_bot, x_nut:x_end] = wood_tex
    alpha[y_top:y_bot, x_nut:x_end] = 255

    # Neck edge binding (rosewood bound) or subtle dark unbound edge bevel (Epiphone LP Jr).
    if appearance.has_binding:
        bind_px = 4
        canvas[y_top : y_top + bind_px, x_nut:x_end] = appearance.binding_bgr
        canvas[y_bot - bind_px : y_bot, x_nut:x_end] = appearance.binding_bgr
    else:
        # Subtle dark bevel along unbound dark wood edges.
        canvas[y_top : y_top + 2, x_nut:x_end] = (
            canvas[y_top : y_top + 2, x_nut:x_end].astype(np.float32) * 0.72
        ).astype(np.uint8)
        canvas[y_bot - 2 : y_bot, x_nut:x_end] = (
            canvas[y_bot - 2 : y_bot, x_nut:x_end].astype(np.float32) * 0.72
        ).astype(np.uint8)

    # 6. Fret inlays (white pearloid dots at [3, 5, 7, 9, double-12, 15, 17, 19, 21]).
    double_set = set(profile.double_inlay_frets)
    for fret in profile.inlay_frets:
        if fret < 1 or fret > profile.num_frets:
            continue
        u_prev = float(fret_u(fret - 1, profile.ref_fret))
        u_curr = float(fret_u(fret, profile.ref_fret))
        cx = u_to_x(0.5 * (u_prev + u_curr))
        cell_px = max(6, u_to_x(u_curr) - u_to_x(u_prev))

        if appearance.inlay_shape == "trapezoid" and fret <= 19:
            half_w = max(4, int(cell_px * 0.28))
            half_h = int(fb_h * 0.30)
            cy = (y_top + y_bot) // 2
            trap = np.array(
                [
                    [cx - half_w, cy - half_h + 4],
                    [cx + half_w, cy - half_h],
                    [cx + half_w, cy + half_h],
                    [cx - half_w, cy + half_h - 4],
                ],
                dtype=np.int32,
            )
            cv2.fillPoly(canvas, [trap], appearance.inlay_bgr, cv2.LINE_AA)
        else:
            dot_r = max(4, min(9, int(round(fb_h * 0.082))))
            v_positions = [0.27, 0.73] if fret in double_set else [0.50]
            for vp in v_positions:
                cy = v_to_y(vp)
                # Subtle pearloid ring + slight shimmer highlight.
                cv2.circle(canvas, (cx, cy), dot_r, appearance.inlay_bgr, -1, cv2.LINE_AA)
                hi = tuple(min(255, int(c * 1.07)) for c in appearance.inlay_bgr)
                cv2.circle(
                    canvas,
                    (cx - max(1, dot_r // 3), cy - max(1, dot_r // 3)),
                    max(2, dot_r // 2),
                    hi,
                    -1,
                    cv2.LINE_AA,
                )

    # 7. Metallic fret wires at exact u(1)..u(num_frets) + nut bar at u(0).
    # Nut bar (slightly wider, sits just left of u=0 so the leading edge aligns with u=0).
    nut_w = 7
    cv2.rectangle(canvas, (x_nut - nut_w, y_top), (x_nut + 1, y_bot), appearance.nut_bgr, -1)
    cv2.line(canvas, (x_nut + 1, y_top), (x_nut + 1, y_bot), (140, 144, 148), 1, cv2.LINE_AA)

    spec_v = rng.uniform(0.20, 0.80)
    spec_y = v_to_y(spec_v)
    for fret in range(1, profile.num_frets + 1):
        fx = u_to_x(fret_u(fret, profile.ref_fret))
        # Thin drop shadow on right side of fret wire.
        cv2.line(canvas, (fx + 2, y_top), (fx + 2, y_bot), (12, 13, 15), 1, cv2.LINE_AA)
        # Base nickel-silver metallic wire.
        cv2.line(canvas, (fx, y_top), (fx, y_bot), (178, 184, 190), 2, cv2.LINE_AA)
        # Bright directional specular highlight segment on each fret wire.
        hi_y1 = max(y_top, spec_y - 24)
        hi_y2 = min(y_bot, spec_y + 24)
        cv2.line(canvas, (fx, hi_y1), (fx, hi_y2), (242, 246, 250), 2, cv2.LINE_AA)

    # 8. Six tapered metallic strings with subtle offset shadows.
    shadow_dy = int(rng.choice([-3, -2, 2, 3]))
    string_widths = [3, 3, 2, 2, 1, 1]
    string_colors = [
        (170, 178, 188),  # Low E (wound nickel)
        (178, 186, 196),  # A
        (186, 194, 202),  # D
        (206, 212, 218),  # G (plain steel)
        (216, 222, 228),  # B
        (224, 230, 236),  # High E
    ]
    x_str_start = max(0, x_nut - 165)
    x_str_end = br_x
    for s in range(6):
        sy = v_to_y(string_v(s, profile.string_margin_ratio))
        # String shadow on fretboard.
        cv2.line(
            canvas,
            (x_nut, sy + shadow_dy),
            (x_end, sy + shadow_dy),
            (10, 11, 13),
            max(1, string_widths[s] - 1),
            cv2.LINE_AA,
        )
        # Metallic string body.
        cv2.line(
            canvas,
            (x_str_start, sy),
            (x_str_end, sy),
            string_colors[s],
            string_widths[s],
            cv2.LINE_AA,
        )

    # 9. Black Ernie Ball-style Nut Fretwrap (~50% of images).
    if has_fretwrap:
        if fretwrap_occludes_nut:
            # Slid onto nut / fret 0-1 (physically occludes KP0 and KP1).
            fw_x1 = u_to_x(rng.uniform(-0.055, -0.025))
            fw_x2 = u_to_x(rng.uniform(0.032, 0.068))
        else:
            # Parked just behind the nut on headstock side (KP0/KP1 remain visible).
            fw_x1 = u_to_x(rng.uniform(-0.105, -0.075))
            fw_x2 = u_to_x(rng.uniform(-0.018, -0.004))
        fw_y1 = y_top - 9
        fw_y2 = y_bot + 9

        # Soft shadow beside fretwrap.
        cv2.rectangle(canvas, (fw_x2, y_top), (fw_x2 + 6, y_bot), (10, 10, 12), -1)

        # Fabric weave texture for the black dampener strap.
        fw_h = fw_y2 - fw_y1
        fw_w = max(8, fw_x2 - fw_x1)
        weave = rng.integers(14, 34, size=(fw_h, fw_w, 1), dtype=np.uint8)
        strap = np.repeat(weave, 3, axis=2)
        # Slight cylindrical shading across strap width.
        grad_x = np.sin(np.linspace(0.25, math.pi - 0.25, fw_w, dtype=np.float32))[None, :, None]
        strap = np.clip(strap.astype(np.float32) * (0.7 + 0.5 * grad_x), 8, 52).astype(np.uint8)

        # Stitch lines along top & bottom edges of the strap.
        strap[3:5, ::4] = (58, 60, 64)
        strap[-5:-3, ::4] = (58, 60, 64)

        canvas[fw_y1:fw_y2, fw_x1 : fw_x1 + fw_w] = strap
        alpha[fw_y1:fw_y2, fw_x1 : fw_x1 + fw_w] = 255
        if fretwrap_occludes_nut:
            fretwrap_occ[fw_y1:fw_y2, fw_x1 : fw_x1 + fw_w] = 255

        # Subtle muted white/gray Ernie Ball-style logo patch on the strap.
        patch_x1 = fw_x1 + max(4, fw_w // 5)
        patch_x2 = fw_x1 + fw_w - max(4, fw_w // 5)
        patch_y1 = y_top + int(fb_h * 0.28)
        patch_y2 = y_top + int(fb_h * 0.62)
        if patch_x2 > patch_x1 + 6:
            cv2.rectangle(canvas, (patch_x1, patch_y1), (patch_x2, patch_y2), (38, 40, 44), -1)
            cv2.rectangle(canvas, (patch_x1, patch_y1), (patch_x2, patch_y2), (165, 168, 174), 1)
            mid_y = (patch_y1 + patch_y2) // 2
            cv2.line(
                canvas,
                (patch_x1 + 4, mid_y),
                (patch_x2 - 4, mid_y),
                (190, 194, 200),
                2,
                cv2.LINE_AA,
            )

    return canvas, alpha, fretwrap_occ


def _render_indoor_background(rng: np.random.Generator, width: int = IMG_W, height: int = IMG_H) -> np.ndarray:
    """Synthesize diverse procedural indoor room backgrounds (walls, curtains, wood, furniture, bokeh)."""
    # Base room wall gradient (warm beige, cool gray, off-white, dim bedroom, dark studio).
    palettes = [
        ((165, 175, 185), (120, 130, 142)),  # Neutral drywall
        ((140, 162, 186), (92, 114, 138)),   # Warm tungsten room
        ((118, 110, 100), (62, 58, 54)),     # Dim studio wall
        ((192, 196, 198), (145, 152, 158)),  # Bright daylight office
        ((72, 92, 118), (44, 58, 78)),       # Warm wood-paneled room
        ((96, 86, 82), (48, 44, 42)),        # Dark moody bedroom
    ]
    c0, c1 = palettes[int(rng.integers(0, len(palettes)))]
    c0 = np.clip(np.array(c0, dtype=np.float32) + rng.uniform(-18, 18, size=3), 15, 240)
    c1 = np.clip(np.array(c1, dtype=np.float32) + rng.uniform(-18, 18, size=3), 10, 230)

    yy = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None, None]
    xx = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :, None]
    mix = np.clip(0.65 * yy + 0.35 * (xx if rng.random() < 0.5 else 1.0 - xx), 0.0, 1.0)
    bg = (c0[None, None, :] * (1.0 - mix) + c1[None, None, :] * mix).astype(np.uint8)

    # 1. Optional vertical pleated curtains on left or right side.
    if rng.random() < 0.55:
        curt_w = int(rng.uniform(0.18, 0.45) * width)
        on_left = rng.random() < 0.5
        x0 = 0 if on_left else width - curt_w
        x1 = curt_w if on_left else width
        freq = rng.uniform(5.0, 12.0)
        folds = 0.78 + 0.22 * np.sin(np.linspace(0, freq * math.pi, x1 - x0, dtype=np.float32))
        curt_col = np.array(
            [rng.uniform(45, 165), rng.uniform(45, 165), rng.uniform(50, 175)], dtype=np.float32
        )
        curt_patch = np.clip(curt_col[None, None, :] * folds[None, :, None], 0, 255).astype(np.uint8)
        bg[:, x0:x1] = curt_patch

    # 2. Optional whiteboard / framed poster / monitor on wall.
    if rng.random() < 0.65:
        n_rects = int(rng.integers(1, 4))
        for _ in range(n_rects):
            rx = int(rng.uniform(0.05, 0.72) * width)
            ry = int(rng.uniform(0.03, 0.42) * height)
            rw = int(rng.uniform(0.12, 0.34) * width)
            rh = int(rng.uniform(0.14, 0.38) * height)
            rx2, ry2 = min(width - 1, rx + rw), min(height - 1, ry + rh)
            is_whiteboard = rng.random() < 0.45
            fill = (
                tuple(int(x) for x in rng.integers(195, 232, size=3))
                if is_whiteboard
                else tuple(int(x) for x in rng.integers(32, 130, size=3))
            )
            frame = tuple(int(x) for x in rng.integers(25, 75, size=3))
            cv2.rectangle(bg, (rx, ry), (rx2, ry2), fill, -1)
            cv2.rectangle(bg, (rx, ry), (rx2, ry2), frame, int(rng.integers(3, 8)))

    # 3. Optional wooden furniture / desk / shelf planks or chair silhouette.
    if rng.random() < 0.65:
        desk_y = int(rng.uniform(0.68, 0.88) * height)
        wood_c = tuple(int(x) for x in (rng.integers(35, 85), rng.integers(55, 110), rng.integers(80, 145)))
        cv2.rectangle(bg, (0, desk_y), (width, height), wood_c, -1)
        cv2.line(bg, (0, desk_y), (width, desk_y), (25, 30, 38), 3)

    if rng.random() < 0.55:
        # Chair backrest or guitar amp / torso silhouette behind neck.
        cx = int(rng.uniform(0.15, 0.85) * width)
        cy = int(rng.uniform(0.45, 0.92) * height)
        ax = int(rng.uniform(70, 210))
        ay = int(rng.uniform(90, 240))
        col = tuple(int(x) for x in rng.integers(24, 90, size=3))
        cv2.ellipse(bg, (cx, cy), (ax, ay), rng.uniform(-15, 15), 0, 360, col, -1)

    # 4. Soft ambient light / bokeh circles + realistic webcam background defocus blur.
    for _ in range(int(rng.integers(2, 7))):
        bx = int(rng.uniform(0, width))
        by = int(rng.uniform(0, height))
        br = int(rng.uniform(18, 85))
        overlay = bg.copy()
        bcol = tuple(int(x) for x in rng.integers(140, 245, size=3))
        cv2.circle(overlay, (bx, by), br, bcol, -1)
        bg = cv2.addWeighted(bg, 0.88, overlay, 0.12, 0)

    k = int(rng.choice([7, 11, 15, 21]))
    bg = cv2.GaussianBlur(bg, (k, k), 0)
    return bg


def _draw_capsule(
    img: np.ndarray,
    mask: np.ndarray,
    p0: np.ndarray,
    p1: np.ndarray,
    radius: float,
    color_bgr: tuple[int, int, int],
    outline_bgr: tuple[int, int, int],
) -> None:
    """Draw a rounded finger segment capsule onto both image and binary occlusion mask."""
    pt0 = (int(round(p0[0])), int(round(p0[1])))
    pt1 = (int(round(p1[0])), int(round(p1[1])))
    r = max(2, int(round(radius)))
    cv2.line(img, pt0, pt1, outline_bgr, 2 * r + 2, cv2.LINE_AA)
    cv2.line(img, pt0, pt1, color_bgr, 2 * r, cv2.LINE_AA)
    cv2.line(mask, pt0, pt1, 255, 2 * r, cv2.LINE_AA)


def _render_hand_occluder(
    rng: np.random.Generator,
    image_bgr: np.ndarray,
    H: np.ndarray,
    profile: GuitarProfileConfig,
    hand_fret: float,
) -> np.ndarray:
    """Draw a realistic articulated skin-toned fretting hand over `hand_fret` and return its binary mask."""
    h_img, w_img = image_bgr.shape[:2]
    hand_mask = np.zeros((h_img, w_img), dtype=np.uint8)
    hand_layer = image_bgr.copy()

    u_c = float(fret_u(hand_fret, profile.ref_fret))
    u_ahead = float(fret_u(min(profile.num_frets, hand_fret + 1.5), profile.ref_fret))

    pts_uv = np.array(
        [[u_c, 0.0], [u_c, 0.5], [u_c, 1.0], [u_ahead, 0.5]],
        dtype=np.float64,
    )
    pts_px = project_points(H, pts_uv)
    p_top, p_mid, p_bot, p_ahead = pts_px[0], pts_px[1], pts_px[2], pts_px[3]

    # Local orthonormal-ish basis on the warped neck:
    # `n_vec` points from Low-E edge (v=0) to High-E edge (v=1); `t_vec` points along neck toward body.
    n_vec = p_bot - p_top
    neck_w = float(np.linalg.norm(n_vec))
    if neck_w < 12.0 or neck_w > 350.0:
        return hand_mask
    n_hat = n_vec / neck_w

    t_vec = p_ahead - p_mid
    t_len = float(np.linalg.norm(t_vec))
    if t_len < 4.0:
        return hand_mask
    t_hat = t_vec / t_len

    # Diverse realistic skin tone palette (Fitzpatrick I-VI, in BGR).
    skin_tones = [
        (166, 192, 224),  # Fair warm
        (134, 168, 208),  # Light-medium
        (106, 144, 188),  # Medium olive
        (82, 118, 162),   # Tan / golden brown
        (56, 86, 126),    # Deep brown
        (40, 60, 94),     # Rich dark brown
    ]
    base_skin = np.array(skin_tones[int(rng.integers(0, len(skin_tones)))], dtype=np.float32)
    base_skin = np.clip(base_skin + rng.uniform(-12, 12, size=3), 24, 240)
    skin_bgr = tuple(int(c) for c in base_skin)
    skin_dark = tuple(int(c) for c in np.clip(base_skin * 0.72, 12, 220))
    skin_hi = tuple(int(c) for c in np.clip(base_skin * 1.12, 20, 250))

    # 1. Soft drop shadow under the hand onto the fretboard.
    shadow_layer = image_bgr.copy()
    shadow_center = p_mid + n_hat * (0.25 * neck_w) + t_hat * (0.15 * neck_w)
    cv2.ellipse(
        shadow_layer,
        (int(shadow_center[0]), int(shadow_center[1])),
        (int(neck_w * 1.25), int(neck_w * 0.72)),
        math.degrees(math.atan2(t_hat[1], t_hat[0])),
        0,
        360,
        (12, 12, 14),
        -1,
    )
    shadow_layer = cv2.GaussianBlur(shadow_layer, (21, 21), 0)
    hand_layer = cv2.addWeighted(hand_layer, 0.72, shadow_layer, 0.28, 0)

    # 2. Optional thumb peeking over the Low-E edge (`-n_hat` side).
    if rng.random() < 0.72:
        thumb_base = p_top - n_hat * (0.28 * neck_w) - t_hat * (0.25 * neck_w)
        thumb_tip = p_top + n_hat * (0.18 * neck_w) - t_hat * (0.05 * neck_w)
        _draw_capsule(hand_layer, hand_mask, thumb_base, thumb_tip, neck_w * 0.20, skin_dark, skin_dark)
        _draw_capsule(
            hand_layer,
            hand_mask,
            thumb_base + n_hat * 2,
            thumb_tip,
            neck_w * 0.16,
            skin_bgr,
            skin_dark,
        )

    # 3. Palm & forearm entering naturally from off-frame on the High-E (`+n_hat`) side.
    palm_center = p_bot + n_hat * (0.78 * neck_w) + t_hat * rng.uniform(-0.2, 0.2) * neck_w
    arm_dir = n_hat * 1.0 + t_hat * rng.uniform(-0.45, 0.35)
    arm_dir /= max(1e-6, float(np.linalg.norm(arm_dir)))
    wrist_mid = palm_center + arm_dir * (1.8 * neck_w)
    forearm_end = palm_center + arm_dir * max(6.0 * neck_w, 550.0)
    _draw_capsule(hand_layer, hand_mask, palm_center, forearm_end, neck_w * 0.58, skin_bgr, skin_dark)
    if rng.random() < 0.55:
        # Optional long-sleeve shirt/hoodie cuff on the lower forearm.
        sleeve_col = tuple(int(c) for c in rng.integers(24, 115, size=3))
        sleeve_dark = tuple(max(8, c - 18) for c in sleeve_col)
        _draw_capsule(hand_layer, hand_mask, wrist_mid, forearm_end, neck_w * 0.72, sleeve_col, sleeve_dark)
    cv2.ellipse(
        hand_layer,
        (int(palm_center[0]), int(palm_center[1])),
        (int(neck_w * 0.98), int(neck_w * 0.65)),
        math.degrees(math.atan2(t_hat[1], t_hat[0])),
        0,
        360,
        skin_bgr,
        -1,
        cv2.LINE_AA,
    )
    cv2.ellipse(
        hand_mask,
        (int(palm_center[0]), int(palm_center[1])),
        (int(neck_w * 0.98), int(neck_w * 0.65)),
        math.degrees(math.atan2(t_hat[1], t_hat[0])),
        0,
        360,
        255,
        -1,
        cv2.LINE_AA,
    )

    # 4. Four articulated fingers curling from palm across the strings.
    finger_offsets_t = [-0.72, -0.24, 0.24, 0.68]
    finger_radii = [0.165, 0.17, 0.16, 0.135]
    for f_idx, (dt_f, r_ratio) in enumerate(zip(finger_offsets_t, finger_radii)):
        # Each finger reaches onto a different string v_target in [0.10, 0.85].
        v_target = float(rng.uniform(0.08, 0.82))
        f_fret = float(np.clip(hand_fret + (f_idx - 1.5) * rng.uniform(0.75, 1.15), 0.5, profile.num_frets))
        u_f = float(fret_u(f_fret, profile.ref_fret))
        tip = project_points(H, np.array([[u_f, v_target]], dtype=np.float64))[0]

        knuckle = palm_center + t_hat * (dt_f * neck_w) - n_hat * (0.28 * neck_w)
        mid_joint = 0.48 * knuckle + 0.52 * tip + n_hat * (0.14 * neck_w)

        rad = neck_w * r_ratio
        _draw_capsule(hand_layer, hand_mask, knuckle, mid_joint, rad * 1.05, skin_bgr, skin_dark)
        _draw_capsule(hand_layer, hand_mask, mid_joint, tip, rad * 0.92, skin_bgr, skin_dark)

        # Subtle highlight along dorsal finger ridge & fingertip.
        cv2.circle(
            hand_layer,
            (int(round(mid_joint[0])), int(round(mid_joint[1]))),
            max(2, int(round(rad * 0.45))),
            skin_hi,
            -1,
            cv2.LINE_AA,
        )

    # Slight skin smoothing & composite cleanly using feathered hand_mask.
    feather = cv2.GaussianBlur(hand_mask, (5, 5), 0).astype(np.float32) / 255.0
    comp = (
        hand_layer.astype(np.float32) * feather[:, :, None]
        + image_bgr.astype(np.float32) * (1.0 - feather[:, :, None])
    )
    image_bgr[:] = np.clip(comp, 0, 255).astype(np.uint8)
    return hand_mask


def _apply_photometric_augmentations(
    rng: np.random.Generator, img_bgr: np.ndarray
) -> tuple[np.ndarray, bool]:
    """Apply lighting gradients, vignetting, color temp jitter, directional motion blur, and sensor noise."""
    out = img_bgr.astype(np.float32)
    h, w = out.shape[:2]

    # 1. Directional lighting gradient + subtle lens vignetting.
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xn = (xx / w) - 0.5
    yn = (yy / h) - 0.5
    lx = rng.uniform(-0.35, 0.35)
    ly = rng.uniform(-0.35, 0.35)
    grad = 1.0 + lx * xn + ly * yn
    vig_strength = rng.uniform(0.08, 0.32)
    vignette = 1.0 - vig_strength * (xn * xn + yn * yn) * 2.2
    out *= (grad * vignette)[:, :, None]

    # 2. Color temperature / white balance & exposure / contrast jitter.
    gain_b = rng.uniform(0.90, 1.12)
    gain_g = rng.uniform(0.94, 1.06)
    gain_r = rng.uniform(0.90, 1.12)
    exposure = rng.uniform(0.78, 1.22)
    out[:, :, 0] *= gain_b * exposure
    out[:, :, 1] *= gain_g * exposure
    out[:, :, 2] *= gain_r * exposure

    # Mild gamma curve.
    out = np.clip(out / 255.0, 0.0, 1.0)
    gamma = rng.uniform(0.86, 1.16)
    out = np.power(out, gamma) * 255.0
    out_u8 = np.clip(out, 0, 255).astype(np.uint8)

    # 3. Directional motion blur (~30% of renders).
    has_blur = bool(rng.random() < 0.30)
    if has_blur:
        ksize = int(rng.choice([5, 7, 9, 11]))
        angle_deg = rng.uniform(0.0, 180.0)
        kernel = np.zeros((ksize, ksize), dtype=np.float32)
        kernel[ksize // 2, :] = 1.0
        rot = cv2.getRotationMatrix2D((ksize / 2.0 - 0.5, ksize / 2.0 - 0.5), angle_deg, 1.0)
        kernel = cv2.warpAffine(kernel, rot, (ksize, ksize))
        ksum = float(kernel.sum())
        if ksum > 1e-6:
            kernel /= ksum
            out_u8 = cv2.filter2D(out_u8, -1, kernel)

    # 4. Sensor noise (Gaussian).
    noise_sigma = rng.uniform(1.5, 6.5)
    noise = rng.normal(0.0, noise_sigma, size=out_u8.shape).astype(np.float32)
    out_u8 = np.clip(out_u8.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    # 5. JPEG compression artifacts (~55% of renders).
    if rng.random() < 0.55:
        quality = int(rng.integers(58, 92))
        ok, buf = cv2.imencode(".jpg", out_u8, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if ok:
            decoded = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if decoded is not None:
                out_u8 = decoded

    return out_u8, has_blur


def format_yolo_pose_label(
    bbox_norm: tuple[float, float, float, float],
    keypoints_px: np.ndarray,
    visibility: np.ndarray,
    img_w: int = IMG_W,
    img_h: int = IMG_H,
    class_id: int = 0,
) -> str:
    """Format exact Ultralytics YOLO-pose label line:
    `class cx cy w h x0 y0 v0 ... x7 y7 v7` (with `0.0 0.0 0` for out-of-frame keypoints).
    """
    cx, cy, bw, bh = bbox_norm
    parts = [f"{class_id}", f"{cx:.6f}", f"{cy:.6f}", f"{bw:.6f}", f"{bh:.6f}"]
    for i in range(keypoints_px.shape[0]):
        v = int(visibility[i])
        if v == 0:
            parts.extend(["0.000000", "0.000000", "0"])
        else:
            xn = float(np.clip(keypoints_px[i, 0] / img_w, 0.0, 1.0))
            yn = float(np.clip(keypoints_px[i, 1] / img_h, 0.0, 1.0))
            parts.extend([f"{xn:.6f}", f"{yn:.6f}", f"{v}"])
    return " ".join(parts)


class FretboardSynthGenerator:
    """Procedural synthetic 720p fretboard image + YOLO-pose 8-keypoint label generator."""

    def __init__(
        self,
        profile: GuitarProfileConfig | None = None,
        img_w: int = IMG_W,
        img_h: int = IMG_H,
        fretwrap_prob: float = 0.50,
        hand_prob: float = 0.80,
    ) -> None:
        self.profile = profile or load_guitar_profile()
        self.img_w = img_w
        self.img_h = img_h
        self.fretwrap_prob = fretwrap_prob
        self.hand_prob = hand_prob
        self.canon_kps = canonical_keypoints(self.profile.ref_fret)

    def generate_sample(
        self,
        seed: int,
        force_epiphone: bool | None = None,
        force_fretwrap: bool | None = None,
        force_hand: bool | None = None,
    ) -> SynthSample:
        """Render a single deterministic 720p sample for `seed`."""
        rng = np.random.default_rng(seed)

        appearance = _sample_appearance(rng)
        if force_epiphone is True and not appearance.is_epiphone_lp_jr:
            while not appearance.is_epiphone_lp_jr:
                appearance = _sample_appearance(rng)
        elif force_epiphone is False and appearance.is_epiphone_lp_jr:
            while appearance.is_epiphone_lp_jr:
                appearance = _sample_appearance(rng)

        has_fretwrap = (
            force_fretwrap if force_fretwrap is not None else bool(rng.random() < self.fretwrap_prob)
        )
        # When fretwrap is present, ~50% parked behind nut (v=2) and ~50% slid onto nut (v=1).
        fretwrap_occludes_nut = bool(has_fretwrap and rng.random() < 0.50)

        # Sample valid 3D camera homography ensuring at least 4 keypoints land inside the frame.
        H = None
        kps_px = None
        for _ in range(30):
            flip_h = bool(rng.random() < 0.5)
            neck_aspect = float(rng.uniform(0.118, 0.142))
            cand_H = sample_camera_homography(
                rng,
                img_w=self.img_w,
                img_h=self.img_h,
                neck_aspect=neck_aspect,
                flip_horizontal=flip_h,
                allow_edge_crop=True,
            )
            cand_kps = project_points(cand_H, self.canon_kps)
            in_bounds = (
                (cand_kps[:, 0] >= 0.0)
                & (cand_kps[:, 0] < self.img_w)
                & (cand_kps[:, 1] >= 0.0)
                & (cand_kps[:, 1] < self.img_h)
            )
            # Ensure reasonable apparent neck length (>= 240 px) and at least 5 keypoints in frame.
            neck_len_px = float(np.linalg.norm(cand_kps[6] - cand_kps[0]))
            neck_w_px = float(np.linalg.norm(cand_kps[1] - cand_kps[0]))
            if int(in_bounds.sum()) >= 5 and neck_len_px >= 240.0 and neck_w_px >= 24.0:
                H = cand_H
                kps_px = cand_kps
                break

        if H is None or kps_px is None:
            # Safe fallback centered pose.
            H = sample_camera_homography(
                rng,
                img_w=self.img_w,
                img_h=self.img_h,
                neck_aspect=0.130,
                flip_horizontal=False,
                allow_edge_crop=False,
            )
            kps_px = project_points(H, self.canon_kps)

        # Render canonical guitar texture + masks.
        canon_bgr, canon_alpha, canon_fw_occ = _render_canonical_guitar(
            rng, self.profile, appearance, has_fretwrap, fretwrap_occludes_nut
        )

        # Perspective warp canonical guitar onto procedural indoor background.
        H_canvas = H @ M_CANVAS_TO_UV
        warped_bgr = cv2.warpPerspective(
            canon_bgr,
            H_canvas,
            (self.img_w, self.img_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )
        warped_alpha = cv2.warpPerspective(
            canon_alpha,
            H_canvas,
            (self.img_w, self.img_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        occ_mask = cv2.warpPerspective(
            canon_fw_occ,
            H_canvas,
            (self.img_w, self.img_h),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )

        bg = _render_indoor_background(rng, self.img_w, self.img_h)
        alpha_f = (warped_alpha.astype(np.float32) / 255.0)[:, :, None]
        comp = warped_bgr.astype(np.float32) * alpha_f + bg.astype(np.float32) * (1.0 - alpha_f)
        img_bgr = np.clip(comp, 0, 255).astype(np.uint8)

        # Articulated hand/finger occluder (~80% of images).
        has_hand = force_hand if force_hand is not None else bool(rng.random() < self.hand_prob)
        hand_fret: float | None = None
        if has_hand:
            hand_fret = float(rng.uniform(1.2, 16.5))
            hand_mask = _render_hand_occluder(rng, img_bgr, H, self.profile, hand_fret)
            occ_mask = np.maximum(occ_mask, hand_mask)

        # Photometric & sensor augmentations.
        img_bgr, has_blur = _apply_photometric_augmentations(rng, img_bgr)

        # Compute exact visibility flags: 0 = out-of-frame, 1 = occluded, 2 = visible.
        visibility = np.zeros(8, dtype=np.int32)
        for i in range(8):
            kx, ky = float(kps_px[i, 0]), float(kps_px[i, 1])
            if 0.0 <= kx < self.img_w and 0.0 <= ky < self.img_h:
                ix, iy = int(round(kx)), int(round(ky))
                y0, y1 = max(0, iy - 3), min(self.img_h, iy + 4)
                x0, x1 = max(0, ix - 3), min(self.img_w, ix + 4)
                patch = occ_mask[y0:y1, x0:x1]
                is_occluded = bool(patch.size > 0 and float(patch.mean()) >= 96.0)
                visibility[i] = 1 if is_occluded else 2
            else:
                visibility[i] = 0

        # Compute tight normalized bounding box enclosing the visible fretboard [0, u(num_frets)] x [0, 1].
        u_max = float(fret_u(self.profile.num_frets, self.profile.ref_fret))
        fb_corners_uv = np.array(
            [[0.0, 0.0], [0.0, 1.0], [u_max, 1.0], [u_max, 0.0]], dtype=np.float64
        )
        fb_corners_px = project_points(H, fb_corners_uv)
        # Include all in-frame keypoints and fretboard corners, clipped to frame bounds.
        xs = np.clip(fb_corners_px[:, 0], 0.0, float(self.img_w - 1))
        ys = np.clip(fb_corners_px[:, 1], 0.0, float(self.img_h - 1))
        x_min, x_max = float(xs.min()), float(xs.max())
        y_min, y_max = float(ys.min()), float(ys.max())
        pad_x = 0.01 * self.img_w
        pad_y = 0.015 * self.img_h
        x_min = max(0.0, x_min - pad_x)
        x_max = min(float(self.img_w), x_max + pad_x)
        y_min = max(0.0, y_min - pad_y)
        y_max = min(float(self.img_h), y_max + pad_y)

        bw = max(1e-4, (x_max - x_min) / self.img_w)
        bh = max(1e-4, (y_max - y_min) / self.img_h)
        cx = float(np.clip(((x_min + x_max) * 0.5) / self.img_w, 0.0, 1.0))
        cy = float(np.clip(((y_min + y_max) * 0.5) / self.img_h, 0.0, 1.0))
        bbox_norm = (cx, cy, min(1.0, bw), min(1.0, bh))

        yolo_label = format_yolo_pose_label(
            bbox_norm, kps_px, visibility, self.img_w, self.img_h, class_id=0
        )

        return SynthSample(
            image_bgr=img_bgr,
            homography=H,
            keypoints_px=kps_px,
            visibility=visibility,
            bbox_norm=bbox_norm,
            yolo_label=yolo_label,
            style_name=appearance.preset_name,
            has_fretwrap=has_fretwrap,
            fretwrap_occludes_nut=fretwrap_occludes_nut,
            has_hand=has_hand,
            hand_fret=hand_fret,
            has_motion_blur=has_blur,
        )


def annotate_sample_preview(sample: SynthSample, profile: GuitarProfileConfig) -> np.ndarray:
    """Overlay projected fret lines, bbox, and color-coded visible/occluded keypoints onto a sample."""
    vis = sample.image_bgr.copy()
    h, w = vis.shape[:2]

    # 1. Project & draw fretboard outline and all fret lines (0..22) in cyan/teal.
    u_max = float(fret_u(profile.num_frets, profile.ref_fret))
    outline_uv = np.array([[0.0, 0.0], [0.0, 1.0], [u_max, 1.0], [u_max, 0.0]], dtype=np.float64)
    outline_px = project_points(sample.homography, outline_uv).astype(np.int32)
    cv2.polylines(vis, [outline_px], True, (255, 220, 40), 2, cv2.LINE_AA)

    for fret in range(0, profile.num_frets + 1):
        u_f = float(fret_u(fret, profile.ref_fret))
        seg = project_points(sample.homography, np.array([[u_f, 0.0], [u_f, 1.0]], dtype=np.float64))
        p0 = (int(round(seg[0, 0])), int(round(seg[0, 1])))
        p1 = (int(round(seg[1, 0])), int(round(seg[1, 1])))
        is_ref = fret in (0, 5, 12, profile.ref_fret)
        col = (255, 230, 60) if is_ref else (190, 160, 40)
        thick = 2 if is_ref else 1
        cv2.line(vis, p0, p1, col, thick, cv2.LINE_AA)

    # 2. Draw YOLO bbox subtly in dashed/thin white-blue.
    cx, cy, bw, bh = sample.bbox_norm
    bx1 = int(round((cx - bw * 0.5) * w))
    by1 = int(round((cy - bh * 0.5) * h))
    bx2 = int(round((cx + bw * 0.5) * w))
    by2 = int(round((cy + bh * 0.5) * h))
    cv2.rectangle(vis, (bx1, by1), (bx2, by2), (180, 180, 255), 1, cv2.LINE_AA)

    # 3. Color-coded keypoints:
    #    v=2 (visible)  -> bright lime green circle
    #    v=1 (occluded) -> bright orange diamond/square
    for i in range(8):
        v = int(sample.visibility[i])
        if v == 0:
            continue
        px = int(round(sample.keypoints_px[i, 0]))
        py = int(round(sample.keypoints_px[i, 1]))
        if v == 2:
            cv2.circle(vis, (px, py), 9, (15, 20, 15), -1, cv2.LINE_AA)
            cv2.circle(vis, (px, py), 7, (60, 245, 90), -1, cv2.LINE_AA)
        else:
            pts = np.array(
                [[px, py - 9], [px + 9, py], [px, py + 9], [px - 9, py]], dtype=np.int32
            )
            cv2.fillPoly(vis, [pts], (20, 145, 255), cv2.LINE_AA)
            cv2.polylines(vis, [pts], True, (20, 20, 20), 2, cv2.LINE_AA)
        cv2.putText(
            vis,
            f"K{i}",
            (px + 10, py - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    # 4. Crisp HUD banner at top-left of tile.
    n_vis = int((sample.visibility == 2).sum())
    n_occ = int((sample.visibility == 1).sum())
    n_oob = int((sample.visibility == 0).sum())
    fw_tag = (
        "Wrap:NUT-OCC"
        if sample.fretwrap_occludes_nut
        else ("Wrap:BEHIND" if sample.has_fretwrap else "Wrap:OFF")
    )
    blur_tag = " | Blur" if sample.has_motion_blur else ""
    hud = f"{sample.style_name} | {fw_tag} | vis:{n_vis} occ:{n_occ} oob:{n_oob}{blur_tag}"

    overlay = vis.copy()
    cv2.rectangle(overlay, (12, 12), (min(w - 12, 18 + len(hud) * 14), 56), (14, 16, 22), -1)
    vis = cv2.addWeighted(vis, 0.35, overlay, 0.65, 0)
    cv2.putText(
        vis,
        hud,
        (22, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (240, 244, 248),
        2,
        cv2.LINE_AA,
    )
    return vis


def render_sanity_grid(
    out_path: str | Path,
    profile: GuitarProfileConfig | None = None,
    seed: int = 2026,
    cols: int = 4,
    rows: int = 3,
    tile_w: int = 640,
    tile_h: int = 360,
) -> Path:
    """Render a crisp `cols x rows` (default 4x3) annotated visual sanity-check grid PNG."""
    profile = profile or load_guitar_profile()
    gen = FretboardSynthGenerator(profile=profile)

    # Curate a balanced 12-tile showcase covering Epiphone LP Jr (w/ & w/o fretwrap, hand occlusions)
    # and domain-randomized finishes.
    tile_specs: list[tuple[bool | None, bool | None, bool | None]] = [
        (True, True, True),    # LP Jr + fretwrap + hand
        (True, False, True),   # LP Jr + no fretwrap + hand
        (True, True, False),   # LP Jr + fretwrap + clean neck
        (True, False, False),  # LP Jr + clean neck
        (True, True, True),
        (True, False, True),
        (True, True, True),
        (True, False, True),
        (True, True, True),
        (False, True, True),   # Domain-randomized + fretwrap + hand
        (False, False, True),  # Domain-randomized + hand
        (False, False, False), # Domain-randomized clean
    ]

    header_h = 54
    grid_w = cols * tile_w
    grid_h = header_h + rows * tile_h
    grid = np.full((grid_h, grid_w, 3), (18, 20, 26), dtype=np.uint8)

    # Top legend header.
    cv2.putText(
        grid,
        "FretSight Wave 1 Synthetic Dataset Sanity Grid (720p -> 4x3)  |  "
        "Green Circle: Visible KP (v=2)   Orange Diamond: Occluded KP (v=1)   Cyan: Projected Frets 0-22",
        (24, 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.78,
        (235, 240, 246),
        2,
        cv2.LINE_AA,
    )

    total = cols * rows
    for idx in range(total):
        f_epi, f_fw, f_hand = tile_specs[idx % len(tile_specs)]
        sample = gen.generate_sample(
            seed=seed + idx * 97,
            force_epiphone=f_epi,
            force_fretwrap=f_fw,
            force_hand=f_hand,
        )
        annotated = annotate_sample_preview(sample, profile)
        tile = cv2.resize(annotated, (tile_w, tile_h), interpolation=cv2.INTER_AREA)

        r = idx // cols
        c = idx % cols
        y0 = header_h + r * tile_h
        x0 = c * tile_w
        grid[y0 : y0 + tile_h, x0 : x0 + tile_w] = tile
        cv2.rectangle(grid, (x0, y0), (x0 + tile_w - 1, y0 + tile_h - 1), (42, 46, 56), 2)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Save via Pillow for crisp, compact RGB PNG compression.
    Image.fromarray(cv2.cvtColor(grid, cv2.COLOR_BGR2RGB)).save(out_path, optimize=True)
    return out_path
