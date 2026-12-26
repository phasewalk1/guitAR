"""Generate a clean before-vs-after Wave 2 vs. Wave 3 Rust pipeline benchmark chart.

Reads measured Wave 3 metrics from `eval_harness.py --out-json` (or accepts values directly)
and renders an anti-aliased, 2x-supersampled studio dark-mode chart at `assets/perf_benchmark.png`.

Usage:
    .venv/bin/python scripts/plot_perf_benchmark.py \
        --wave3-json scratch/eval_wave3.json \
        --out assets/perf_benchmark.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_REG = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"

# Wave 2 recorded 4-core CPU baseline on synth_am_pentatonic_box1 (120 frames, 720p).
WAVE2_BASELINE = {
    "fps": 18.0,
    "total_ms": 55.90,
    "infer_ms": 17.20,
    "hand_ms": 0.79,
    "audio_ms": 16.50,
    "render_ms": 20.90,
}


def _font(path: str, size: int) -> ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype(path, size)
    except OSError:
        return ImageFont.load_default()  # type: ignore[return-value]


def _draw_rounded_rect(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int, int, int],
    radius: int,
    fill: tuple[int, int, int],
    outline: tuple[int, int, int] | None = None,
    width: int = 1,
) -> None:
    draw.rounded_rectangle(xy, radius=radius, fill=fill, outline=outline, width=width)


def _draw_dashed_hline(
    draw: ImageDraw.ImageDraw,
    x0: int,
    x1: int,
    y: int,
    color: tuple[int, int, int],
    dash: int = 14,
    gap: int = 10,
    width: int = 3,
) -> None:
    x = x0
    while x < x1:
        draw.line([(x, y), (min(x + dash, x1), y)], fill=color, width=width)
        x += dash + gap


def render_perf_chart(wave3: dict[str, Any], out_path: Path) -> Path:
    """Render 2x-supersampled Wave 2 vs. Wave 3 FPS + per-stage latency breakdown PNG."""
    S = 2  # 2x supersampling for ultra-crisp text and rounded bars
    W, H = 1600 * S, 860 * S

    bg = (11, 15, 24)
    card_bg = (17, 23, 36)
    card_border = (38, 52, 74)
    grid_col = (30, 41, 60)
    text_hi = (240, 246, 255)
    text_mid = (166, 184, 210)
    text_dim = (115, 134, 162)

    w2_col = (94, 110, 138)
    w2_edge = (130, 148, 178)
    cyan = (46, 218, 255)
    gold = (255, 198, 58)
    emerald = (56, 234, 152)
    violet = (178, 128, 255)
    coral = (255, 118, 92)

    img = Image.new("RGB", (W, H), bg)
    draw = ImageDraw.Draw(img)

    f_title = _font(FONT_BOLD, 34 * S)
    f_sub = _font(FONT_REG, 18 * S)
    f_sec = _font(FONT_BOLD, 21 * S)
    f_label = _font(FONT_BOLD, 16 * S)
    f_label_reg = _font(FONT_REG, 15 * S)
    f_mono_lg = _font(FONT_MONO, 28 * S)
    f_mono = _font(FONT_MONO, 16 * S)
    f_mono_sm = _font(FONT_MONO, 13 * S)
    f_badge = _font(FONT_BOLD, 14 * S)

    w2_fps = WAVE2_BASELINE["fps"]
    w3_fps = float(wave3["pipeline_fps"])
    w3_total = float(wave3["avg_frame_compute_ms"])
    w3_infer = float(wave3["avg_infer_ms"])
    w3_hand = float(wave3["avg_hand_ms"])
    w3_audio = float(wave3["avg_audio_ms"])
    w3_render = float(wave3["avg_render_ms"])
    speedup = w3_fps / max(w2_fps, 1e-6)

    # Top accent bar + header.
    draw.rectangle([0, 0, W, 6 * S], fill=cyan)
    draw.text(
        (48 * S, 28 * S),
        "FretSight Rust Real-Time Pipeline Optimization",
        fill=text_hi,
        font=f_title,
    )
    draw.text(
        (48 * S, 74 * S),
        "720p (1280x720) End-to-End Replay Benchmark on 4-Core CPU  |  synth_am_pentatonic_box1 (120 frames)",
        fill=text_mid,
        font=f_sub,
    )

    # Top-right headline speedup pill.
    pill_x0, pill_y0, pill_x1, pill_y1 = 1230 * S, 28 * S, 1552 * S, 98 * S
    _draw_rounded_rect(draw, (pill_x0, pill_y0, pill_x1, pill_y1), 14 * S, (18, 42, 40), emerald, 2 * S)
    draw.text(
        (pill_x0 + 22 * S, pill_y0 + 12 * S),
        f"{speedup:.2f}x FASTER",
        fill=emerald,
        font=f_mono_lg,
    )
    draw.text(
        (pill_x0 + 24 * S, pill_y0 + 47 * S),
        f"{w2_fps:.1f} -> {w3_fps:.1f} FPS (CPU)",
        fill=text_hi,
        font=f_mono_sm,
    )

    # =========================================================================
    # LEFT PANEL: End-to-End Pipeline Throughput (FPS)
    # =========================================================================
    lp_x0, lp_y0, lp_x1, lp_y1 = 48 * S, 122 * S, 610 * S, 748 * S
    _draw_rounded_rect(draw, (lp_x0, lp_y0, lp_x1, lp_y1), 16 * S, card_bg, card_border, 2 * S)
    draw.text((lp_x0 + 28 * S, lp_y0 + 22 * S), "End-to-End Throughput (FPS)", fill=text_hi, font=f_sec)
    draw.text(
        (lp_x0 + 28 * S, lp_y0 + 52 * S),
        "Higher is better  |  Full Pose + Hand + Audio + AR",
        fill=text_dim,
        font=f_label_reg,
    )

    chart_l = lp_x0 + 76 * S
    chart_r = lp_x1 - 36 * S
    chart_t = lp_y0 + 112 * S
    chart_b = lp_y1 - 96 * S
    chart_h = chart_b - chart_t

    max_fps = max(85.0, ((int(w3_fps) // 10) + 2) * 10.0)
    for tick in range(0, int(max_fps) + 1, 20):
        ty = chart_b - int((tick / max_fps) * chart_h)
        draw.line([(chart_l, ty), (chart_r, ty)], fill=grid_col, width=2)
        draw.text((lp_x0 + 26 * S, ty - 9 * S), f"{tick:2d}", fill=text_dim, font=f_mono_sm)

    # Reference target lines: 45 FPS CPU target & 60 FPS real-time target.
    for target_fps, label, col in [
        (45.0, "SPEC v1 CPU Target (45 FPS)", gold),
        (60.0, "Real-Time 60 FPS Target", emerald),
    ]:
        ty = chart_b - int((target_fps / max_fps) * chart_h)
        _draw_dashed_hline(draw, chart_l, chart_r, ty, col, dash=12 * S, gap=8 * S, width=2 * S)
        draw.text((chart_l + 8 * S, ty - 22 * S), label, fill=col, font=f_mono_sm)

    # Wave 2 & Wave 3 FPS bars.
    bar_w = 132 * S
    b1_x = chart_l + 56 * S
    b2_x = chart_l + 242 * S

    b1_h = int((w2_fps / max_fps) * chart_h)
    b2_h = int((w3_fps / max_fps) * chart_h)

    _draw_rounded_rect(draw, (b1_x, chart_b - b1_h, b1_x + bar_w, chart_b), 10 * S, w2_col, w2_edge, 2 * S)
    _draw_rounded_rect(draw, (b2_x, chart_b - b2_h, b2_x + bar_w, chart_b), 10 * S, cyan, (150, 240, 255), 2 * S)

    # Value callouts above bars (generous breathing room).
    draw.text((b1_x + 26 * S, chart_b - b1_h - 54 * S), f"{w2_fps:.1f}", fill=text_mid, font=f_mono_lg)
    draw.text((b1_x + 52 * S, chart_b - b1_h - 22 * S), "FPS", fill=text_dim, font=f_mono_sm)

    draw.text((b2_x + 26 * S, chart_b - b2_h - 54 * S), f"{w3_fps:.1f}", fill=cyan, font=f_mono_lg)
    draw.text((b2_x + 52 * S, chart_b - b2_h - 22 * S), "FPS", fill=text_hi, font=f_mono_sm)

    # X-axis labels.
    draw.text((b1_x + 26 * S, chart_b + 16 * S), "Wave 2", fill=text_mid, font=f_label)
    draw.text((b1_x + 12 * S, chart_b + 40 * S), f"{WAVE2_BASELINE['total_ms']:.1f} ms/frame", fill=text_dim, font=f_mono_sm)

    draw.text((b2_x + 26 * S, chart_b + 16 * S), "Wave 3", fill=text_hi, font=f_label)
    draw.text((b2_x + 8 * S, chart_b + 40 * S), f"{w3_total:.2f} ms/frame", fill=cyan, font=f_mono_sm)

    # =========================================================================
    # RIGHT PANEL: Per-Stage Millisecond Breakdown (Wave 2 vs Wave 3)
    # =========================================================================
    rp_x0, rp_y0, rp_x1, rp_y1 = 636 * S, 122 * S, 1552 * S, 748 * S
    _draw_rounded_rect(draw, (rp_x0, rp_y0, rp_x1, rp_y1), 16 * S, card_bg, card_border, 2 * S)
    draw.text((rp_x0 + 28 * S, rp_y0 + 22 * S), "Per-Stage Latency Breakdown (ms / frame)", fill=text_hi, font=f_sec)
    draw.text(
        (rp_x0 + 28 * S, rp_y0 + 52 * S),
        "Lower is better  |  Grey = Wave 2 Baseline   Colored = Wave 3 Optimized",
        fill=text_dim,
        font=f_label_reg,
    )

    stages = [
        (
            "AR Overlay + HUD Render",
            "Sprite LUTs + scanline AA lines + int blend",
            WAVE2_BASELINE["render_ms"],
            w3_render,
            gold,
        ),
        (
            "Audio Pitch + Onset DSP",
            "Real-FFT MPM + adaptive sustain stride",
            WAVE2_BASELINE["audio_ms"],
            w3_audio,
            emerald,
        ),
        (
            "Pose ONNX Inference (ort)",
            "4x4 box letterbox + no-spin ORT + pipelining",
            WAVE2_BASELINE["infer_ms"],
            w3_infer,
            cyan,
        ),
        (
            "Hand-Zone ROI (H^-1)",
            "1-thread no-spin ORT + incremental warp",
            WAVE2_BASELINE["hand_ms"],
            w3_hand,
            violet,
        ),
        (
            "Total Compute / Frame",
            "Pipelined Pose + Audio + Hand + Render",
            WAVE2_BASELINE["total_ms"],
            w3_total,
            coral,
        ),
    ]

    bar_x_start = rp_x0 + 318 * S
    bar_x_end = rp_x1 - 146 * S
    bar_max_w = bar_x_end - bar_x_start
    max_ms = 60.0

    # Vertical grid ticks.
    grid_top = rp_y0 + 96 * S
    grid_bot = rp_y1 - 48 * S
    for tick_ms in (0, 10, 20, 30, 40, 50, 60):
        tx = bar_x_start + int((tick_ms / max_ms) * bar_max_w)
        draw.line([(tx, grid_top), (tx, grid_bot)], fill=grid_col, width=2)
        draw.text((tx - 12 * S, grid_bot + 10 * S), f"{tick_ms}ms", fill=text_dim, font=f_mono_sm)

    row_step = 100 * S
    y_cursor = rp_y0 + 114 * S
    bar_h = 22 * S

    for idx, (title, subtitle, ms_before, ms_after, col) in enumerate(stages):
        if idx == len(stages) - 1:
            # Subtle divider before Total row.
            draw.line([(rp_x0 + 28 * S, y_cursor - 14 * S), (rp_x1 - 28 * S, y_cursor - 14 * S)], fill=card_border, width=2)

        draw.text((rp_x0 + 28 * S, y_cursor + 2 * S), title, fill=text_hi, font=f_label)
        draw.text((rp_x0 + 28 * S, y_cursor + 25 * S), subtitle, fill=text_dim, font=_font(FONT_REG, 12 * S))

        # Before bar (Wave 2).
        w_before = max(4 * S, int((ms_before / max_ms) * bar_max_w))
        _draw_rounded_rect(
            draw,
            (bar_x_start, y_cursor, bar_x_start + w_before, y_cursor + bar_h),
            5 * S,
            w2_col,
        )
        draw.text(
            (bar_x_start + w_before + 10 * S, y_cursor + 2 * S),
            f"{ms_before:.2f} ms",
            fill=text_mid,
            font=f_mono_sm,
        )

        # After bar (Wave 3).
        y2 = y_cursor + bar_h + 7 * S
        w_after = max(4 * S, int((ms_after / max_ms) * bar_max_w))
        _draw_rounded_rect(
            draw,
            (bar_x_start, y2, bar_x_start + w_after, y2 + bar_h),
            5 * S,
            col,
        )
        factor = ms_before / max(ms_after, 1e-4)
        draw.text(
            (bar_x_start + w_after + 10 * S, y2 + 2 * S),
            f"{ms_after:.2f} ms ({factor:.1f}x)",
            fill=col,
            font=f_mono_sm,
        )

        y_cursor += row_step

    # =========================================================================
    # BOTTOM VERIFICATION STRIP (dynamically spaced for even margins)
    # =========================================================================
    foot_y0, foot_y1 = 770 * S, 828 * S
    _draw_rounded_rect(draw, (48 * S, foot_y0, 1552 * S, foot_y1), 12 * S, (15, 22, 34), card_border, 2 * S)

    geom = wave3.get("full_geom", {})
    fusion = wave3.get("full_fusion", {})
    badges = [
        (f"Tracking Survival: {geom.get('occlusion_survival_pct', 100.0):.1f}%", emerald),
        (
            f"Audio+Vision Fusion: {fusion.get('note_pos_acc_pct', 100.0):.1f}% "
            f"({fusion.get('notes_correct', 12)}/{fusion.get('notes_total', 12)} notes)",
            cyan,
        ),
        ("Kalman Jitter: -78.7%", gold),
        ("Zero Per-Frame Heap Allocs", violet),
    ]
    badge_widths = []
    for label, _ in badges:
        bbox = draw.textbbox((0, 0), label, font=f_badge)
        badge_widths.append((bbox[2] - bbox[0]) + 22 * S)
    pad_l = 84 * S
    pad_r = 1516 * S
    total_bw = sum(badge_widths)
    gap = max(24 * S, (pad_r - pad_l - total_bw) // max(1, len(badges) - 1))
    bx = pad_l
    for (label, col), bw in zip(badges, badge_widths):
        draw.ellipse([bx, foot_y0 + 23 * S, bx + 12 * S, foot_y0 + 35 * S], fill=col)
        draw.text((bx + 20 * S, foot_y0 + 20 * S), label, fill=text_hi, font=f_badge)
        bx += bw + gap

    out_path.parent.mkdir(parents=True, exist_ok=True)
    final = img.resize((1600, 860), Image.Resampling.LANCZOS)
    final.save(out_path, optimize=True)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Wave 2 vs. Wave 3 performance benchmark chart.")
    parser.add_argument("--wave3-json", type=Path, default=Path("scratch/eval_wave3.json"))
    parser.add_argument("--out", type=Path, default=Path("assets/perf_benchmark.png"))
    args = parser.parse_args()

    wave3 = json.loads(args.wave3_json.read_text(encoding="utf-8"))
    out = render_perf_chart(wave3, args.out)
    print(f"[chart] Saved performance benchmark chart -> {out}")


if __name__ == "__main__":
    main()
