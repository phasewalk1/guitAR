"""Generate a smooth 4-second 30fps synthetic Epiphone LP Junior riff clip + synced WAV + GT JSON.

Renders a moving Epiphone Les Paul Junior (Ebony) with an animated fretting hand ascending
the A Minor Pentatonic Box 1 scale (frets 5-8 across all 6 strings), synced to a high-accuracy
Karplus-Strong plucked electric guitar WAV track (48 kHz mono float32), and writes exact
per-frame ground-truth homographies, 8 keypoints, corners, hand fret, and active `(string, fret)`
into `meta.json` for automated end-to-end Rust replay & evaluation.

Usage:
    .venv/bin/python scripts/make_synthetic_clip.py --out scratch/synth_riff_am_pent
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import wave

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import cv2
import numpy as np

from ml.synth_data.generator import (
    IMG_H,
    IMG_W,
    M_CANVAS_TO_UV,
    GuitarAppearance,
    _draw_capsule,
    _render_canonical_guitar,
    _render_indoor_background,
)
from ml.synth_data.geometry import (
    GuitarProfileConfig,
    canonical_keypoints,
    fret_u,
    load_guitar_profile,
    project_points,
    string_v,
)

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# Classic A Minor Pentatonic Box 1 ascending riff (frets 5-8 across strings 0..5).
# Every single note has 2-5 ambiguous positions on the fretboard (Audio-Only fails; Fusion nails it!).
AM_PENTATONIC_BOX1_RIFF: list[tuple[int, int]] = [
    (0, 5),  # A2 (MIDI 45)
    (0, 8),  # C3 (MIDI 48)
    (1, 5),  # D3 (MIDI 50)
    (1, 7),  # E3 (MIDI 52)
    (2, 5),  # G3 (MIDI 55)
    (2, 7),  # A3 (MIDI 57)
    (3, 5),  # C4 (MIDI 60)
    (3, 7),  # D4 (MIDI 62)
    (4, 5),  # E4 (MIDI 64)
    (4, 8),  # G4 (MIDI 67)
    (5, 5),  # A4 (MIDI 69)
    (5, 8),  # C5 (MIDI 72)
]


def midi_to_freq(midi: float) -> float:
    return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))


def midi_to_name(midi: int) -> str:
    return f"{NOTE_NAMES[midi % 12]}{(midi // 12) - 1}"


def synthesize_karplus_strong(
    freq_hz: float,
    sample_rate: int,
    duration_sec: float,
    decay: float = 0.997,
    seed: int = 42,
) -> np.ndarray:
    """High-accuracy Karplus-Strong plucked guitar string with 1st-order Thiran fractional delay."""
    num_samples = int(round(duration_sec * sample_rate))
    total_delay = float(sample_rate) / float(freq_hz)
    int_delay = max(2, int(math.floor(total_delay - 1.0)))
    frac_delay = total_delay - 0.5 - float(int_delay)
    ap_coeff = float((1.0 - frac_delay) / (1.0 + frac_delay))

    rng = np.random.default_rng(seed)
    noise = rng.uniform(-1.0, 1.0, size=int_delay).astype(np.float32)
    noise -= float(noise.mean())

    delay_line = np.zeros(int_delay, dtype=np.float32)
    lp = 0.0
    for i in range(int_delay):
        lp = 0.35 * lp + 0.65 * float(noise[i])
        fund = 0.45 * math.sin(2.0 * math.pi * i / float(int_delay))
        delay_line[i] = 0.55 * lp + fund
    peak = max(1e-6, float(np.max(np.abs(delay_line))))
    delay_line = (delay_line / peak) * 0.78

    out = np.zeros(num_samples, dtype=np.float32)
    ptr = 0
    prev_lp_in = float(delay_line[int_delay - 1])
    ap_prev_in = 0.0
    ap_prev_out = 0.0

    for n in range(num_samples):
        curr = float(delay_line[ptr])
        out[n] = curr
        lp_out = decay * 0.5 * (curr + prev_lp_in)
        prev_lp_in = curr
        ap_out = ap_coeff * lp_out + ap_prev_in - ap_coeff * ap_prev_out
        ap_prev_in = lp_out
        ap_prev_out = ap_out
        delay_line[ptr] = ap_out
        ptr += 1
        if ptr >= int_delay:
            ptr = 0

    # Brief 18ms smooth mute fade-out at end of each note for crisp note separation.
    fade_len = min(int(0.018 * sample_rate), num_samples // 4)
    if fade_len > 1:
        out[-fade_len:] *= np.linspace(1.0, 0.0, fade_len, dtype=np.float32)
    return out


def write_wav_pcm16(path: Path, sample_rate: int, samples: np.ndarray) -> None:
    """Write mono PCM16 WAV cleanly using Python stdlib `wave`."""
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def smooth_camera_homography(
    t_sec: float,
    img_w: int = IMG_W,
    img_h: int = IMG_H,
) -> np.ndarray:
    """Smooth realistic guitarist sway pinhole homography (right-handed Epiphone LP Jr)."""
    l_world = 1.0
    neck_aspect = 0.130
    w_world = l_world * neck_aspect

    m_uv_to_plane = np.array(
        [
            [l_world, 0.0, -0.52 * l_world],
            [0.0, w_world, -0.5 * w_world],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    focal = 1.08 * img_w
    K = np.array(
        [[focal, 0.0, img_w * 0.5], [0.0, focal, img_h * 0.5], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )

    # Smooth natural playing sway (gentle tilt, yaw, pitch, and translation).
    roll_deg = -11.5 + 4.8 * math.sin(2.0 * math.pi * 0.25 * t_sec + 0.3)
    yaw_deg = -6.0 + 7.5 * math.sin(2.0 * math.pi * 0.20 * t_sec)
    pitch_deg = 5.0 + 4.5 * math.cos(2.0 * math.pi * 0.30 * t_sec)

    rx, ry, rz = np.deg2rad(pitch_deg), np.deg2rad(yaw_deg), np.deg2rad(roll_deg)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(rx), -math.sin(rx)], [0.0, math.sin(rx), math.cos(rx)]])
    Ry = np.array([[math.cos(ry), 0.0, math.sin(ry)], [0.0, 1.0, 0.0], [-math.sin(ry), 0.0, math.cos(ry)]])
    Rz = np.array([[math.cos(rz), -math.sin(rz), 0.0], [math.sin(rz), math.cos(rz), 0.0], [0.0, 0.0, 1.0]])
    R = Rz @ Ry @ Rx

    z_dist = 1.56 + 0.07 * math.sin(2.0 * math.pi * 0.25 * t_sec + 1.0)
    tx = 0.02 + 0.045 * math.sin(2.0 * math.pi * 0.25 * t_sec)
    ty = 0.05 + 0.035 * math.cos(2.0 * math.pi * 0.35 * t_sec)
    t = np.array([[tx], [ty], [z_dist]], dtype=np.float64)

    H = K @ np.hstack([R[:, 0:2], t]) @ m_uv_to_plane
    H /= H[2, 2]
    return H


def render_animated_fretting_hand(
    image_bgr: np.ndarray,
    H: np.ndarray,
    profile: GuitarProfileConfig,
    hand_center_fret: float,
    active_string: int,
    active_fret: int,
) -> np.ndarray:
    """Render a consistent, smoothly animated fretting hand pressing `(active_string, active_fret)`."""
    h_img, w_img = image_bgr.shape[:2]
    hand_mask = np.zeros((h_img, w_img), dtype=np.uint8)
    hand_layer = image_bgr.copy()

    u_c = float(fret_u(hand_center_fret, profile.ref_fret))
    u_ahead = float(fret_u(min(profile.num_frets, hand_center_fret + 1.5), profile.ref_fret))
    pts_px = project_points(
        H, np.array([[u_c, 0.0], [u_c, 0.5], [u_c, 1.0], [u_ahead, 0.5]], dtype=np.float64)
    )
    p_top, p_mid, p_bot, p_ahead = pts_px[0], pts_px[1], pts_px[2], pts_px[3]

    n_vec = p_bot - p_top
    neck_w = float(np.linalg.norm(n_vec))
    if neck_w < 10.0:
        return hand_mask
    n_hat = n_vec / neck_w
    t_vec = p_ahead - p_mid
    t_hat = t_vec / max(1e-6, float(np.linalg.norm(t_vec)))

    # Consistent natural warm medium skin tone (BGR).
    skin_bgr = (124, 160, 204)
    skin_dark = (88, 114, 148)
    skin_hi = (144, 182, 226)

    # Soft cast shadow onto fretboard.
    shadow_layer = image_bgr.copy()
    shadow_center = p_mid + n_hat * (0.28 * neck_w) + t_hat * (0.12 * neck_w)
    cv2.ellipse(
        shadow_layer,
        (int(shadow_center[0]), int(shadow_center[1])),
        (int(neck_w * 1.15), int(neck_w * 0.65)),
        math.degrees(math.atan2(t_hat[1], t_hat[0])),
        0,
        360,
        (12, 12, 14),
        -1,
    )
    shadow_layer = cv2.GaussianBlur(shadow_layer, (21, 21), 0)
    hand_layer = cv2.addWeighted(hand_layer, 0.74, shadow_layer, 0.26, 0)

    # Thumb peeking gently over Low-E edge.
    thumb_base = p_top - n_hat * (0.26 * neck_w) - t_hat * (0.20 * neck_w)
    thumb_tip = p_top + n_hat * (0.14 * neck_w) - t_hat * (0.04 * neck_w)
    _draw_capsule(hand_layer, hand_mask, thumb_base, thumb_tip, neck_w * 0.18, skin_bgr, skin_dark)

    # Palm & forearm entering smoothly from bottom-left (High-E side).
    palm_center = p_bot + n_hat * (0.82 * neck_w) - t_hat * (0.08 * neck_w)
    arm_dir = n_hat * 1.0 - t_hat * 0.18
    arm_dir /= max(1e-6, float(np.linalg.norm(arm_dir)))
    wrist_mid = palm_center + arm_dir * (1.85 * neck_w)
    forearm_end = palm_center + arm_dir * max(6.0 * neck_w, 520.0)
    _draw_capsule(hand_layer, hand_mask, palm_center, forearm_end, neck_w * 0.56, skin_bgr, skin_dark)
    _draw_capsule(hand_layer, hand_mask, wrist_mid, forearm_end, neck_w * 0.70, (44, 48, 58), (28, 30, 38))
    cv2.ellipse(
        hand_layer,
        (int(palm_center[0]), int(palm_center[1])),
        (int(neck_w * 0.95), int(neck_w * 0.62)),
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
        (int(neck_w * 0.95), int(neck_w * 0.62)),
        math.degrees(math.atan2(t_hat[1], t_hat[0])),
        0,
        360,
        255,
        -1,
        cv2.LINE_AA,
    )

    # Four articulated fingers (1st=fret 5, 2nd=fret 6, 3rd=fret 7, 4th=fret 8).
    active_finger_idx = max(0, min(3, active_fret - 5))
    active_v = float(string_v(active_string, profile.string_margin_ratio))
    finger_frets = [5.0, 6.0, 7.0, 8.0]
    finger_offsets_t = [-0.68, -0.22, 0.24, 0.68]
    finger_radii = [0.155, 0.16, 0.15, 0.13]

    for f_idx, (f_fret, dt_f, r_ratio) in enumerate(zip(finger_frets, finger_offsets_t, finger_radii)):
        # Active finger presses directly on the active string/fret center; other fingers hover neatly nearby.
        if f_idx == active_finger_idx:
            v_target = active_v
        else:
            v_target = float(np.clip(active_v + 0.14 + 0.04 * abs(f_idx - active_finger_idx), 0.15, 0.90))
        u_f = float(0.5 * (fret_u(f_fret - 1.0, profile.ref_fret) + fret_u(f_fret, profile.ref_fret)))
        tip = project_points(H, np.array([[u_f, v_target]], dtype=np.float64))[0]

        knuckle = palm_center + t_hat * (dt_f * neck_w) - n_hat * (0.28 * neck_w)
        mid_joint = 0.46 * knuckle + 0.54 * tip + n_hat * (0.14 * neck_w)
        rad = neck_w * r_ratio
        _draw_capsule(hand_layer, hand_mask, knuckle, mid_joint, rad * 1.02, skin_bgr, skin_dark)
        _draw_capsule(hand_layer, hand_mask, mid_joint, tip, rad * 0.88, skin_bgr, skin_dark)
        cv2.circle(
            hand_layer,
            (int(round(mid_joint[0])), int(round(mid_joint[1]))),
            max(2, int(round(rad * 0.42))),
            skin_hi,
            -1,
            cv2.LINE_AA,
        )

    feather = cv2.GaussianBlur(hand_mask, (5, 5), 0).astype(np.float32) / 255.0
    comp = (
        hand_layer.astype(np.float32) * feather[:, :, None]
        + image_bgr.astype(np.float32) * (1.0 - feather[:, :, None])
    )
    image_bgr[:] = np.clip(comp, 0, 255).astype(np.uint8)
    return hand_mask


def generate_synthetic_clip(
    out_dir: Path,
    fps: float = 30.0,
    duration_sec: float = 4.0,
    sample_rate: int = 48_000,
    profile_path: Path | None = None,
    seed: int = 2026,
) -> dict:
    """Generate `video.mp4`, `audio.wav`, and `meta.json` inside `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    profile = load_guitar_profile(profile_path)
    canon_kps = canonical_keypoints(profile.ref_fret)
    ref_corners_uv = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, 0.0]], dtype=np.float64)

    num_frames = int(round(duration_sec * fps))
    num_notes = len(AM_PENTATONIC_BOX1_RIFF)
    frames_per_note = num_frames / float(num_notes)
    note_dur_sec = duration_sec / float(num_notes)

    # 1. Build synced 48 kHz Karplus-Strong plucked guitar WAV track.
    total_audio_samples = int(round(duration_sec * sample_rate))
    audio_buf = np.zeros(total_audio_samples, dtype=np.float32)
    notes_gt = []

    for n_idx, (string_idx, fret_idx) in enumerate(AM_PENTATONIC_BOX1_RIFF):
        midi = int(profile.tuning_midi[string_idx] + fret_idx)
        freq = midi_to_freq(float(midi))
        start_sec = n_idx * note_dur_sec
        end_sec = (n_idx + 1) * note_dur_sec
        start_sample = int(round(start_sec * sample_rate))
        # Leave 20ms quiet tail before next pluck for ultra-clean onset boundaries.
        pluck = synthesize_karplus_strong(
            freq,
            sample_rate=sample_rate,
            duration_sec=max(0.10, note_dur_sec - 0.020),
            decay=0.997,
            seed=seed + n_idx * 97,
        )
        end_sample = min(total_audio_samples, start_sample + len(pluck))
        audio_buf[start_sample:end_sample] = pluck[: end_sample - start_sample]
        notes_gt.append(
            {
                "note_idx": n_idx,
                "start_frame": int(round(n_idx * frames_per_note)),
                "end_frame": int(round((n_idx + 1) * frames_per_note)),
                "start_sec": round(start_sec, 4),
                "end_sec": round(end_sec, 4),
                "string": string_idx,
                "fret": fret_idx,
                "midi": midi,
                "note_name": midi_to_name(midi),
                "freq_hz": round(freq, 3),
            }
        )

    audio_path = out_dir / "audio.wav"
    write_wav_pcm16(audio_path, sample_rate, audio_buf)

    # 2. Render fixed canonical Epiphone LP Junior (Ebony) texture + consistent indoor studio background.
    rng = np.random.default_rng(seed)
    appearance = GuitarAppearance(
        preset_name="LP Jr Ebony",
        is_epiphone_lp_jr=True,
        wood_bgr_dark=(22, 26, 32),
        wood_bgr_light=(40, 48, 58),
        has_binding=False,
        binding_bgr=(220, 225, 225),
        inlay_bgr=(228, 232, 236),
        inlay_shape="dot",
        body_bgr=(18, 18, 20),
        body_gloss=0.85,
        pickguard_bgr=(24, 24, 28),
        pickguard_bevel_bgr=(234, 238, 242),
        pickup_ring_bgr=(192, 224, 240),
        nut_bgr=(230, 238, 242),
        headstock_bgr=(19, 19, 22),
    )
    canon_bgr, canon_alpha, canon_fw_occ = _render_canonical_guitar(
        rng, profile, appearance, has_fretwrap=True, fretwrap_occludes_nut=False
    )
    bg_bgr = _render_indoor_background(np.random.default_rng(seed + 7), IMG_W, IMG_H)

    # 3. Stream 120 rendered 720p frames directly into ffmpeg H.264 MP4 encoder.
    video_path = out_dir / "video.mp4"
    ffmpeg_cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{IMG_W}x{IMG_H}",
        "-r",
        f"{fps:.6f}",
        "-i",
        "pipe:0",
        "-i",
        str(audio_path),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-shortest",
        str(video_path),
    ]
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None

    frames_gt = []
    smooth_hand_fret = 6.2

    for f_idx in range(num_frames):
        t_sec = f_idx / fps
        note_idx = min(num_notes - 1, int(f_idx / frames_per_note))
        active_string, active_fret = AM_PENTATONIC_BOX1_RIFF[note_idx]
        active_midi = int(profile.tuning_midi[active_string] + active_fret)

        # Smooth natural hand-center drift within Box 1 (frets ~6.1..6.8 depending on active fret 5..8).
        target_hand_fret = 5.9 + 0.30 * (active_fret - 5.0)
        smooth_hand_fret = 0.72 * smooth_hand_fret + 0.28 * target_hand_fret

        H = smooth_camera_homography(t_sec, IMG_W, IMG_H)
        H_canvas = H @ M_CANVAS_TO_UV

        warped_bgr = cv2.warpPerspective(
            canon_bgr, H_canvas, (IMG_W, IMG_H), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0)
        )
        warped_alpha = cv2.warpPerspective(
            canon_alpha, H_canvas, (IMG_W, IMG_H), flags=cv2.INTER_LINEAR, borderValue=0
        )
        occ_mask = cv2.warpPerspective(
            canon_fw_occ, H_canvas, (IMG_W, IMG_H), flags=cv2.INTER_NEAREST, borderValue=0
        )

        alpha_f = (warped_alpha.astype(np.float32) / 255.0)[:, :, None]
        frame_bgr = np.clip(
            warped_bgr.astype(np.float32) * alpha_f + bg_bgr.astype(np.float32) * (1.0 - alpha_f),
            0,
            255,
        ).astype(np.uint8)

        hand_mask = render_animated_fretting_hand(
            frame_bgr, H, profile, smooth_hand_fret, active_string, active_fret
        )
        occ_mask = np.maximum(occ_mask, hand_mask)

        # Mild realistic webcam sensor noise (deterministic per frame).
        frame_rng = np.random.default_rng(seed + 10_000 + f_idx)
        noise = frame_rng.normal(0.0, 1.8, size=frame_bgr.shape).astype(np.float32)
        frame_bgr = np.clip(frame_bgr.astype(np.float32) + noise, 0, 255).astype(np.uint8)

        proc.stdin.write(frame_bgr.tobytes())

        kps_px = project_points(H, canon_kps)
        corners_px = project_points(H, ref_corners_uv)
        vis = []
        for i in range(8):
            kx, ky = float(kps_px[i, 0]), float(kps_px[i, 1])
            if 0.0 <= kx < IMG_W and 0.0 <= ky < IMG_H:
                ix, iy = int(round(kx)), int(round(ky))
                patch = occ_mask[max(0, iy - 3) : min(IMG_H, iy + 4), max(0, ix - 3) : min(IMG_W, ix + 4)]
                is_occ = bool(patch.size > 0 and float(patch.mean()) >= 96.0)
                vis.append(1 if is_occ else 2)
            else:
                vis.append(0)

        frames_gt.append(
            {
                "frame_idx": f_idx,
                "timestamp_sec": round(t_sec, 5),
                "keypoints_px": [[round(float(x), 3), round(float(y), 3)] for x, y in kps_px],
                "corners_px": [[round(float(x), 3), round(float(y), 3)] for x, y in corners_px],
                "visibility": vis,
                "hand_fret": round(smooth_hand_fret, 3),
                "active_string": active_string,
                "active_fret": active_fret,
                "active_midi": active_midi,
            }
        )

    proc.stdin.close()
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg exited with code {ret}")

    meta = {
        "name": "synth_am_pentatonic_box1",
        "guitar_profile": profile.name,
        "scale": "a-minor-pentatonic",
        "fps": fps,
        "width": IMG_W,
        "height": IMG_H,
        "duration_sec": duration_sec,
        "num_frames": num_frames,
        "sample_rate": sample_rate,
        "notes_gt": notes_gt,
        "frames_gt": frames_gt,
    }
    meta_path = out_dir / "meta.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    print(
        f"[synth_clip] Generated {num_frames} frames ({IMG_W}x{IMG_H} @ {fps:.0f}fps, {duration_sec:.1f}s) "
        f"+ {sample_rate}Hz Karplus-Strong WAV + GT JSON -> {out_dir}"
    )
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic A Minor Pentatonic test clip + WAV + GT.")
    parser.add_argument("--out", type=Path, default=Path("scratch/synth_riff_am_pent"), help="Output fixture directory")
    parser.add_argument("--fps", type=float, default=30.0, help="Video frame rate")
    parser.add_argument("--duration", type=float, default=4.0, help="Clip duration in seconds")
    parser.add_argument("--seed", type=int, default=2026, help="Deterministic random seed")
    parser.add_argument("--profile", type=Path, default=None, help="Optional guitar_profile.toml path")
    args = parser.parse_args()

    generate_synthetic_clip(
        out_dir=args.out,
        fps=args.fps,
        duration_sec=args.duration,
        profile_path=args.profile,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
