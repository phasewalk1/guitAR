"""Day-1 desk fixture recorder: captures synced webcam MP4 + DI/mic WAV clips for FretSight.

Saves each take into `fixtures/<clip_name>/` matching the `SPEC.md` Section 4.4 offline fixture
contract:
    - `video.mp4`  (720p or 1080p @ 30/60fps, H.264)
    - `audio.wav`  (48 kHz mono float32/PCM16, synced to frame 0)
    - `meta.json`  (`fps`, `scale`, `guitar_profile`, `audio_device`, `notes_gt` placeholder)

Dependencies (on your local desktop machine with webcam + audio interface):
    pip install opencv-python sounddevice numpy

Usage:
    # 1. List connected audio interfaces (DI box / Scarlett / Audient / built-in mic):
    python scripts/record_fixture.py --list-devices

    # 2. Record a 20-second clip of your Epiphone LP Junior playing A Minor Pentatonic:
    python scripts/record_fixture.py \
        --name epiphone_am_pent_01 \
        --scale a-minor-pentatonic \
        --duration 20 \
        --camera 0 \
        --audio-device 1 \
        --width 1280 --height 720 --fps 30
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import queue
import shutil
import subprocess
import sys
import time
import wave

import cv2
import numpy as np


def _import_sounddevice():
    try:
        import sounddevice as sd  # type: ignore[import-not-found]
    except ImportError as exc:
        raise SystemExit(
            "sounddevice is required for live desk audio recording.\n"
            "Install it on your desktop Python environment with:\n"
            "  pip install sounddevice opencv-python numpy"
        ) from exc
    return sd


def list_audio_devices() -> None:
    sd = _import_sounddevice()
    print("=== Available Audio Input Devices ===")
    for idx, dev in enumerate(sd.query_devices()):
        if dev["max_input_channels"] > 0:
            print(
                f"  [{idx:2d}] {dev['name']} "
                f"(in_ch={dev['max_input_channels']}, default_sr={int(dev['default_samplerate'])} Hz)"
            )


def write_mono_wav_pcm16(path: Path, sample_rate: int, audio_f32: np.ndarray) -> None:
    clipped = np.clip(audio_f32, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def record_fixture(args: argparse.Namespace) -> Path:
    sd = _import_sounddevice()

    out_dir = args.out_root / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_video_path = out_dir / "video_raw.mp4"
    final_video_path = out_dir / "video.mp4"
    audio_path = out_dir / "audio.wav"
    meta_path = out_dir / "meta.json"

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open camera index {args.camera}")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, args.fps)

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or args.width
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or args.height
    actual_fps = float(cap.get(cv2.CAP_PROP_FPS)) or float(args.fps)
    if actual_fps < 5.0 or actual_fps > 240.0:
        actual_fps = float(args.fps)

    print(
        f"[record] Camera {args.camera} ready: {actual_w}x{actual_h} @ {actual_fps:.1f} fps | "
        f"Audio SR={args.sample_rate} Hz (device={args.audio_device}, ch={args.audio_channel})"
    )

    # Brief countdown so the guitarist can get hands in position on the Epiphone LP Junior.
    if args.countdown > 0:
        t_cd = time.perf_counter()
        while True:
            rem = args.countdown - (time.perf_counter() - t_cd)
            if rem <= 0.0:
                break
            ok, frame = cap.read()
            if ok and not args.no_preview:
                vis = frame.copy()
                cv2.putText(
                    vis,
                    f"Starting in {int(rem) + 1}...  Scale: {args.scale}",
                    (28, 52),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.1,
                    (60, 235, 255),
                    2,
                    cv2.LINE_AA,
                )
                cv2.imshow("FretSight Fixture Recorder (Q to abort)", vis)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    cap.release()
                    cv2.destroyAllWindows()
                    raise SystemExit("Recording cancelled during countdown.")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(raw_video_path), fourcc, actual_fps, (actual_w, actual_h))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Failed to open VideoWriter at {raw_video_path}")

    audio_q: queue.Queue[np.ndarray] = queue.Queue()
    audio_chunks: list[np.ndarray] = []
    latest_rms = [0.0]

    def audio_callback(indata: np.ndarray, frames: int, time_info, status) -> None:
        if status:
            print(f"[audio warning] {status}", file=sys.stderr)
        ch = min(args.audio_channel, indata.shape[1] - 1)
        mono = indata[:, ch].copy()
        latest_rms[0] = float(np.sqrt(np.mean(mono * mono)))
        audio_q.put(mono)

    stream = sd.InputStream(
        samplerate=args.sample_rate,
        device=args.audio_device,
        channels=max(1, args.audio_channel + 1),
        dtype="float32",
        blocksize=256,
        callback=audio_callback,
    )

    print(f"[record] RECORDING {args.duration:.1f}s clip -> {out_dir} (press 'q' to stop early)...")
    frame_timestamps: list[float] = []
    frame_count = 0

    with stream:
        t0 = time.perf_counter()
        while True:
            elapsed = time.perf_counter() - t0
            if elapsed >= args.duration:
                break

            ok, frame = cap.read()
            if not ok:
                break
            writer.write(frame)
            frame_timestamps.append(round(elapsed, 5))
            frame_count += 1

            while not audio_q.empty():
                audio_chunks.append(audio_q.get_nowait())

            if not args.no_preview:
                vis = frame.copy()
                # Live recording badge + audio VU bar.
                cv2.circle(vis, (28, 30), 10, (40, 50, 245), -1, cv2.LINE_AA)
                cv2.putText(
                    vis,
                    f"REC {elapsed:4.1f}/{args.duration:.0f}s | {args.scale}",
                    (48, 38),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (240, 245, 250),
                    2,
                    cv2.LINE_AA,
                )
                bar_w = int(min(1.0, latest_rms[0] * 6.0) * 220)
                cv2.rectangle(vis, (24, 54), (244, 68), (35, 40, 48), -1)
                cv2.rectangle(vis, (24, 54), (24 + bar_w, 68), (50, 235, 130), -1)
                cv2.imshow("FretSight Fixture Recorder (Q to stop)", vis)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    while not audio_q.empty():
        audio_chunks.append(audio_q.get_nowait())

    cap.release()
    writer.release()
    if not args.no_preview:
        cv2.destroyAllWindows()

    measured_dur = frame_timestamps[-1] if frame_timestamps else args.duration
    measured_fps = (frame_count / max(measured_dur, 1e-3)) if frame_count > 1 else actual_fps

    audio_all = np.concatenate(audio_chunks) if audio_chunks else np.zeros(0, dtype=np.float32)
    write_mono_wav_pcm16(audio_path, args.sample_rate, audio_all)

    # Re-encode to clean H.264 MP4 with muxed audio if ffmpeg is available.
    if shutil.which("ffmpeg"):
        cmd = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(raw_video_path),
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
            str(final_video_path),
        ]
        subprocess.run(cmd, check=True)
        raw_video_path.unlink(missing_ok=True)
    else:
        raw_video_path.rename(final_video_path)

    meta = {
        "name": args.name,
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "guitar_profile": args.profile,
        "scale": args.scale,
        "width": actual_w,
        "height": actual_h,
        "fps": round(measured_fps, 3),
        "num_frames": frame_count,
        "duration_sec": round(measured_dur, 3),
        "sample_rate": args.sample_rate,
        "audio_samples": int(audio_all.shape[0]),
        "notes_gt": [],
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    print(
        f"[record] Saved fixture to {out_dir}\n"
        f"  video : {final_video_path} ({frame_count} frames @ {measured_fps:.1f} fps)\n"
        f"  audio : {audio_path} ({audio_all.shape[0] / args.sample_rate:.2f}s @ {args.sample_rate} Hz)\n"
        f"  meta  : {meta_path}"
    )
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Record synced webcam MP4 + DI/mic WAV fixtures for FretSight."
    )
    parser.add_argument("--list-devices", action="store_true", help="List available audio input devices and exit")
    parser.add_argument("--name", default="take_01", help="Fixture folder name under fixtures/")
    parser.add_argument("--out-root", type=Path, default=Path("fixtures"), help="Root fixtures directory")
    parser.add_argument("--scale", default="a-minor-pentatonic", help="Scale played in this clip")
    parser.add_argument("--profile", default="configs/guitar_profile.toml", help="Guitar profile path")
    parser.add_argument("--duration", type=float, default=20.0, help="Recording duration in seconds")
    parser.add_argument("--countdown", type=float, default=3.0, help="Pre-roll countdown seconds")
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index")
    parser.add_argument("--width", type=int, default=1280, help="Capture width (e.g. 1280 or 1920)")
    parser.add_argument("--height", type=int, default=720, help="Capture height (e.g. 720 or 1080)")
    parser.add_argument("--fps", type=int, default=30, help="Target capture FPS (30 or 60)")
    parser.add_argument("--sample-rate", type=int, default=48_000, help="Audio sample rate (Hz)")
    parser.add_argument("--audio-device", type=int, default=None, help="Audio device index from --list-devices")
    parser.add_argument("--audio-channel", type=int, default=0, help="Mono input channel index (0 for DI Ch 1)")
    parser.add_argument("--no-preview", action="store_true", help="Disable OpenCV preview window")
    args = parser.parse_args()

    if args.list_devices:
        list_audio_devices()
        return

    record_fixture(args)


if __name__ == "__main__":
    main()
