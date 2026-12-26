"""Cross-platform interactive live webcam + guitar audio mode for FretSight.

Streams live webcam RGB24 frames (OpenCV) + low-latency mono f32 guitar audio (sounddevice)
directly into the compiled Rust engine (`target/release/fretsight-app stream --framed`),
displaying the real-time AR fretboard overlay with instant interactive hotkeys:

    1 - 9       : Switch between 9 musical scales (Minor/Major Pent, Natural Minor, Major,
                  Dorian, Blues, Phrygian, Lydian, Mixolydian)
    r / Shift+R : Cycle root note ascending / descending (C .. B)
    k           : Toggle Constant-Velocity Kalman smoother on/off (live jitter ablation!)
    f           : Toggle Audio-Visual Sensor Fusion vs. Audio-Only mode live
    Space       : Toggle live .mp4 demo recording (saved to recordings/)
    q / Esc     : Quit cleanly (finalizes any active recording)

Dependencies (on your desktop Python environment):
    pip install opencv-python sounddevice numpy

Usage:
    # List audio input interfaces (Scarlett / Audient / DI box / mic):
    python scripts/run_live.py --list-devices

    # Run live interactive webcam + guitar mode:
    python scripts/run_live.py --camera 0 --audio-device 1 --scale a-minor-pentatonic
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import queue
import struct
import subprocess
import sys
from typing import Any

import cv2
import numpy as np

FRAME_IN_MAGIC = b"FSLV"
FRAME_OUT_MAGIC = b"FSOK"

SCALE_PRESET_NAMES = [
    "1: Minor Pentatonic",
    "2: Major Pentatonic",
    "3: Natural Minor",
    "4: Major",
    "5: Dorian",
    "6: Blues",
    "7: Phrygian",
    "8: Lydian",
    "9: Mixolydian",
]


def pack_live_frame(
    rgb_frame: np.ndarray,
    audio_f32: np.ndarray | None = None,
    command: str = "",
) -> bytes:
    """Serialize one `(rgb_frame, audio_f32, command)` packet for `fretsight-app stream --framed`."""
    rgb_bytes = np.ascontiguousarray(rgb_frame, dtype=np.uint8).tobytes()
    if audio_f32 is not None and audio_f32.size > 0:
        aud_arr = np.ascontiguousarray(audio_f32, dtype="<f4")
        aud_bytes = aud_arr.tobytes()
        aud_count = int(aud_arr.size)
    else:
        aud_bytes = b""
        aud_count = 0
    cmd_bytes = command.encode("utf-8") if command else b""
    header = struct.pack(
        "<4sIII",
        FRAME_IN_MAGIC,
        len(rgb_bytes),
        aud_count,
        len(cmd_bytes),
    )
    return header + rgb_bytes + aud_bytes + cmd_bytes


def _read_exact(stream, nbytes: int) -> bytes:
    buf = bytearray()
    while len(buf) < nbytes:
        chunk = stream.read(nbytes - len(buf))
        if not chunk:
            raise EOFError(f"Unexpected EOF from fretsight-app stream ({len(buf)}/{nbytes} bytes)")
        buf.extend(chunk)
    return bytes(buf)


def unpack_live_response(
    stdout_stream,
    width: int,
    height: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Read one rendered RGB24 frame + status JSON packet from `fretsight-app stream --framed`."""
    hdr = _read_exact(stdout_stream, 12)
    magic, rgb_len, status_len = struct.unpack("<4sII", hdr)
    if magic != FRAME_OUT_MAGIC:
        raise RuntimeError(f"Invalid response magic from fretsight-app: {magic!r}")
    expected_rgb = width * height * 3
    if rgb_len != expected_rgb:
        raise RuntimeError(f"RGB length mismatch: expected {expected_rgb}, got {rgb_len}")

    rgb_raw = _read_exact(stdout_stream, rgb_len)
    status_raw = _read_exact(stdout_stream, status_len)
    rgb = np.frombuffer(rgb_raw, dtype=np.uint8).reshape((height, width, 3))
    status = json.loads(status_raw.decode("utf-8"))
    return rgb, status


def map_cv2_key_to_command(keycode: int) -> str | None:
    """Translate an OpenCV `cv2.waitKey()` keycode into a `LiveController` command token."""
    if keycode < 0:
        return None
    k = keycode & 0xFF
    if ord("1") <= k <= ord("9"):
        return chr(k)
    if k == ord("r"):
        return "r"
    if k == ord("R"):
        return "R"
    if k in (ord("k"), ord("K")):
        return "k"
    if k in (ord("f"), ord("F")):
        return "f"
    if k == ord(" "):
        return "space"
    return None


def _import_sounddevice():
    try:
        import sounddevice as sd  # type: ignore[import-not-found]
    except ImportError as exc:
        raise SystemExit(
            "sounddevice is required for live audio input (or pass --no-audio for video-only).\n"
            "Install with: pip install sounddevice opencv-python numpy"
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


def run_live(args: argparse.Namespace) -> None:
    if not args.binary.exists():
        raise FileNotFoundError(
            f"Compiled Rust engine not found at {args.binary}. Build it first with:\n"
            "  cargo build --release --workspace"
        )

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open webcam index {args.camera}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, args.fps)

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or args.width
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or args.height
    actual_fps = float(cap.get(cv2.CAP_PROP_FPS)) or float(args.fps)
    if actual_fps < 5.0 or actual_fps > 240.0:
        actual_fps = float(args.fps)

    audio_q: queue.Queue[np.ndarray] = queue.Queue()
    sd_stream = None
    if not args.no_audio:
        sd = _import_sounddevice()

        def audio_callback(indata: np.ndarray, frames: int, time_info, status) -> None:
            if status:
                print(f"[audio warning] {status}", file=sys.stderr)
            ch = min(args.audio_channel, indata.shape[1] - 1)
            audio_q.put(indata[:, ch].copy())

        sd_stream = sd.InputStream(
            samplerate=args.sample_rate,
            device=args.audio_device,
            channels=max(1, args.audio_channel + 1),
            dtype="float32",
            blocksize=256,
            callback=audio_callback,
        )

    cmd = [
        str(args.binary),
        "stream",
        "--framed",
        "--width",
        str(actual_w),
        "--height",
        str(actual_h),
        "--fps",
        f"{actual_fps:.2f}",
        "--sample-rate",
        str(args.sample_rate),
        "--profile",
        str(args.profile),
        "--pose-model",
        str(args.pose_model),
        "--scale",
        args.scale,
        "--record-dir",
        str(args.record_dir),
        "--threads",
        str(args.threads),
    ]
    if args.hand_model is not None and args.hand_model.exists():
        cmd.extend(["--hand-model", str(args.hand_model)])
    if args.no_kalman:
        cmd.append("--no-kalman")
    if args.audio_only:
        cmd.append("--audio-only")

    print(
        f"[live] Launching Rust engine: {actual_w}x{actual_h} @ {actual_fps:.1f} fps | "
        f"audio={'disabled' if args.no_audio else f'{args.sample_rate}Hz dev={args.audio_device}'}"
    )
    print("[live] Hotkeys: [1-9] Scales | [r/R] Root | [k] Kalman | [f] Fusion | [Space] REC .mp4 | [q/Esc] Quit")

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=sys.stderr,
        bufsize=0,
    )
    assert proc.stdin is not None and proc.stdout is not None

    window_name = "FretSight Live AR — [1-9] Scale | [r/R] Root | [k] Kalman | [f] Fusion | [Space] REC | [Q] Quit"
    pending_cmd = ""

    try:
        if sd_stream is not None:
            sd_stream.start()

        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if bgr.shape[1] != actual_w or bgr.shape[0] != actual_h:
                bgr = cv2.resize(bgr, (actual_w, actual_h), interpolation=cv2.INTER_LINEAR)
            if args.mirror:
                bgr = cv2.flip(bgr, 1)

            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

            chunks: list[np.ndarray] = []
            while True:
                try:
                    chunks.append(audio_q.get_nowait())
                except queue.Empty:
                    break
            audio_chunk = np.concatenate(chunks) if chunks else None

            packet = pack_live_frame(rgb, audio_chunk, pending_cmd)
            pending_cmd = ""
            proc.stdin.write(packet)
            proc.stdin.flush()

            rendered_rgb, status = unpack_live_response(proc.stdout, actual_w, actual_h)
            rendered_bgr = cv2.cvtColor(rendered_rgb, cv2.COLOR_RGB2BGR)

            cv2.imshow(window_name, rendered_bgr)
            key = cv2.waitKey(1)
            if key >= 0:
                low = key & 0xFF
                if low in (ord("q"), 27):  # q or Esc
                    break
                mapped = map_cv2_key_to_command(key)
                if mapped is not None:
                    pending_cmd = mapped
                    print(
                        f"[live] Key '{mapped}' -> scale={status.get('scale_label')} "
                        f"KF={status.get('kalman_enabled')} Fusion={status.get('fusion_enabled')} "
                        f"REC={status.get('recording')}"
                    )
    finally:
        if sd_stream is not None:
            sd_stream.stop()
            sd_stream.close()
        cap.release()
        cv2.destroyAllWindows()
        try:
            proc.stdin.close()
        except Exception:
            pass
        proc.wait(timeout=10)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run FretSight live interactive webcam + guitar audio AR mode."
    )
    parser.add_argument("--list-devices", action="store_true", help="List available audio input devices and exit")
    parser.add_argument(
        "--binary",
        type=Path,
        default=Path("target/release/fretsight-app"),
        help="Path to compiled fretsight-app binary",
    )
    parser.add_argument("--profile", type=Path, default=Path("configs/guitar_profile.toml"))
    parser.add_argument("--pose-model", type=Path, default=Path("models/fretboard_pose.onnx"))
    parser.add_argument("--hand-model", type=Path, default=Path("models/hand_zone.onnx"))
    parser.add_argument("--scale", default="a-minor-pentatonic", help="Initial scale spec")
    parser.add_argument("--camera", type=int, default=0, help="OpenCV webcam index")
    parser.add_argument("--width", type=int, default=1280, help="Capture width")
    parser.add_argument("--height", type=int, default=720, help="Capture height")
    parser.add_argument("--fps", type=float, default=30.0, help="Target webcam FPS")
    parser.add_argument("--sample-rate", type=int, default=48_000, help="Audio sample rate (Hz)")
    parser.add_argument("--audio-device", type=int, default=None, help="Audio device index from --list-devices")
    parser.add_argument("--audio-channel", type=int, default=0, help="Mono input channel (0 for DI Ch 1)")
    parser.add_argument("--no-audio", action="store_true", help="Run video-only tracking without audio capture")
    parser.add_argument("--mirror", action="store_true", help="Horizontally mirror webcam preview")
    parser.add_argument("--record-dir", type=Path, default=Path("recordings"), help="Directory for Space-key .mp4 takes")
    parser.add_argument("--threads", type=int, default=4, help="ONNX Runtime intra-op CPU threads")
    parser.add_argument("--no-kalman", action="store_true", help="Start with Kalman smoother disabled")
    parser.add_argument("--audio-only", action="store_true", help="Start in Audio-Only mode")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.list_devices:
        list_audio_devices()
        return
    run_live(args)


if __name__ == "__main__":
    main()
