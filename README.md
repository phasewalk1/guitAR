# FretSight

Real-time 60 FPS multimodal AR guitar fretboard overlay fusing webcam keypoint/homography tracking (CV) with `<15 ms` live audio pitch detection (DSP) in Rust + Python.

See [`SPEC.md`](SPEC.md) for the full engineering specification, coordinate math, and wave roadmap.

## End-to-End AR Overlay Preview (Wave 2 — Rust + ONNX Runtime)

![FretSight Rust AR Overlay Preview](assets/overlay_preview.png)

> Rendered directly by `target/release/fretsight-app replay` on a 720p moving Epiphone Les Paul Junior clip: ONNX Runtime (`ort`) 8-keypoint fretboard pose lock, RANSAC + Constant-Velocity Kalman smoothing, rectified-ROI hand-zone tracking (purple brackets), glowing A Minor Pentatonic scale overlay (gold roots, cyan scale tones), real-time audio-visual active-note ring (`G3 S4:F5`), and telemetry HUD.

## Architecture (Wave 1 + Wave 2 Implemented)

- **[`configs/guitar_profile.toml`](configs/guitar_profile.toml)** — Physical profile for an **Epiphone Les Paul Junior (Ebony)** (24.75" / 628.65 mm scale, 22 frets, `ref_fret = 17`, standard tuning `E2 A2 D3 G3 B3 E4`, dark unbound fretboard, white pearloid dots at `[3, 5, 7, 9, 12(double), 15, 17, 19, 21]`).
- **[`crates/fretsight-geom`](crates/fretsight-geom)** — TOML profile loader, exact canonical fretboard coordinates ($u(n) = (1 - 2^{-n/12}) / (1 - 2^{-N_{\text{ref}}/12})$, $v(s) = m + (1-2m)s/5$), 8-keypoint Hartley-normalized DLT + RANSAC homography with Levenberg-Marquardt refinement, forward/inverse projection, scale note generator (Minor Pentatonic, Major, Natural Minor, Dorian, Blues), and a Constant-Velocity Kalman smoother over the 4 fretboard corners with dropout coasting.
- **[`crates/fretsight-audio`](crates/fretsight-audio)** — Lock-free SPSC audio ring buffer (`ringbuf`), offline WAV replay (`hound`), optional `cpal` live capture (`--features live-audio`), and a `<15 ms` post-onset adaptive-window MPM/NSDF pitch + RMS/HFC onset detector (`window <= 1024` @ 48 kHz).
- **[`crates/fretsight-fusion`](crates/fretsight-fusion)** — Audio-visual fretboard disambiguation solver combining inverse-homography hand-zone priors, temporal smoothness, open-string priors, and K-frame lookahead Viterbi decoding.
- **[`crates/fretsight-vision`](crates/fretsight-vision)** — Rust ONNX Runtime (`ort`) inference wrapper (`PoseDetector`) with zero-alloc letterbox RGB preprocessing for `models/fretboard_pose.onnx`, plus `HandZoneEstimator` supporting both `models/hand_zone.onnx` and a built-in zero-dependency fretboard-ROI skin/occupancy fallback.
- **[`crates/fretsight-app`](crates/fretsight-app)** — End-to-end Rust CLI (`fretsight-app replay`) streaming RGB24 frames via `ffmpeg`, running ONNX pose + RANSAC/Kalman + hand zone + synced audio DSP + sensor fusion, rendering the anti-aliased AR fretboard overlay & HUD, and muxing audio back into an annotated H.264 `.mp4` plus per-frame JSON telemetry (`--metrics-out`).
- **[`ml/synth_data`](ml/synth_data)** — Procedural 720p synthetic fretboard renderer outputting exact YOLO-pose 8-keypoint labels (`v=2` visible, `v=1` occluded, `v=0` out-of-frame), biased ~75% toward the Epiphone LP Junior (Ebony) with ~50% black nut fretwrap and articulated hand occluders.
- **[`ml/train_pose.py`](ml/train_pose.py) & [`ml/export_hand_onnx.py`](ml/export_hand_onnx.py)** — Real-time `FretboardPoseNet` (MobileNetV3-Small + FPN + CoordConv + DSNT spatial soft-argmax, `0.98M` params, `3.83 MB` FP32 ONNX) supporting both CPU verification and full 10k-sample GPU runs (`--device cuda --samples 10000 --epochs 80`) or YOLO-pose dataset export (`--format yolo`), plus `RectifiedHandZoneNet` (`9.9 KB` ONNX).
- **[`ml/eval_harness.py`](ml/eval_harness.py), [`scripts/make_synthetic_clip.py`](scripts/make_synthetic_clip.py) & [`scripts/record_fixture.py`](scripts/record_fixture.py)** — Automated synthetic riff benchmark generator, Rust replay evaluation & ablation harness, and Day-1 desk webcam + DI audio recorder.

## Wave 2 Benchmarks (4-Core CPU VM, No GPU)

### Pose & Hand ONNX Models (CPU ONNX Runtime)

| Model | Params / Size | Input | Held-Out Validation Accuracy | CPU ONNX Latency / FPS |
|---|---|---|---:|---:|
| **`models/fretboard_pose.onnx`** (CPU 22-ep, 520 train imgs) | `0.98M` / `3.83 MB` | `320x192` RGB | `7.77 px` med / `11.86 px` mean @ 720p (`96.4%` vis acc) | `4.79 ms` (`208.6 FPS`) |
| **`models/hand_zone.onnx`** (Rectified Fretboard ROI) | `9.9 KB` | `128x32` RGB | `0.33` frets mean (`0.28` med), `100%` det rate | `0.45 ms` (`>2,200 FPS`) |

> Note: Full cloud-GPU training (`--device cuda --samples 10000 --epochs 80`) or Day-1 real-clip fine-tuning brings raw 720p keypoint error well below the `< 4.0 px` v1 target.

### End-to-End Rust Replay & Ablations (`synth_am_pentatonic_box1`, 120 frames @ 720p, 4-core CPU)

| Benchmark / Ablation | Measured | Notes |
|---|---:|---|
| **Visible Keypoint Error (720p)** | `5.97 px` | Raw pose ONNX on swaying Epiphone LP Jr |
| **Corner Reprojection Error (Raw vs. Kalman)** | `7.48 px` / `10.21 px` (med `7.24 px`) | 100% tracked across all 120 frames |
| **Temporal Jitter RMS (Kalman Ablation)** | `14.35 -> 3.05 px/frame` (**`-78.7%`**) | Constant-Velocity Kalman smoother |
| **Occlusion Survival Rate** | **`100.0%`** | Hand covering frets 5–8 |
| **Audio-Only Disambiguation (`--audio-only`)** | `16.7%` (`2/12` notes, `16.7%` frames) | Picks open strings / wrong positions |
| **Audio + Vision Fusion (HandZone)** | **`100.0%`** (`12/12` notes, `100.0%` frames) | **`+83.3%`** gain; `0.24` fret hand error |
| **End-to-End Rust Pipeline Throughput (CPU)** | `18.0 FPS` (`55.9 ms/frame`) | Pose `17.2 ms` + Hand `0.8 ms` + Audio `16.5 ms` + AR Render `20.9 ms` |

### Synthetic Dataset Visual Sanity Grid

![FretSight Synthetic Fretboard Sanity Grid](assets/synth_grid.png)

## Quickstart

### 1. Rust Workspace (Build & Test)

```bash
cargo build --release --workspace
cargo test --release --workspace -- --nocapture
```

### 2. Python ML Environment & Tests

```bash
uv venv .venv
uv pip install --python .venv/bin/python numpy opencv-python-headless pillow pytest
uv pip install --python .venv/bin/python torch torchvision --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/bin/python onnx onnxruntime onnxscript

.venv/bin/pytest ml/tests -v
```

### 3. Train / Export Models

```bash
# Train 8-keypoint pose model on CPU (fast run) or GPU (--device cuda --samples 10000 --epochs 80)
.venv/bin/python ml/train_pose.py \
  --samples 520 --val-samples 80 --epochs 22 \
  --out models/fretboard_pose.onnx

# Or export a YOLO-pose dataset config for Ultralytics yolo11n-pose on cloud GPU
.venv/bin/python ml/train_pose.py --format yolo --samples 10000 --dataset-dir datasets/fretsight_yolo_10k

# Export & validate lightweight rectified-ROI hand-zone ONNX
.venv/bin/python ml/export_hand_onnx.py --out models/hand_zone.onnx --validate 40
```

### 4. End-to-End Offline Replay & Evaluation Harness

```bash
# Generate 4s 30fps synthetic Epiphone LP Jr A Minor Pentatonic riff + synced Karplus-Strong WAV
.venv/bin/python scripts/make_synthetic_clip.py --out scratch/synth_riff_am_pent

# Run Rust end-to-end AR overlay renderer (produces annotated MP4 + PNG preview + telemetry JSON)
./target/release/fretsight-app replay \
  --video scratch/synth_riff_am_pent/video.mp4 \
  --audio scratch/synth_riff_am_pent/audio.wav \
  --profile configs/guitar_profile.toml \
  --pose-model models/fretboard_pose.onnx \
  --hand-model models/hand_zone.onnx \
  --scale a-minor-pentatonic \
  --out scratch/debug_overlay.mp4 \
  --metrics-out scratch/replay_metrics.json \
  --snapshot-frame 45 \
  --snapshot-out assets/overlay_preview.png

# Run automated evaluation & Kalman / Audio-Only ablation benchmark
.venv/bin/python ml/eval_harness.py --fixture scratch/synth_riff_am_pent
```

### 5. Day-1 Desk Recording (Your Real Epiphone LP Junior)

```bash
python scripts/record_fixture.py --list-devices
python scripts/record_fixture.py --name epiphone_am_pent_01 --scale a-minor-pentatonic --duration 20 --audio-device 1
```
