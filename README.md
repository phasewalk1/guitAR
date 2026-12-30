# FretSight

> [!WARNING]
> This project is a work-in-progress, and the current README was slopped out by Gemini 4 Neon. I will be re-writing all of the public-facing docs by hand very soon.

**Real-time 72+ FPS (CPU) multimodal AR guitar fretboard overlay** fusing webcam 8-keypoint/homography tracking (CV) with `< 15 ms` real-FFT audio pitch detection (DSP) in Rust + Python.

See [`SPEC.md`](SPEC.md) for the full engineering specification.

## End-to-End AR Overlay Preview (Rust + ONNX Runtime)

![FretSight Rust AR Overlay Preview](assets/overlay_preview.png)

> Rendered directly by `target/release/fretsight-app replay` on a 720p moving Epiphone Les Paul Junior clip: ONNX Runtime (`ort`) 8-keypoint fretboard pose lock, RANSAC + Constant-Velocity Kalman smoothing, rectified-ROI hand-zone tracking (purple brackets), glowing A Minor Pentatonic scale overlay (gold roots, cyan scale tones), real-time audio-visual active-note ring (`G3 S4:F5`), and telemetry HUD.

## Wave 2 → Wave 3 Rust Real-Time Optimization (`18.0 → 72.8 FPS` on 4-Core CPU)

![FretSight Wave 2 vs Wave 3 Performance Benchmark](assets/perf_benchmark.png)

### Per-Stage Compute Breakdown (`synth_am_pentatonic_box1`, 120 frames @ 720p, 4-Core CPU)

| Pipeline Stage | Wave 2 Baseline | Wave 3 Optimized | Speedup | What Changed |
|---|---:|---:|---:|---|
| **AR Overlay + HUD Render** (`fretsight-app`) | `20.90 ms` | **`1.67 ms`** | **`12.5×`** | Scanline-band AA lines, Porter-Duff dot/ring sprite LUTs, zero-sqrt glow LUT, fixed-point int blend, 0 allocs |
| **Audio Pitch + Onset DSP** (`fretsight-audio`) | `16.50 ms` | **`0.43 ms`** | **`38.4×`** | Half-size radix-2 real-FFT exact autocorrelation (`O(N log N)`), adaptive sustain stride, 0 allocs |
| **Pose ONNX Inference** (`ort`, `320×192`) | `17.20 ms` | **`10.97 ms`** | **`1.6×`** | Eliminated dual-session ORT thread-spin contention, unrolled `4×4` box letterbox, `batch=1` override |
| **Hand-Zone ROI** (`H⁻¹` `128×32`) | `0.79 ms` | **`0.61 ms`** | **`1.3×`** | 1-thread no-spin ORT session + incremental homography warp |
| **Total Compute / Frame** | `55.90 ms` (`18.0 FPS`) | **`13.74 ms` (`72.8 FPS`)** | **`4.04×`** | Pipelined Pose + Audio (`std::thread::scope`) + background `ffmpeg` frame prefetcher |

### End-to-End Accuracy & Ablation Benchmarks (4-Core CPU, No GPU)

| Benchmark / Ablation | Measured | SPEC v1 Target | Status |
|---|---:|---:|:---:|
| **End-to-End Rust Pipeline FPS (720p CPU)** | **`72.8 FPS`** (`13.74 ms/frame`) | `>= 45 FPS` | **PASS** |
| **Occlusion Survival Rate** | **`100.0%`** (hand covering frets 5–8) | `> 95%` | **PASS** |
| **Audio-Only Disambiguation (`--audio-only`)** | `16.7%` (`2/12` notes, `16.7%` frames) | baseline | — |
| **Audio + Vision Fusion (HandZone)** | **`100.0%`** (`12/12` notes, `100.0%` frames, **`+83.3%`** gain) | `> 92%` | **PASS** |
| **Audio Pitch Accuracy & Lock Latency** (42 Karplus-Strong notes) | **`0.11 cents`** avg (`0.49` max) / **`6.05 ms`** avg (`13.35 ms` max) | `< 10 cents` / `< 15 ms` | **PASS** |
| **Temporal Jitter RMS (Kalman Ablation)** | `14.35 → 3.05 px/frame` (**`-78.7%`**) | `> 60%` reduction | **PASS** |
| **Visible Keypoint Error (720p, CPU-trained 520 imgs)** | `5.97 px` (`0.24` fret hand error) | `< 4.0 px` (GPU/fine-tuned) | GPU/Day-1 |

### Pose & Hand ONNX Models

| Model | Params / Size | Input | Held-Out Validation Accuracy | CPU ONNX Latency |
|---|---|---|---:|---:|
| **`models/fretboard_pose.onnx`** (CPU 520 imgs) | `0.98M` / `3.83 MB` | `320×192` RGB | `7.77 px` med / `11.86 px` mean @ 720p (`96.4%` vis acc) | `4.79 ms` (`208.6 FPS`) |
| **`models/hand_zone.onnx`** (Rectified Fretboard ROI) | `9.9 KB` | `128×32` RGB | `0.33` frets mean (`0.28` med), `100%` det rate | `0.45 ms` (`>2,200 FPS`) |

### Synthetic Dataset Visual Sanity Grid

![FretSight Synthetic Fretboard Sanity Grid](assets/synth_grid.png)

---

## Architecture

- **[`configs/guitar_profile.toml`](configs/guitar_profile.toml)** — Physical profile for an **Epiphone Les Paul Junior (Ebony)** (`24.75"` / `628.65 mm` scale, 22 frets, `ref_fret = 17`, standard tuning `E2 A2 D3 G3 B3 E4`, dark unbound fretboard, white pearloid dots at `[3, 5, 7, 9, 12(double), 15, 17, 19, 21]`).
- **[`crates/fretsight-geom`](crates/fretsight-geom)** — Exact canonical fretboard math ($u(n) = (1 - 2^{-n/12}) / (1 - 2^{-N_{\text{ref}}/12})$), Hartley-normalized DLT + RANSAC + LM planar homography, Constant-Velocity Kalman corner smoother, and all **9 musical scale presets** (`Minor/Major Pentatonic`, `Natural Minor`, `Major`, `Dorian`, `Blues`, `Phrygian`, `Lydian`, `Mixolydian`).
- **[`crates/fretsight-audio`](crates/fretsight-audio)** — Lock-free SPSC audio ring buffer (`ringbuf`), WAV replay (`hound`), optional `cpal` live capture (`--features live-audio`), and a zero-allocation **half-size radix-2 real-FFT MPM pitch + RMS/HFC onset detector** (`0.43 ms/video-frame`, `< 15 ms` lock latency, `0.11 cents` avg error).
- **[`crates/fretsight-fusion`](crates/fretsight-fusion)** — Audio-visual fretboard disambiguation solver combining inverse-homography hand-zone priors, temporal smoothness, open-string priors, and K-frame lookahead Viterbi decoding.
- **[`crates/fretsight-vision`](crates/fretsight-vision)** — Rust ONNX Runtime (`ort`) wrappers (`PoseDetector`, `HandZoneEstimator`) with unrolled `4×4`/`2×2` box-area letterbox preprocessing and no-spin multi-core threading.
- **[`crates/fretsight-app`](crates/fretsight-app)** — End-to-end Rust engine offering:
  - `fretsight-app replay` — Pipelined offline MP4 + WAV AR renderer & telemetry exporter.
  - `fretsight-app stream` — Headless real-time streaming engine (raw RGB24 pipes or `--framed` interactive live protocol with `LiveController` hotkeys & live `.mp4` demo recording).
- **[`ml/`](ml/) & [`scripts/`](scripts/)** — Procedural synthetic data generator (`ml/synth_data`), `FretboardPoseNet` trainer (`ml/train_pose.py`), interactive ONNX-assisted keyframe labeler (`ml/label_keyframes.py`), 80/20 mixed-batch real-clip fine-tuner (`ml/finetune_real.py`), evaluation & ablation harness (`ml/eval_harness.py`), cross-platform live webcam+audio runner (`scripts/run_live.py`), Day-1 desk recorder (`scripts/record_fixture.py`), and 1-command GPU training script (`scripts/train_gpu.sh`).

---

## Quickstart

### 1. Build & Test Rust + Python

```bash
# Build & test all 5 Rust crates (zero X11/ALSA dependencies in headless CI)
cargo build --release --workspace
cargo test --release --workspace -- --nocapture

# Optional: compile with native Rust cpal live audio capture (requires libasound2-dev on Linux)
cargo check -p fretsight-app --features live-audio

# Python ML environment & test suite (Wave 1 + Wave 2 + Wave 3)
uv venv .venv
uv pip install --python .venv/bin/python numpy opencv-python-headless pillow pytest
uv pip install --python .venv/bin/python torch torchvision --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/bin/python onnx onnxruntime onnxscript
.venv/bin/pytest ml/tests -v
```

### 2. Offline Replay & Automated Evaluation Benchmark

```bash
# Generate 4s 30fps synthetic Epiphone LP Jr riff + synced Karplus-Strong WAV
.venv/bin/python scripts/make_synthetic_clip.py --out scratch/synth_riff_am_pent

# Run Rust end-to-end AR overlay renderer (annotated MP4 + PNG snapshot + telemetry JSON)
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

# Run automated evaluation, Kalman & Audio-Only ablations, and refresh benchmark chart
.venv/bin/python ml/eval_harness.py --fixture scratch/synth_riff_am_pent --out-json scratch/eval_wave3.json
.venv/bin/python scripts/plot_perf_benchmark.py --wave3-json scratch/eval_wave3.json --out assets/perf_benchmark.png
```

---

## Desk Day-1 Quickstart (Your Real Epiphone LP Junior)

Install desktop camera + audio dependencies once (`pip install opencv-python sounddevice numpy`), then run the complete 4-step workflow:

### Step 1: Record 20s Real Guitar Clips (`scripts/record_fixture.py`)

```bash
python scripts/record_fixture.py --list-devices
python scripts/record_fixture.py \
  --name epiphone_am_pent_01 \
  --scale a-minor-pentatonic \
  --duration 20 \
  --camera 0 \
  --audio-device 1
```

### Step 2: Auto-Propose & Click-to-Nudge 25 Keyframes (`ml/label_keyframes.py`)

```bash
# Interactive GUI (0-7 select KP, Left-click nudge, Right-click toggle occluded v=1, s/Enter save)
python ml/label_keyframes.py \
  --input fixtures/ \
  --pose-model models/fretboard_pose.onnx \
  --num-frames 25 \
  --out-dir fixtures/labeled_real
```

### Step 3: 80/20 Mixed-Batch Real Fine-Tuning & ONNX Re-Export (`ml/finetune_real.py`)

```bash
# Mixes 80% synthetic Epiphone LP Jr renders + 20% strongly augmented real keyframes
python ml/finetune_real.py \
  --real-labels fixtures/labeled_real/keyframes_labels.npz \
  --ckpt scratch/pose_best.pt \
  --synth-samples 400 \
  --epochs 15 \
  --out models/fretboard_pose.onnx

# Or scale up to 10,000 samples / 80 epochs on Colab, Modal, or a local NVIDIA GPU:
REAL_LABELS=fixtures/labeled_real/keyframes_labels.npz ./scripts/train_gpu.sh
```

### Step 4: Live Interactive Webcam + Guitar AR Mode (`scripts/run_live.py`)

```bash
python scripts/run_live.py --list-devices
python scripts/run_live.py --camera 0 --audio-device 1 --scale a-minor-pentatonic
```

| Hotkey | Action |
|---|---|
| **`1` – `9`** | Switch scale live: `1` Minor Pent, `2` Major Pent, `3` Natural Minor, `4` Major, `5` Dorian, `6` Blues, `7` Phrygian, `8` Lydian, `9` Mixolydian |
| **`r` / `Shift+R`** | Cycle root note ascending / descending (`C` through `B`) |
| **`k`** | Toggle Constant-Velocity Kalman smoother on/off live (instant visual jitter ablation) |
| **`f`** | Toggle Audio-Visual Sensor Fusion vs. Audio-Only mode live |
| **`Space`** | Start / stop live `.mp4` demo recording (with synced audio, saved to `recordings/`) |
| **`q` / `Esc`** | Quit cleanly (finalizing any active `.mp4` recording) |
