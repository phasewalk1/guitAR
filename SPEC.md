# FretSight — Engineering Specification (`SPEC.md`)

> **One-liner:** Real-time 60fps multimodal AR guitar fretboard overlay fusing webcam keypoint/homography tracking (CV) with live audio pitch detection (DSP) in Rust + Python to render locked scale guides and highlight actively played notes.

## 1. Goal & Resume / Demo Thesis

Pure 2D computer vision fails to tell whether a guitarist's finger is *pressing* a string or merely *hovering*, while pure audio DSP cannot tell *which* of the 3–4 identical pitch locations on a guitar neck produced a note. **FretSight** solves both via **real-time multimodal sensor fusion**:

1. **Planar Geometry + Synthetic Data (CV/ML):** Uses the exact mathematical spacing of guitar frets ($d_n = L(1 - 2^{-n/12})$) so a lightweight 8-keypoint pose model + RANSAC planar homography + Kalman filter locks onto the entire fretboard smoothly under motion blur and hand occlusion.
2. **Audio-Visual Sensor Fusion (Robotics/XR):** Projects the detected fretting hand into canonical fretboard coordinates `(fret, string)` and fuses it with `<15ms` audio pitch/onset detection via a minimum-cost / Viterbi solver to illuminate the exact pressed `(string, fret)`.
3. **Real-Time Rust Runtime (Systems/SWE):** Zero-copy frame/inference loop (`ort` + `nalgebra` + `cpal` + `rerun`/`wgpu`) with live FPS, latency, and reprojection-error telemetry.

**Target 25-second demo:** Live webcam view of you shredding scales and riffs on guitar with a glowing AR scale overlay locked tightly to the moving neck and active notes lighting up in real time as you play them, with a sleek telemetry HUD (`60 FPS | 14ms audio | 1.8px err`).

---

## 2. Ruthless v1 Scope & Non-Goals

### In Scope (v1)
- **Single-camera RGB webcam** (1080p/720p @ 30–60fps) + **clean audio input** (DI guitar interface or mic via `cpal`).
- **Offline video+audio replay mode** (critical for remote agents and reproducible benchmarking!) sharing the *exact same* Rust fusion pipeline as live webcam mode.
- **8-keypoint fretboard pose detector** (top/bottom edges at Nut, Fret 5, Fret 12, and Fret 17/body-joint) trained on a procedural synthetic dataset + small fine-tuning set from Day-1 clips, exported to quantized ONNX.
- **RANSAC planar homography + Constant-Velocity Kalman filter** on corner/homography state for jitter-free AR overlay even when 2–4 keypoints are occluded by the fretting hand.
- **Hand-zone estimation** (lightweight ONNX hand detector/landmarks mapped through $H^{-1}$ into canonical fret range `[min_fret, max_fret]`).
- **Real-time monophonic + dyad audio pitch tracker** in Rust (`cpal` + YIN/MPM with onset gating) fused with hand zone via a Viterbi/cost fretboard solver.
- **AR Renderer:** Scale overlay (configurable root + scale: Minor Pentatonic, Major, Dorian, Blues, etc.) + real-time active-note glow + HUD.

### Explicit Non-Goals (Defer Post-v1)
- Stereo depth cameras, head-mounted XR headsets, or SLAM.
- Zero-shot support for arbitrary unseen guitar shapes/7-string/fanned-fret instruments without a quick calibration config (v1 reads `guitar_profile.toml`: scale length, fret count, tuning).
- Full dense polyphonic 6-string jazz-chord transcription or GuitarPro tab export.

---

## 3. System Architecture

```mermaid
flowchart LR
    subgraph Vision["Vision Thread (30-60 FPS)"]
        CAM["Webcam / MP4 Replay"] --> POSE["Fretboard 8-KP ONNX (ort)"]
        CAM --> HAND["Hand Detector ONNX (ort)"]
        POSE --> HOM["RANSAC Homography + Kalman Smoother"]
        HOM --> HINV["Inverse Homography H^-1"]
        HAND --> HINV
        HINV --> ZONE["Fretting Hand Zone [min_fret, max_fret]"]
    end

    subgraph Audio["Audio Thread (Lock-Free, <15ms)"]
        MIC["cpal Audio / WAV Replay"] --> RB["Lock-Free Ring Buffer"]
        RB --> PITCH["YIN / MPM Pitch + Onset Detector"]
        PITCH --> NOTE["Active MIDI Pitch + Confidence"]
    end

    subgraph Fusion["Sensor Fusion & AR Render"]
        ZONE --> SOLV["Viterbi Fretboard Disambiguation Solver"]
        NOTE --> SOLV
        HOM --> RENDER["AR Overlay Renderer (wgpu / Rerun / OpenCV)"]
        SOLV --> RENDER
        RENDER --> OUT["Live Window / Annotated MP4 + Telemetry"]
    end
```

---

## 4. Technical Contracts & Core Math

### 4.1 Canonical Fretboard Coordinate System

Define canonical fretboard space $(u, v) \in [0, 1] \times [0, 1]$:
- $u = 0$: Nut (`fret 0`); $u = 1$: Last tracked reference fret (e.g., `fret 17` or `fret 19`).
- Exact normalized position of fret $n$ for scale length $L$:
$$u(n) = \frac{1 - 2^{-n/12}}{1 - 2^{-N_{\text{ref}}/12}}$$
- $v \in [0, 1]$: Across neck width from low-E edge ($v = 0$) to high-E edge ($v = 1$), with string $s \in \{0..5\}$ at $v(s) = m + (1 - 2m)\frac{s}{5}$ (edge margin $m \approx 0.08$).

**Canonical 8 Keypoints:**
- `KP0, KP1`: Nut (Low-E edge, High-E edge) — `(u(0), 0)`, `(u(0), 1)`
- `KP2, KP3`: Fret 5 (Low-E edge, High-E edge) — `(u(5), 0)`, `(u(5), 1)`
- `KP4, KP5`: Fret 12 (Low-E edge, High-E edge) — `(u(12), 0)`, `(u(12), 1)`
- `KP6, KP7`: Fret 17 (Low-E edge, High-E edge) — `(u(17), 0)`, `(u(17), 1)`

> [!NOTE]
> Because `u(n)` is mathematically fixed, **any 4 visible non-collinear keypoints** out of the 8 suffice to solve the exact homography $H: (u, v) \mapsto (x_{\text{px}}, y_{\text{px}})$ via RANSAC! Even if your hand completely covers frets 5–8, the Nut + Fret 12 + Fret 17 lock the entire neck with sub-pixel accuracy.

### 4.2 Audio-Visual Sensor Fusion Solver

Given active detected MIDI pitch $p_t$, current hand-zone center $f_{\text{hand}}$ and width $\sigma_{\text{hand}}$ (in fret units from $H^{-1}$), and previous resolved state $(s_{t-1}, f_{t-1})$:

1. Enumerate valid candidate positions $\mathcal{C}(p_t) = \{(s, f) \mid \text{open\_midi}[s] + f = p_t,\; 0 \le f \le N_{\text{frets}}\}$.
2. Score each candidate $(s, f) \in \mathcal{C}(p_t)$:
   - Open string ($f = 0$): small prior penalty unless no candidate lies near $f_{\text{hand}}$.
   - Fretted note ($f > 0$):
$$J(s, f) = w_{\text{vis}} \left(\frac{f - f_{\text{hand}}}{\sigma_{\text{hand}}}\right)^2 + w_{\text{smooth}} \left(|f - f_{t-1}| + 1.5 |s - s_{t-1}|\right) + w_{\text{pos}} \cdot \text{stretch\_cost}(s, f)$$
3. Pick $\arg\min J(s, f)$ (or run 3-frame lookahead Viterbi in offline eval mode) and emit `ActiveNote { string, fret, midi_pitch, confidence, cents_bend }`.

### 4.3 Guitar Profile Config (`guitar_profile.toml`)

Configured by default for an **Epiphone Les Paul Junior (Ebony)** (verified from reference photo):

```toml
name = "Epiphone Les Paul Junior (Ebony)"
scale_length_mm = 628.65         # 24.75" Gibson/Epiphone scale
num_frets = 22
ref_fret = 17                    # Canonical KP6/KP7 reference fret (near neck-body joint)
tuning_midi = [40, 45, 50, 55, 59, 64]  # E2 A2 D3 G3 B3 E4
string_margin_ratio = 0.08
inlay_frets = [3, 5, 7, 9, 12, 15, 17, 19, 21]
double_inlay_frets = [12]
fretboard_style = "dark_unbound" # Dark ebony/laurel, no edge binding, white pearloid dots
```

### 4.4 Offline Fixture Contract (For Desk-Free Agent Iteration)

Every Day-1 recorded clip stored in `fixtures/<clip_name>/` follows:
- `video.mp4` (720p or 1080p, 30/60fps)
- `audio.wav` (48 kHz mono float32/PCM16, synced to frame 0)
- `meta.json` (`{ "fps": 60.0, "scale": "A_minor_pentatonic", "notes_gt": [...] }`)
- Optional `keyframes_gt.json` (15–20 hand-labeled frames with the 8 fretboard keypoints for objective reprojection error evals).

---

## 5. Evaluation Harness & Success Benchmarks

Automated CLI (`python -m fretsight_eval.run` calling the Rust binary in offline replay mode) computes:

| Metric | Target (v1) | How It's Measured |
|---|---|---|
| **Keypoint Reprojection Error** | `< 4.0 px` @ 720p | Mean L2 pixel error on held-out labeled frames |
| **Temporal Jitter (RMS)** | `< 1.2 px/frame` | Corner velocity variance on static/smooth neck segments (before vs. after Kalman ablation!) |
| **Occlusion Survival Rate** | `> 95%` frames tracked | % of frames with valid homography when hand covers frets 3–12 |
| **Audio Pitch Latency** | `< 15 ms` p99 | Frame-buffer + YIN window + ring-buffer latency |
| **Fret Disambiguation Accuracy** | `> 92%` | Correct `(string, fret)` vs. ground-truth scale/riff clips (Fusion vs. Audio-Only ablation!) |
| **End-to-End Throughput** | `≥ 45 FPS` CPU / `≥ 60 FPS` GPU | Full Rust pipeline FPS on 720p input |

---

## 6. Repository Layout

```text
fretsight/
├── Cargo.toml                   # Rust workspace
├── SPEC.md                      # This document
├── configs/
│   └── guitar_profile.toml
├── crates/
│   ├── fretsight-geom/          # Canonical fretboard math, RANSAC homography, Kalman filter
│   ├── fretsight-audio/         # Lock-free cpal capture, YIN/MPM pitch + onset detector
│   ├── fretsight-fusion/        # Hand-zone + pitch Viterbi/cost disambiguation solver
│   ├── fretsight-vision/        # ONNX Runtime (ort) fretboard pose + hand detector wrappers
│   └── fretsight-app/           # CLI & live/offline binary (webcam/MP4 + AR overlay renderer)
├── ml/
│   ├── synth_data/              # Procedural synthetic fretboard + occlusion + blur generator
│   ├── train_pose.py            # Ultralytics YOLO11n-pose / RTMPose training + ONNX export
│   ├── export_hand_onnx.py      # Exports lightweight ONNX hand detector
│   └── eval_harness.py          # Computes reprojection, jitter, occlusion & fusion metrics
├── scripts/
│   └── record_fixture.py        # Day-1 helper: records synced webcam MP4 + audio WAV
└── fixtures/                    # Day-1 recorded clips + small labeled eval keyframes
```

---

## 7. Wave-Based Remote-Agent Execution Plan

> [!TIP]
> **Desk-Free First:** Everything in **Wave 1** can be built and verified by remote agents *before* you even record your Day-1 guitar clips (using synthetic renders + synthetic guitar audio!). Recording your 5 short desk clips simply upgrades evaluation from synthetic to real-world.

### Wave 1 — Geometry, Audio, Fusion & Synthetic Data (Start Today, Zero Hardware Needed)

- **Task 1A — Geometry & Kalman Crate (`crates/fretsight-geom`)**
  - *Deliverable:* Exact $1 - 2^{-n/12}$ canonical coordinate math, DLT + RANSAC planar homography solver (`nalgebra`), inverse projection $H^{-1}$, and constant-velocity Kalman smoother over the 4 projected fretboard corners.
  - *Done criteria:* `cargo test` verifies `< 0.5 px` homography recovery with 3 out of 8 keypoints missing/corrupted and proves >60% jitter reduction on synthetic noisy trajectories.
- **Task 1B — Real-Time Audio Pitch & Fusion Crates (`crates/fretsight-audio`, `crates/fretsight-fusion`)**
  - *Deliverable:* Lock-free ring-buffer audio pipeline (`cpal` + WAV replay reader), low-latency YIN/MPM pitch + RMS/HFC onset detector (window ≤ 1024 samples @ 48 kHz), and the audio-visual fretboard disambiguation solver.
  - *Done criteria:* Unit tests on synthetic plucked Karplus-Strong guitar notes across all 6 strings achieve `< 15 ms` latency, `< 10 cents` pitch error, and `> 95%` `(string, fret)` disambiguation accuracy when paired with noisy hand-zone boxes.
- **Task 1C — Procedural Synthetic Fretboard Dataset Generator (`ml/synth_data/`)**
  - *Deliverable:* Python compositor generating 10,000+ diverse 720p training images tailored to dark unbound fretboards (with domain randomization across other finishes too): dark ebony/laurel wood grain, metallic silver fret-wire specular reflections, exact white pearloid dot inlays (`3, 5, 7, 9, double-12, 15, 17, 19, 21`), low-contrast gloss-black body / white-bevel pickguard / cream humbucker ring near fret 16–22, **randomized black nut fretwrap (on/off in ~50% of renders so KP0/KP1 stay robust with the Ernie Ball dampener attached)**, 3D perspective warps, motion blur, lighting/color jitter, random room backgrounds, and synthetic skin-toned hand/finger occluders — outputting exact YOLO-pose 8-keypoint labels + visibility flags (`0/1/2`).
  - *Done criteria:* Generates a clean dataset + visual sanity-check grid PNG (`assets/synth_grid.png`) you can inspect on your phone.

### Wave 2 — Models, Rust Inference & Offline Replay Pipeline

- **Task 2A — Fretboard Pose Model Training & ONNX Export (`ml/train_pose.py`)**
  - *Deliverable:* Train a tiny `yolo11n-pose` (or equivalent `< 3M` param pose net) on the synthetic dataset (+ optional fine-tuning on 30 labeled frames from your Day-1 clips), export FP32/INT8 ONNX, and verify inference speed.
  - *Done criteria:* `< 3.5 px` validation error on synthetic + occluded test split; ONNX export runs at `> 60 FPS` on CPU/CoreML/CUDA.
- **Task 2B — End-to-End Rust Offline Replay & AR Renderer (`crates/fretsight-vision`, `crates/fretsight-app`)**
  - *Deliverable:* Rust CLI taking `--video input.mp4 --audio input.wav --scale "A minor pentatonic" --out debug_overlay.mp4` that runs ONNX pose + hand detection + Kalman homography + audio fusion and renders glowing scale dots, active-note highlights, and telemetry HUD.
  - *Done criteria:* Produces an annotated `.mp4` you can download and watch directly on your phone to judge tracking lock and note accuracy!

### Wave 3 — Real-World Calibration, Live Mode & Demo Polish

- **Task 3A — Day-1 Real Clip Capture & Fine-Tuning (Short Desk Session)**
  - *You at desk (~45 min):* Run `scripts/record_fixture.py` to capture 5 short (20s) clips of your guitar (scales, bends, neck tilts, different lighting).
  - *Remote agent:* Auto-label + fine-tune the pose model on 20–30 keyframes, run `ml/eval_harness.py` (producing Kalman ablation + Fusion vs. Audio-Only ablation tables), and render updated `.mp4` previews.
- **Task 3B — Live Webcam + Audio Interface Mode & Demo Recording (Final Desk Session)**
  - *Deliverable:* Live low-latency webcam + `cpal` mode with interactive hotkey scale switching (`1–9` keys) and clean 1080p capture for your 25s X/Twitter demo + technical write-up.
