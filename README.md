# FretSight

Real-time 60 FPS multimodal AR guitar fretboard overlay fusing webcam keypoint/homography tracking (CV) with `<15 ms` live audio pitch detection (DSP) in Rust + Python.

See [`SPEC.md`](SPEC.md) for the full engineering specification, coordinate math, and wave roadmap.

## Wave 1 Architecture (Implemented)

- **[`configs/guitar_profile.toml`](configs/guitar_profile.toml)** — Physical profile for an **Epiphone Les Paul Junior (Ebony)** (24.75" / 628.65 mm scale, 22 frets, `ref_fret = 17`, standard tuning `E2 A2 D3 G3 B3 E4`, dark unbound fretboard, white pearloid dots at `[3, 5, 7, 9, 12(double), 15, 17, 19, 21]`).
- **[`crates/fretsight-geom`](crates/fretsight-geom)** — TOML profile loader, exact canonical fretboard coordinates ($u(n) = (1 - 2^{-n/12}) / (1 - 2^{-N_{\text{ref}}/12})$, $v(s) = m + (1-2m)s/5$), 8-keypoint Hartley-normalized DLT + RANSAC homography with Levenberg-Marquardt refinement, forward/inverse projection, scale note generator (Minor Pentatonic, Major, Natural Minor, Dorian, Blues), and a Constant-Velocity Kalman smoother over the 4 fretboard corners with dropout coasting.
- **[`crates/fretsight-audio`](crates/fretsight-audio)** — Lock-free SPSC audio ring buffer (`ringbuf`), offline WAV replay (`hound`), optional `cpal` live capture (`--features live-audio`), and a `<15 ms` post-onset adaptive-window MPM/NSDF pitch + RMS/HFC onset detector (`window <= 1024` @ 48 kHz).
- **[`crates/fretsight-fusion`](crates/fretsight-fusion)** — Audio-visual fretboard disambiguation solver combining inverse-homography hand-zone priors, temporal smoothness, open-string priors, and K-frame lookahead Viterbi decoding.
- **[`ml/synth_data`](ml/synth_data)** — Procedural 720p synthetic fretboard renderer outputting exact YOLO-pose 8-keypoint labels (`v=2` visible, `v=1` occluded by hand/fretwrap, `v=0` out-of-frame), biased ~75% toward the Epiphone LP Junior (Ebony) with ~50% black Ernie Ball-style nut fretwrap, articulated hand occluders, 3D perspective warps, diverse indoor backgrounds, motion blur, and ~25% domain randomization across maple/rosewood/walnut necks.

### Synthetic Dataset Visual Sanity Grid

![FretSight Synthetic Fretboard Sanity Grid](assets/synth_grid.png)

## Quickstart

### Rust Crates (Geometry, Audio DSP, Sensor Fusion)

```bash
# Run full workspace release test suite (headless-safe; live cpal capture is behind --features live-audio)
cargo test --release -- --nocapture
```

### Python Synthetic Dataset Generator

```bash
uv venv .venv
uv pip install --python .venv/bin/python numpy opencv-python-headless pillow pytest

# Run synthetic data & geometry unit tests
.venv/bin/pytest ml/tests -v

# Generate a YOLO-pose dataset + 4x3 annotated visual sanity grid
.venv/bin/python -m ml.synth_data.generate \
  --num-samples 200 \
  --out scratch/synth_sample_200 \
  --grid assets/synth_grid.png \
  --workers 4
```
