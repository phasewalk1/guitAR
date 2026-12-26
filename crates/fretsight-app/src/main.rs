mod live;
mod render;
mod video;

use std::fs;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::thread;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use clap::{Parser, Subcommand};
use fretsight_audio::{
    AudioInputConfig, AudioRingBuffer, LiveAudioCapture, PitchDetectorConfig, PitchFrame,
    PitchOnsetDetector, WavReplay,
};
use fretsight_fusion::{ActiveNote, FretboardSolver, FusionConfig, HandZone, PitchObservation};
use fretsight_geom::{
    generate_scale_notes, parse_scale_spec, CornerKalmanFilter, GuitarProfile, Homography,
    KalmanConfig, KeypointObservation, RansacConfig, NUM_CANONICAL_KEYPOINTS,
};
use fretsight_vision::{
    HandZoneConfig, HandZoneEstimator, Keypoint2D, PoseDetector, PoseDetectorConfig,
};
use image::{ImageBuffer, Rgb};
use serde::Serialize;

use crate::live::{LiveController, LiveEvent, LiveStatus};
use crate::render::{format_midi_note, ArRenderer, HudTelemetry, TrackingState};
use crate::video::{LiveClipRecorder, VideoDecoder, VideoEncoder};

const FRAME_IN_MAGIC: &[u8; 4] = b"FSLV";
const FRAME_OUT_MAGIC: &[u8; 4] = b"FSOK";

#[derive(Debug, Parser)]
#[command(
    name = "fretsight-app",
    version,
    about = "FretSight real-time multimodal AR guitar fretboard tracker, offline replay & live stream engine"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Run full ONNX pose + RANSAC/Kalman + hand-zone + audio pitch fusion + AR overlay on an MP4 + WAV pair.
    Replay {
        /// Input MP4 video file path.
        #[arg(long)]
        video: PathBuf,
        /// Synced input WAV audio file path.
        #[arg(long)]
        audio: PathBuf,
        /// Guitar physical profile TOML path.
        #[arg(long, default_value = "configs/guitar_profile.toml")]
        profile: PathBuf,
        /// Trained 8-keypoint fretboard pose ONNX model path.
        #[arg(long, default_value = "models/fretboard_pose.onnx")]
        pose_model: PathBuf,
        /// Optional ONNX hand-zone detector path (falls back to built-in fretboard-ROI skin detector if omitted/missing).
        #[arg(long)]
        hand_model: Option<PathBuf>,
        /// Scale specification (e.g. "a-minor-pentatonic", "E blues", "C major").
        #[arg(long, default_value = "a-minor-pentatonic")]
        scale: String,
        /// Output annotated MP4 path (with original audio muxed).
        #[arg(long)]
        out: PathBuf,
        /// Optional JSON per-frame & summary telemetry output path for automated evaluation.
        #[arg(long)]
        metrics_out: Option<PathBuf>,
        /// Optional frame index to save as a lossless PNG preview snapshot.
        #[arg(long)]
        snapshot_frame: Option<usize>,
        /// Optional PNG output path for `--snapshot-frame` (e.g. `assets/overlay_preview.png`).
        #[arg(long)]
        snapshot_out: Option<PathBuf>,
        /// Disable Kalman corner smoothing (ablation mode: raw per-frame RANSAC homography).
        #[arg(long, default_value_t = false)]
        no_kalman: bool,
        /// Disable visual hand-zone prior in fusion solver (ablation mode: audio-only baseline).
        #[arg(long, default_value_t = false)]
        audio_only: bool,
        /// Number of CPU threads for ONNX Runtime inference.
        #[arg(long, default_value_t = 2)]
        threads: usize,
        /// RANSAC reprojection threshold in pixels.
        #[arg(long, default_value_t = 10.0)]
        ransac_thresh_px: f64,
        /// Skip writing output MP4 (fast metrics-only benchmark mode).
        #[arg(long, default_value_t = false)]
        no_video_out: bool,
    },

    /// Real-time streaming engine reading RGB24 frames (and optional PCM audio / hotkey commands)
    /// from stdin and writing rendered RGB24 frames to stdout and/or `.mp4` recordings.
    ///
    /// Zero X11/ALSA dependencies by default; pair with `scripts/run_live.py` for cross-platform
    /// interactive webcam + guitar audio mode, or pass `--live-audio` when compiled with `--features live-audio`.
    Stream {
        /// Frame width in pixels.
        #[arg(long, default_value_t = 1280)]
        width: usize,
        /// Frame height in pixels.
        #[arg(long, default_value_t = 720)]
        height: usize,
        /// Nominal stream FPS (used for Kalman dt and MP4 recording framerate).
        #[arg(long, default_value_t = 30.0)]
        fps: f64,
        /// Audio sample rate in Hz (for inline PCM f32 frames or live hardware audio).
        #[arg(long, default_value_t = 48_000)]
        sample_rate: u32,
        /// Guitar physical profile TOML path.
        #[arg(long, default_value = "configs/guitar_profile.toml")]
        profile: PathBuf,
        /// Trained 8-keypoint fretboard pose ONNX model path.
        #[arg(long, default_value = "models/fretboard_pose.onnx")]
        pose_model: PathBuf,
        /// Optional ONNX hand-zone detector path.
        #[arg(long)]
        hand_model: Option<PathBuf>,
        /// Initial scale specification (e.g. "a-minor-pentatonic").
        #[arg(long, default_value = "a-minor-pentatonic")]
        scale: String,
        /// Use framed binary live protocol (`FSLV`/`FSOK`) with inline PCM f32 audio + hotkey commands.
        #[arg(long, default_value_t = false)]
        framed: bool,
        /// Optional synced WAV audio path for raw stdin pipe mode.
        #[arg(long)]
        audio: Option<PathBuf>,
        /// Capture live hardware audio via `cpal` (requires `--features live-audio`).
        #[arg(long, default_value_t = false)]
        live_audio: bool,
        /// Directory where live `Space`-triggered `.mp4` demo takes are saved.
        #[arg(long, default_value = "recordings")]
        record_dir: PathBuf,
        /// Immediately start recording all streamed frames to this `.mp4` path.
        #[arg(long)]
        record_out: Option<PathBuf>,
        /// Suppress writing rendered RGB24 frames to stdout (useful when only recording `.mp4`).
        #[arg(long, default_value_t = false)]
        no_stdout: bool,
        /// Number of CPU threads for ONNX Runtime inference.
        #[arg(long, default_value_t = 2)]
        threads: usize,
        /// RANSAC reprojection threshold in pixels.
        #[arg(long, default_value_t = 10.0)]
        ransac_thresh_px: f64,
        /// Start with Kalman smoother disabled.
        #[arg(long, default_value_t = false)]
        no_kalman: bool,
        /// Start in Audio-Only mode (hand-zone prior disabled).
        #[arg(long, default_value_t = false)]
        audio_only: bool,
    },
}

#[derive(Debug, Serialize)]
struct FrameTelemetry {
    frame_idx: usize,
    timestamp_sec: f64,
    tracked: bool,
    coasting: bool,
    num_inliers: usize,
    reproj_err_px: Option<f64>,
    raw_corners: Option<[(f64, f64); 4]>,
    smoothed_corners: Option<[(f64, f64); 4]>,
    keypoints: Vec<Keypoint2D>,
    hand_zone: Option<HandZone>,
    audio_midi: Option<u8>,
    audio_freq_hz: Option<f32>,
    audio_confidence: f32,
    audio_is_onset: bool,
    active_note: Option<ActiveNote>,
    infer_ms: f64,
    hand_ms: f64,
    audio_ms: f64,
    render_ms: f64,
}

#[derive(Debug, Serialize)]
struct ReplayMetricsReport {
    video: String,
    audio: String,
    profile: String,
    scale: String,
    width: usize,
    height: usize,
    video_fps: f64,
    total_frames: usize,
    tracked_frames: usize,
    coasted_frames: usize,
    tracking_rate: f64,
    kalman_enabled: bool,
    audio_only: bool,
    uses_hand_onnx: bool,
    mean_inlier_reproj_px: Option<f64>,
    avg_infer_ms: f64,
    avg_hand_ms: f64,
    avg_audio_ms: f64,
    avg_render_ms: f64,
    avg_frame_compute_ms: f64,
    pipeline_fps: f64,
    frames: Vec<FrameTelemetry>,
}

fn select_best_pitch_frame(frames: &[PitchFrame]) -> Option<PitchFrame> {
    // Prefer voiced frames with highest clarity; break ties toward newer frames in the video slice.
    let mut best: Option<PitchFrame> = None;
    for &f in frames {
        if f.nearest_midi.is_some() && f.freq_hz.is_some() {
            match best {
                None => best = Some(f),
                Some(prev) => {
                    if f.confidence >= prev.confidence - 0.03 {
                        best = Some(f);
                    }
                }
            }
        }
    }
    best
}

#[inline]
fn fill_keypoint_observations(
    kps: &[Keypoint2D; NUM_CANONICAL_KEYPOINTS],
    out: &mut [KeypointObservation; NUM_CANONICAL_KEYPOINTS],
) {
    for (index, kp) in kps.iter().enumerate() {
        out[index] = KeypointObservation {
            index,
            x: kp.x,
            y: kp.y,
            confidence: kp.confidence,
        };
    }
}

fn save_rgb_png(
    path: &Path,
    rgb: &[u8],
    width: usize,
    height: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let img: ImageBuffer<Rgb<u8>, Vec<u8>> =
        ImageBuffer::from_raw(width as u32, height as u32, rgb.to_vec())
            .ok_or("failed to build RGB PNG buffer")?;
    img.save(path)?;
    Ok(())
}

fn default_kalman_filter() -> CornerKalmanFilter {
    CornerKalmanFilter::new(KalmanConfig {
        process_noise_accel: 6500.0,
        measurement_noise_var: 12.0,
        initial_velocity_var: 400.0,
        coast_velocity_damping: 0.92,
        max_coast_frames: 15,
    })
}

fn run_replay(
    video: PathBuf,
    audio: PathBuf,
    profile_path: PathBuf,
    pose_model: PathBuf,
    hand_model: Option<PathBuf>,
    scale_spec: String,
    out: PathBuf,
    metrics_out: Option<PathBuf>,
    snapshot_frame: Option<usize>,
    snapshot_out: Option<PathBuf>,
    no_kalman: bool,
    audio_only: bool,
    threads: usize,
    ransac_thresh_px: f64,
    no_video_out: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let profile = GuitarProfile::from_toml_file(&profile_path)?;
    let (scale_root, scale_kind) = parse_scale_spec(&scale_spec)?;
    let scale_notes = generate_scale_notes(&profile, scale_root, scale_kind);
    let scale_label = format!("{} {}", scale_root.name(), scale_kind.display_name());

    let mut decoder = VideoDecoder::open(&video)?;
    let meta = decoder.meta();
    let dt = 1.0 / meta.fps.max(1.0);
    let frame_bytes = meta.width * meta.height * 3;

    let mut encoder = if !no_video_out {
        Some(VideoEncoder::open(
            &out,
            meta.width,
            meta.height,
            meta.fps,
            Some(audio.as_path()),
        )?)
    } else {
        None
    };

    let mut pose_detector = PoseDetector::from_file(
        &pose_model,
        PoseDetectorConfig {
            intra_threads: threads,
            ..PoseDetectorConfig::default()
        },
    )?;

    let mut hand_estimator = HandZoneEstimator::from_optional_onnx(
        hand_model.as_deref(),
        HandZoneConfig {
            intra_threads: 1,
            ..HandZoneConfig::default()
        },
    )?;

    let mut wav = WavReplay::from_file(&audio)?;
    let sample_rate = wav.sample_rate();
    let (mut audio_prod, mut audio_cons) = AudioRingBuffer::new(16_384);
    let mut pitch_detector = PitchOnsetDetector::new(PitchDetectorConfig {
        sample_rate,
        ..PitchDetectorConfig::default()
    });

    let mut kalman = default_kalman_filter();
    let ransac_cfg = RansacConfig {
        reprojection_threshold_px: ransac_thresh_px,
        min_inliers: 4,
        min_confidence: 0.25,
        ..RansacConfig::default()
    };
    let mut solver = FretboardSolver::new(profile.clone(), FusionConfig::default());
    let mut renderer = ArRenderer::new();

    // Background decoder prefetch channel with buffer recycling (zero per-frame Vec allocations).
    let (filled_tx, filled_rx) = mpsc::sync_channel::<Result<Vec<u8>, String>>(2);
    let (recycle_tx, recycle_rx) = mpsc::sync_channel::<Vec<u8>>(3);
    for _ in 0..3 {
        let _ = recycle_tx.send(vec![0u8; frame_bytes]);
    }

    let decode_handle = thread::spawn(move || -> Result<(), String> {
        while let Ok(mut buf) = recycle_rx.recv() {
            match decoder.read_frame(&mut buf) {
                Ok(true) => {
                    if filled_tx.send(Ok(buf)).is_err() {
                        break;
                    }
                }
                Ok(false) => break,
                Err(e) => {
                    let _ = filled_tx.send(Err(e.to_string()));
                    break;
                }
            }
        }
        decoder.finish().map_err(|e| e.to_string())
    });

    let mut frame_idx = 0usize;
    let mut audio_samples_fed = 0usize;

    let mut tracked_frames = 0usize;
    let mut coasted_frames = 0usize;
    let mut sum_reproj = 0.0_f64;
    let mut count_reproj = 0usize;
    let mut sum_infer_ms = 0.0_f64;
    let mut sum_hand_ms = 0.0_f64;
    let mut sum_audio_ms = 0.0_f64;
    let mut sum_render_ms = 0.0_f64;
    let mut sum_compute_ms = 0.0_f64;

    // Reusable per-frame scratch buffers (zero heap allocations in the hot loop).
    let mut pitch_frames: Vec<PitchFrame> = Vec::with_capacity(64);
    let mut obs_buf = [KeypointObservation {
        index: 0,
        x: 0.0,
        y: 0.0,
        confidence: 0.0,
    }; NUM_CANONICAL_KEYPOINTS];

    // Brief visual hold (2 frames ~66ms) to prevent active-note highlight flicker between hops.
    let mut held_visual_note: Option<ActiveNote> = None;
    let mut visual_hold_remaining = 0usize;
    let mut ema_fps = meta.fps;

    let mut telemetry_frames = Vec::with_capacity(meta.nb_frames.unwrap_or(256));

    for frame_res in filled_rx {
        let mut frame_buf = frame_res.map_err(|e| format!("video decode error: {e}"))?;
        let timestamp_sec = frame_idx as f64 / meta.fps;
        let t_frame = Instant::now();

        // 1 + 4 (Pipelined): Run Pose ONNX inference AND synced Audio DSP concurrently!
        // Audio pitch/onset for frame N has zero dependency on frame N's pose inference.
        let target_samples =
            (((frame_idx + 1) as f64 / meta.fps) * sample_rate as f64).round() as usize;
        let to_feed = target_samples.saturating_sub(audio_samples_fed);
        pitch_frames.clear();

        let (pose_out, (fed_now, audio_ms)) = thread::scope(|s| {
            let audio_job = s.spawn(|| {
                let t_aud = Instant::now();
                let mut fed = 0usize;
                let mut remaining_feed = to_feed;
                while remaining_feed > 0 && wav.remaining() > 0 {
                    let chunk = remaining_feed.min(4096);
                    let pushed = wav.feed_ring_buffer(&mut audio_prod, chunk);
                    if pushed == 0 {
                        break;
                    }
                    fed += pushed;
                    remaining_feed = remaining_feed.saturating_sub(pushed);
                    pitch_detector.process_ring_buffer_into(&mut audio_cons, &mut pitch_frames);
                }
                (fed, t_aud.elapsed().as_secs_f64() * 1000.0)
            });

            let t_inf = Instant::now();
            let kps_res = pose_detector.detect(&frame_buf, meta.width, meta.height);
            let infer_ms = t_inf.elapsed().as_secs_f64() * 1000.0;

            let aud_res = audio_job.join().expect("audio scope thread panicked");
            ((kps_res, infer_ms), aud_res)
        });

        let (kps_res, infer_ms) = pose_out;
        let kps = kps_res?;
        audio_samples_fed += fed_now;

        let best_pitch = select_best_pitch_frame(&pitch_frames);
        let any_onset = pitch_frames.iter().any(|p| p.is_onset);

        // 2. RANSAC planar homography + Kalman corner smoother
        fill_keypoint_observations(&kps, &mut obs_buf);
        let fit = Homography::fit_from_keypoints(&profile, &obs_buf, ransac_cfg).ok();
        let raw_corners = fit.as_ref().map(|f| f.homography.project_ref_corners());
        let num_inliers = fit.as_ref().map_or(0, |f| f.inlier_indices.len());
        let reproj_err_px = fit.as_ref().map(|f| f.mean_reproj_error_px);

        let (active_homography, smoothed_corners, coasting) = if no_kalman {
            match fit {
                Some(ref f) => (Some(f.homography), raw_corners, false),
                None => (None, None, false),
            }
        } else {
            let noise_scale = fit
                .as_ref()
                .map(|f| (1.0 + 0.15 * f.mean_reproj_error_px).clamp(0.8, 4.0))
                .unwrap_or(1.0);
            let sm = kalman.step_with_noise_scale(raw_corners.as_ref(), dt, noise_scale);
            let is_coast = raw_corners.is_none() && sm.is_some();
            let hom = sm.and_then(|c| Homography::from_ref_corners(&c).ok());
            (hom, sm, is_coast)
        };

        let tracked = active_homography.is_some();
        if tracked {
            tracked_frames += 1;
        }
        if coasting {
            coasted_frames += 1;
        }
        if let Some(err) = reproj_err_px {
            sum_reproj += err;
            count_reproj += 1;
        }

        // 3. Hand-zone estimation via H^-1 / rectified canonical fretboard ROI
        let t_hand = Instant::now();
        let hand_zone = if let Some(ref hom) = active_homography {
            hand_estimator.estimate(&frame_buf, meta.width, meta.height, &profile, hom)?
        } else {
            None
        };
        let hand_ms = t_hand.elapsed().as_secs_f64() * 1000.0;

        // 5. Multimodal fretboard sensor fusion solver -> active (string, fret)
        let solver_hand = if audio_only { None } else { hand_zone };
        let active_note = best_pitch.and_then(|pf| {
            let midi = pf.nearest_midi?;
            let obs = PitchObservation {
                midi_pitch: midi,
                cents_bend: pf.cents_offset,
                confidence: pf.confidence,
                is_onset: any_onset || pf.is_onset,
            };
            solver.solve_step(obs, solver_hand)
        });

        if let Some(note) = active_note {
            held_visual_note = Some(note);
            visual_hold_remaining = 2;
        } else if visual_hold_remaining > 0 {
            visual_hold_remaining -= 1;
        } else {
            held_visual_note = None;
        }

        let compute_before_render = t_frame.elapsed().as_secs_f64() * 1000.0;
        let inst_fps = 1000.0 / (compute_before_render + 0.8).max(0.1);
        ema_fps = if frame_idx == 0 {
            inst_fps
        } else {
            0.85 * ema_fps + 0.15 * inst_fps
        };

        // 6. Fast LUT-accelerated AR overlay + HUD render (zero allocations)
        let t_ren = Instant::now();
        let hud = HudTelemetry {
            fps: ema_fps,
            infer_ms,
            audio_ms,
            reproj_px: reproj_err_px,
            scale_label: scale_label.clone(),
            detected_note: held_visual_note.map(|n| {
                format!(
                    "{} S{}:F{}",
                    format_midi_note(n.midi_pitch),
                    6 - n.string,
                    n.fret
                )
            }),
            hand_zone: solver_hand,
            tracking_state: if !tracked {
                TrackingState::Searching
            } else if coasting {
                TrackingState::Coasting
            } else {
                TrackingState::Locked
            },
            mode_tag: None,
            recording: false,
        };

        renderer.render(
            &mut frame_buf,
            meta.width,
            meta.height,
            &profile,
            active_homography.as_ref(),
            &scale_notes,
            held_visual_note,
            solver_hand,
            timestamp_sec,
            &hud,
        );
        let render_ms = t_ren.elapsed().as_secs_f64() * 1000.0;
        let frame_compute_ms = t_frame.elapsed().as_secs_f64() * 1000.0;

        // Optional lossless PNG snapshot for visual inspection.
        if let (Some(target_f), Some(ref snap_path)) = (snapshot_frame, snapshot_out.as_ref()) {
            if frame_idx == target_f {
                save_rgb_png(snap_path, &frame_buf, meta.width, meta.height)?;
            }
        }

        // 7. Pipe annotated RGB24 frame to ffmpeg encoder
        if let Some(ref mut enc) = encoder {
            enc.write_frame(&frame_buf)?;
        }

        // Recycle frame buffer back to decoder thread.
        let _ = recycle_tx.send(frame_buf);

        sum_infer_ms += infer_ms;
        sum_hand_ms += hand_ms;
        sum_audio_ms += audio_ms;
        sum_render_ms += render_ms;
        sum_compute_ms += frame_compute_ms;

        telemetry_frames.push(FrameTelemetry {
            frame_idx,
            timestamp_sec,
            tracked,
            coasting,
            num_inliers,
            reproj_err_px,
            raw_corners,
            smoothed_corners,
            keypoints: kps.to_vec(),
            hand_zone,
            audio_midi: best_pitch.and_then(|p| p.nearest_midi),
            audio_freq_hz: best_pitch.and_then(|p| p.freq_hz),
            audio_confidence: best_pitch.map_or(0.0, |p| p.confidence),
            audio_is_onset: any_onset,
            active_note,
            infer_ms,
            hand_ms,
            audio_ms,
            render_ms,
        });

        frame_idx += 1;
    }

    drop(recycle_tx);
    decode_handle
        .join()
        .map_err(|_| "decoder thread panicked")?
        .map_err(|e| format!("decoder finish error: {e}"))?;

    if let Some(enc) = encoder {
        enc.finish()?;
    }

    let n = frame_idx.max(1) as f64;
    let avg_compute = sum_compute_ms / n;
    let pipeline_fps = 1000.0 / avg_compute.max(1e-6);

    let report = ReplayMetricsReport {
        video: video.display().to_string(),
        audio: audio.display().to_string(),
        profile: profile.name.clone(),
        scale: scale_label,
        width: meta.width,
        height: meta.height,
        video_fps: meta.fps,
        total_frames: frame_idx,
        tracked_frames,
        coasted_frames,
        tracking_rate: tracked_frames as f64 / n,
        kalman_enabled: !no_kalman,
        audio_only,
        uses_hand_onnx: hand_estimator.uses_onnx(),
        mean_inlier_reproj_px: if count_reproj > 0 {
            Some(sum_reproj / count_reproj as f64)
        } else {
            None
        },
        avg_infer_ms: sum_infer_ms / n,
        avg_hand_ms: sum_hand_ms / n,
        avg_audio_ms: sum_audio_ms / n,
        avg_render_ms: sum_render_ms / n,
        avg_frame_compute_ms: avg_compute,
        pipeline_fps,
        frames: telemetry_frames,
    };

    if let Some(ref mpath) = metrics_out {
        if let Some(parent) = mpath.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        fs::write(mpath, serde_json::to_string_pretty(&report)?)?;
    }

    println!(
        "[fretsight-app] Processed {} frames ({}x{} @ {:.1}fps) | tracked={:.1}% (coasted={}) | \
         infer={:.2}ms hand={:.2}ms audio={:.2}ms render={:.2}ms | total={:.2}ms ({:.1} FPS)",
        report.total_frames,
        report.width,
        report.height,
        report.video_fps,
        report.tracking_rate * 100.0,
        report.coasted_frames,
        report.avg_infer_ms,
        report.avg_hand_ms,
        report.avg_audio_ms,
        report.avg_render_ms,
        report.avg_frame_compute_ms,
        report.pipeline_fps,
    );

    Ok(())
}

/// Read an exact byte slice from `reader`, returning `Ok(false)` on clean EOF at byte 0.
fn read_exact_or_eof<R: Read>(reader: &mut R, buf: &mut [u8]) -> io::Result<bool> {
    let mut total = 0usize;
    while total < buf.len() {
        let n = reader.read(&mut buf[total..])?;
        if n == 0 {
            if total == 0 {
                return Ok(false);
            }
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!("truncated stream read: got {total}/{} bytes", buf.len()),
            ));
        }
        total += n;
    }
    Ok(true)
}

#[allow(clippy::too_many_arguments)]
fn run_stream(
    width: usize,
    height: usize,
    fps: f64,
    mut sample_rate: u32,
    profile_path: PathBuf,
    pose_model: PathBuf,
    hand_model: Option<PathBuf>,
    scale_spec: String,
    framed: bool,
    audio_wav: Option<PathBuf>,
    live_audio: bool,
    record_dir: PathBuf,
    record_out: Option<PathBuf>,
    no_stdout: bool,
    threads: usize,
    ransac_thresh_px: f64,
    no_kalman: bool,
    audio_only: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let profile = GuitarProfile::from_toml_file(&profile_path)?;
    let (scale_root, scale_kind) = parse_scale_spec(&scale_spec)?;
    let mut ctrl = LiveController::new(profile.clone(), scale_root, scale_kind);
    ctrl.set_kalman_enabled(!no_kalman);
    ctrl.set_fusion_enabled(!audio_only);

    let mut pose_detector = PoseDetector::from_file(
        &pose_model,
        PoseDetectorConfig {
            intra_threads: threads,
            ..PoseDetectorConfig::default()
        },
    )?;
    let mut hand_estimator = HandZoneEstimator::from_optional_onnx(
        hand_model.as_deref(),
        HandZoneConfig {
            intra_threads: 1,
            ..HandZoneConfig::default()
        },
    )?;

    // Optional audio sources: live cpal capture (`--live-audio`), synced WAV (`--audio`), or inline framed PCM.
    let mut live_capture_handle: Option<LiveAudioCapture> = None;
    let mut live_audio_cons = None;
    if live_audio {
        let (cap, cons) = LiveAudioCapture::start(AudioInputConfig {
            sample_rate,
            ring_capacity: 16_384,
        })?;
        #[cfg(feature = "live-audio")]
        {
            sample_rate = cap.sample_rate();
        }
        live_capture_handle = Some(cap);
        live_audio_cons = Some(cons);
    }

    let mut wav_opt = if let Some(ref wav_path) = audio_wav {
        let w = WavReplay::from_file(wav_path)?;
        sample_rate = w.sample_rate();
        Some(w)
    } else {
        None
    };

    let (mut wav_prod, mut wav_cons) = AudioRingBuffer::new(16_384);
    let mut pitch_detector = PitchOnsetDetector::new(PitchDetectorConfig {
        sample_rate,
        ..PitchDetectorConfig::default()
    });

    let mut kalman = default_kalman_filter();
    let ransac_cfg = RansacConfig {
        reprojection_threshold_px: ransac_thresh_px,
        min_inliers: 4,
        min_confidence: 0.25,
        ..RansacConfig::default()
    };
    let mut solver = FretboardSolver::new(profile.clone(), FusionConfig::default());
    let mut renderer = ArRenderer::new();

    let dt = 1.0 / fps.max(1.0);
    let frame_bytes = width * height * 3;
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = BufReader::with_capacity(frame_bytes.max(1024 * 1024), stdin.lock());
    let mut writer = BufWriter::with_capacity(frame_bytes.max(1024 * 1024), stdout.lock());

    let mut frame_buf = vec![0u8; frame_bytes];
    let mut audio_raw_bytes: Vec<u8> = Vec::with_capacity(8192 * 4);
    let mut audio_f32_buf: Vec<f32> = Vec::with_capacity(8192);
    let mut cmd_bytes: Vec<u8> = Vec::with_capacity(128);
    let mut pitch_frames: Vec<PitchFrame> = Vec::with_capacity(64);
    let mut obs_buf = [KeypointObservation {
        index: 0,
        x: 0.0,
        y: 0.0,
        confidence: 0.0,
    }; NUM_CANONICAL_KEYPOINTS];

    let mut recorder: Option<LiveClipRecorder> = if let Some(ref rec_path) = record_out {
        Some(LiveClipRecorder::start(rec_path, width, height, fps, sample_rate)?)
    } else {
        None
    };

    let mut frame_idx = 0usize;
    let mut wav_samples_fed = 0usize;
    let mut held_visual_note: Option<ActiveNote> = None;
    let mut visual_hold_remaining = 0usize;
    let mut ema_fps = fps;
    let run_stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);

    loop {
        audio_f32_buf.clear();

        if framed {
            let mut hdr = [0u8; 16];
            if !read_exact_or_eof(&mut reader, &mut hdr)? {
                break;
            }
            if &hdr[0..4] != FRAME_IN_MAGIC {
                return Err(format!(
                    "invalid framed stream magic: expected {:?}, got {:?}",
                    FRAME_IN_MAGIC,
                    &hdr[0..4]
                )
                .into());
            }
            let rgb_len = u32::from_le_bytes(hdr[4..8].try_into().unwrap()) as usize;
            let audio_count = u32::from_le_bytes(hdr[8..12].try_into().unwrap()) as usize;
            let cmd_len = u32::from_le_bytes(hdr[12..16].try_into().unwrap()) as usize;

            if rgb_len != frame_bytes {
                return Err(format!(
                    "framed RGB length mismatch: expected {frame_bytes} ({width}x{height}x3), got {rgb_len}"
                )
                .into());
            }
            reader.read_exact(&mut frame_buf)?;

            if audio_count > 0 {
                let nbytes = audio_count * 4;
                audio_raw_bytes.resize(nbytes, 0);
                reader.read_exact(&mut audio_raw_bytes)?;
                audio_f32_buf.reserve(audio_count);
                for chunk in audio_raw_bytes.chunks_exact(4) {
                    audio_f32_buf.push(f32::from_le_bytes(chunk.try_into().unwrap()));
                }
            }

            if cmd_len > 0 {
                cmd_bytes.resize(cmd_len, 0);
                reader.read_exact(&mut cmd_bytes)?;
                if let Ok(cmd_str) = std::str::from_utf8(&cmd_bytes) {
                    for ev in ctrl.apply_key_sequence(cmd_str) {
                        match ev {
                            LiveEvent::KalmanToggled(true) => kalman.reset(),
                            LiveEvent::RecordingStarted { take } => {
                                if recorder.is_none() {
                                    let out_mp4 = record_dir.join(format!(
                                        "fretsight_live_{run_stamp}_take{take:02}.mp4"
                                    ));
                                    match LiveClipRecorder::start(
                                        &out_mp4,
                                        width,
                                        height,
                                        fps,
                                        sample_rate,
                                    ) {
                                        Ok(rec) => {
                                            eprintln!("[fretsight-live] REC START -> {}", out_mp4.display());
                                            recorder = Some(rec);
                                        }
                                        Err(e) => {
                                            eprintln!("[fretsight-live] failed to start recording: {e}");
                                        }
                                    }
                                }
                            }
                            LiveEvent::RecordingStopped { take } => {
                                if let Some(rec) = recorder.take() {
                                    match rec.finish() {
                                        Ok(saved) => {
                                            eprintln!(
                                                "[fretsight-live] REC SAVED (take {take}) -> {}",
                                                saved.display()
                                            );
                                        }
                                        Err(e) => {
                                            eprintln!("[fretsight-live] failed to finalize recording: {e}");
                                        }
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
        } else if !read_exact_or_eof(&mut reader, &mut frame_buf)? {
            break;
        }

        let timestamp_sec = frame_idx as f64 / fps.max(1.0);
        let t_frame = Instant::now();

        // 1 + 4. Pose ONNX inference + Audio pitch/onset processing.
        pitch_frames.clear();
        let t_inf = Instant::now();
        let kps = pose_detector.detect(&frame_buf, width, height)?;
        let infer_ms = t_inf.elapsed().as_secs_f64() * 1000.0;

        let t_aud = Instant::now();
        if !audio_f32_buf.is_empty() {
            pitch_detector.process_samples(&audio_f32_buf, &mut pitch_frames);
        } else if let Some(ref mut cons) = live_audio_cons {
            // Drain live hardware ring buffer and also keep samples if recording.
            let mut tmp = [0.0_f32; 512];
            loop {
                let n = cons.pop_slice(&mut tmp);
                if n == 0 {
                    break;
                }
                pitch_detector.process_samples(&tmp[..n], &mut pitch_frames);
                if recorder.is_some() {
                    audio_f32_buf.extend_from_slice(&tmp[..n]);
                }
            }
        } else if let Some(ref mut wav) = wav_opt {
            let target_samples =
                (((frame_idx + 1) as f64 / fps.max(1.0)) * sample_rate as f64).round() as usize;
            let mut remaining = target_samples.saturating_sub(wav_samples_fed);
            while remaining > 0 && wav.remaining() > 0 {
                let chunk = remaining.min(4096);
                let pushed = wav.feed_ring_buffer(&mut wav_prod, chunk);
                if pushed == 0 {
                    break;
                }
                wav_samples_fed += pushed;
                remaining = remaining.saturating_sub(pushed);
                pitch_detector.process_ring_buffer_into(&mut wav_cons, &mut pitch_frames);
            }
        }
        let audio_ms = t_aud.elapsed().as_secs_f64() * 1000.0;
        let best_pitch = select_best_pitch_frame(&pitch_frames);
        let any_onset = pitch_frames.iter().any(|p| p.is_onset);

        // 2. RANSAC planar homography + live-toggleable Kalman corner smoother.
        fill_keypoint_observations(&kps, &mut obs_buf);
        let fit = Homography::fit_from_keypoints(ctrl.profile(), &obs_buf, ransac_cfg).ok();
        let raw_corners = fit.as_ref().map(|f| f.homography.project_ref_corners());
        let reproj_err_px = fit.as_ref().map(|f| f.mean_reproj_error_px);

        let (active_homography, coasting) = if !ctrl.kalman_enabled() {
            match fit {
                Some(ref f) => (Some(f.homography), false),
                None => (None, false),
            }
        } else {
            let noise_scale = fit
                .as_ref()
                .map(|f| (1.0 + 0.15 * f.mean_reproj_error_px).clamp(0.8, 4.0))
                .unwrap_or(1.0);
            let sm = kalman.step_with_noise_scale(raw_corners.as_ref(), dt, noise_scale);
            let is_coast = raw_corners.is_none() && sm.is_some();
            let hom = sm.and_then(|c| Homography::from_ref_corners(&c).ok());
            (hom, is_coast)
        };
        let tracked = active_homography.is_some();

        // 3. Hand-zone estimation.
        let t_hand = Instant::now();
        let hand_zone = if let Some(ref hom) = active_homography {
            hand_estimator.estimate(&frame_buf, width, height, ctrl.profile(), hom)?
        } else {
            None
        };
        let hand_ms = t_hand.elapsed().as_secs_f64() * 1000.0;

        // 5. Sensor fusion (live-toggleable Audio-Visual Fusion vs. Audio-Only).
        let solver_hand = if ctrl.fusion_enabled() {
            hand_zone
        } else {
            None
        };
        let active_note = best_pitch.and_then(|pf| {
            let midi = pf.nearest_midi?;
            let obs = PitchObservation {
                midi_pitch: midi,
                cents_bend: pf.cents_offset,
                confidence: pf.confidence,
                is_onset: any_onset || pf.is_onset,
            };
            solver.solve_step(obs, solver_hand)
        });

        if let Some(note) = active_note {
            held_visual_note = Some(note);
            visual_hold_remaining = 2;
        } else if visual_hold_remaining > 0 {
            visual_hold_remaining -= 1;
        } else {
            held_visual_note = None;
        }

        let compute_before_render = t_frame.elapsed().as_secs_f64() * 1000.0;
        let inst_fps = 1000.0 / (compute_before_render + 0.8).max(0.1);
        ema_fps = if frame_idx == 0 {
            inst_fps
        } else {
            0.85 * ema_fps + 0.15 * inst_fps
        };

        let detected_note_str = held_visual_note.map(|n| {
            format!(
                "{} S{}:F{}",
                format_midi_note(n.midi_pitch),
                6 - n.string,
                n.fret
            )
        });

        // 6. Fast AR overlay render.
        let t_ren = Instant::now();
        let hud = HudTelemetry {
            fps: ema_fps,
            infer_ms,
            audio_ms,
            reproj_px: reproj_err_px,
            scale_label: ctrl.scale_label().to_string(),
            detected_note: detected_note_str.clone(),
            hand_zone: solver_hand,
            tracking_state: if !tracked {
                TrackingState::Searching
            } else if coasting {
                TrackingState::Coasting
            } else {
                TrackingState::Locked
            },
            mode_tag: ctrl.mode_tag(),
            recording: ctrl.is_recording() || recorder.is_some(),
        };

        renderer.render(
            &mut frame_buf,
            width,
            height,
            ctrl.profile(),
            active_homography.as_ref(),
            ctrl.scale_notes(),
            held_visual_note,
            solver_hand,
            timestamp_sec,
            &hud,
        );
        let render_ms = t_ren.elapsed().as_secs_f64() * 1000.0;

        // 7. Optional live MP4 demo recording.
        if let Some(ref mut rec) = recorder {
            rec.push_frame(&frame_buf, &audio_f32_buf)?;
        }

        // 8. Output rendered frame (and status JSON in framed mode).
        if !no_stdout {
            if framed {
                let status = LiveStatus {
                    frame_idx,
                    fps: ema_fps,
                    infer_ms,
                    hand_ms,
                    audio_ms,
                    render_ms,
                    tracked,
                    coasting,
                    reproj_px: reproj_err_px,
                    scale_preset: ctrl.scale_preset_number(),
                    root: ctrl.root().name(),
                    scale: ctrl.scale_kind().display_name(),
                    scale_label: ctrl.scale_label().to_string(),
                    kalman_enabled: ctrl.kalman_enabled(),
                    fusion_enabled: ctrl.fusion_enabled(),
                    recording: ctrl.is_recording() || recorder.is_some(),
                    recording_take: ctrl.recording_take(),
                    active_note: detected_note_str,
                };
                let status_json = serde_json::to_vec(&status)?;
                writer.write_all(FRAME_OUT_MAGIC)?;
                writer.write_all(&(frame_buf.len() as u32).to_le_bytes())?;
                writer.write_all(&(status_json.len() as u32).to_le_bytes())?;
                writer.write_all(&frame_buf)?;
                writer.write_all(&status_json)?;
                writer.flush()?;
            } else {
                writer.write_all(&frame_buf)?;
                writer.flush()?;
            }
        }

        frame_idx += 1;
    }

    drop(live_capture_handle);
    if let Some(rec) = recorder.take() {
        let saved = rec.finish()?;
        eprintln!("[fretsight-live] Finalized recording -> {}", saved.display());
    }

    Ok(())
}

fn main() {
    let cli = Cli::parse();
    let res = match cli.command {
        Commands::Replay {
            video,
            audio,
            profile,
            pose_model,
            hand_model,
            scale,
            out,
            metrics_out,
            snapshot_frame,
            snapshot_out,
            no_kalman,
            audio_only,
            threads,
            ransac_thresh_px,
            no_video_out,
        } => run_replay(
            video,
            audio,
            profile,
            pose_model,
            hand_model,
            scale,
            out,
            metrics_out,
            snapshot_frame,
            snapshot_out,
            no_kalman,
            audio_only,
            threads,
            ransac_thresh_px,
            no_video_out,
        ),
        Commands::Stream {
            width,
            height,
            fps,
            sample_rate,
            profile,
            pose_model,
            hand_model,
            scale,
            framed,
            audio,
            live_audio,
            record_dir,
            record_out,
            no_stdout,
            threads,
            ransac_thresh_px,
            no_kalman,
            audio_only,
        } => run_stream(
            width,
            height,
            fps,
            sample_rate,
            profile,
            pose_model,
            hand_model,
            scale,
            framed,
            audio,
            live_audio,
            record_dir,
            record_out,
            no_stdout,
            threads,
            ransac_thresh_px,
            no_kalman,
            audio_only,
        ),
    };

    if let Err(err) = res {
        eprintln!("error: {err}");
        std::process::exit(1);
    }
}
