mod render;
mod video;

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use clap::{Parser, Subcommand};
use fretsight_audio::{AudioRingBuffer, PitchDetectorConfig, PitchFrame, PitchOnsetDetector, WavReplay};
use fretsight_fusion::{ActiveNote, FretboardSolver, FusionConfig, HandZone, PitchObservation};
use fretsight_geom::{
    generate_scale_notes, parse_scale_spec, CornerKalmanFilter, GuitarProfile, Homography,
    KalmanConfig, RansacConfig,
};
use fretsight_vision::{
    keypoints_to_observations, HandZoneConfig, HandZoneEstimator, Keypoint2D, PoseDetector,
    PoseDetectorConfig,
};
use image::{ImageBuffer, Rgb};
use serde::Serialize;

use crate::render::{format_midi_note, render_ar_overlay, HudTelemetry, TrackingState};
use crate::video::{VideoDecoder, VideoEncoder};

#[derive(Debug, Parser)]
#[command(
    name = "fretsight-app",
    version,
    about = "FretSight real-time multimodal AR guitar fretboard tracker & offline replay renderer"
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
        #[arg(long, default_value_t = 4)]
        threads: usize,
        /// RANSAC reprojection threshold in pixels.
        #[arg(long, default_value_t = 10.0)]
        ransac_thresh_px: f64,
        /// Skip writing output MP4 (fast metrics-only benchmark mode).
        #[arg(long, default_value_t = false)]
        no_video_out: bool,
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

fn save_rgb_png(path: &Path, rgb: &[u8], width: usize, height: usize) -> Result<(), Box<dyn std::error::Error>> {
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
            intra_threads: threads.min(2),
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

    let mut kalman = CornerKalmanFilter::new(KalmanConfig {
        process_noise_accel: 6500.0,
        measurement_noise_var: 12.0,
        initial_velocity_var: 400.0,
        coast_velocity_damping: 0.92,
        max_coast_frames: 15,
    });
    let ransac_cfg = RansacConfig {
        reprojection_threshold_px: ransac_thresh_px,
        min_inliers: 4,
        min_confidence: 0.25,
        ..RansacConfig::default()
    };
    let mut solver = FretboardSolver::new(profile.clone(), FusionConfig::default());

    let mut frame_buf = Vec::new();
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

    // Brief visual hold (2 frames ~66ms) to prevent active-note highlight flicker between hops.
    let mut held_visual_note: Option<ActiveNote> = None;
    let mut visual_hold_remaining = 0usize;
    let mut ema_fps = meta.fps;

    let mut telemetry_frames = Vec::with_capacity(meta.nb_frames.unwrap_or(256));

    while decoder.read_frame(&mut frame_buf)? {
        let timestamp_sec = frame_idx as f64 / meta.fps;
        let t_frame = Instant::now();

        // 1. Pose ONNX inference -> 8 keypoints
        let t_inf = Instant::now();
        let kps = pose_detector.detect(&frame_buf, meta.width, meta.height)?;
        let infer_ms = t_inf.elapsed().as_secs_f64() * 1000.0;

        // 2. RANSAC planar homography + Kalman corner smoother
        let obs = keypoints_to_observations(&kps);
        let fit = Homography::fit_from_keypoints(&profile, &obs, ransac_cfg).ok();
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

        // 4. Step audio pitch/onset detector over this video frame's synced audio slice
        let t_aud = Instant::now();
        let target_samples = (((frame_idx + 1) as f64 / meta.fps) * sample_rate as f64).round() as usize;
        let to_feed = target_samples.saturating_sub(audio_samples_fed);
        let mut pitch_frames = Vec::new();
        let mut remaining_feed = to_feed;
        while remaining_feed > 0 && wav.remaining() > 0 {
            let chunk = remaining_feed.min(4096);
            let pushed = wav.feed_ring_buffer(&mut audio_prod, chunk);
            if pushed == 0 {
                break;
            }
            audio_samples_fed += pushed;
            remaining_feed = remaining_feed.saturating_sub(pushed);
            pitch_frames.extend(pitch_detector.process_ring_buffer(&mut audio_cons));
        }
        let best_pitch = select_best_pitch_frame(&pitch_frames);
        let any_onset = pitch_frames.iter().any(|p| p.is_onset);
        let audio_ms = t_aud.elapsed().as_secs_f64() * 1000.0;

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
        let inst_fps = 1000.0 / (compute_before_render + 1.5).max(0.1);
        ema_fps = if frame_idx == 0 {
            inst_fps
        } else {
            0.85 * ema_fps + 0.15 * inst_fps
        };

        // 6. Render crisp AR overlay + HUD onto the RGB frame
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
        };

        render_ar_overlay(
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

    decoder.finish()?;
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
         infer={:.2}ms hand={:.2}ms audio={:.2}ms render={:.2}ms | pipeline={:.1} FPS",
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
        report.pipeline_fps,
    );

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
    };

    if let Err(err) = res {
        eprintln!("error: {err}");
        std::process::exit(1);
    }
}
