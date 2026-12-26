//! `fretsight-geom`: Canonical guitar fretboard geometry, RANSAC planar homography,
//! scale note generation, and constant-velocity Kalman corner smoothing.

pub mod homography;
pub mod kalman;
pub mod profile;
pub mod scale;

pub use homography::{
    uv_to_fret_string, Homography, HomographyError, HomographyFit, KeypointObservation,
    RansacConfig,
};
pub use kalman::{CornerKalmanFilter, KalmanConfig};
pub use profile::{GuitarProfile, ProfileError, NUM_CANONICAL_KEYPOINTS, NUM_STRINGS};
pub use scale::{generate_scale_notes, parse_scale_spec, PitchClass, ScaleError, ScaleKind, ScaleNote};

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::Matrix3;
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};
    use std::path::Path;

    /// Build a realistic 720p camera perspective homography mapping canonical `(u, v)` to image pixels.
    fn synthetic_perspective_homography() -> Homography {
        // Simulated tilted 720p webcam view of a guitar neck with genuine projective foreshortening.
        let src = [(0.0, 0.0), (0.0, 1.0), (1.0, 1.0), (1.0, 0.0)];
        let dst = [
            (185.0, 390.0), // Nut, Low-E
            (205.0, 462.0), // Nut, High-E
            (1020.0, 295.0), // Fret 17, High-E (wider near body + perspective tilt)
            (985.0, 195.0),  // Fret 17, Low-E
        ];
        Homography::solve_dlt(&src, &dst).expect("valid synthetic homography")
    }

    #[test]
    fn test_load_epiphone_profile_toml() {
        let manifest_dir = env!("CARGO_MANIFEST_DIR");
        let path = Path::new(manifest_dir).join("../../configs/guitar_profile.toml");
        let profile = GuitarProfile::from_toml_file(&path).expect("load guitar_profile.toml");

        assert_eq!(profile.name, "Epiphone Les Paul Junior (Ebony)");
        assert!((profile.scale_length_mm - 628.65).abs() < 1e-9);
        assert_eq!(profile.num_frets, 22);
        assert_eq!(profile.ref_fret, 17);
        assert_eq!(profile.tuning_midi, [40, 45, 50, 55, 59, 64]);
        assert!((profile.string_margin_ratio - 0.08).abs() < 1e-9);
        assert_eq!(profile.inlay_frets, vec![3, 5, 7, 9, 12, 15, 17, 19, 21]);
        assert_eq!(profile.double_inlay_frets, vec![12]);
        assert_eq!(profile.fretboard_style, "dark_unbound");
    }

    #[test]
    fn test_exact_fret_spacing_and_canonical_inverses() {
        let profile = GuitarProfile::epiphone_lp_junior();

        // Exact fret spacing invariants:
        // u(0) = 0, u(ref_fret) = 1, and u(12) / u_inf == 0.5 (octave at exact midpoint of scale!).
        assert!((profile.fret_u(0.0) - 0.0).abs() < 1e-12);
        assert!((profile.fret_u(profile.ref_fret as f64) - 1.0).abs() < 1e-12);
        assert!(
            (profile.fret_u(12.0) / profile.u_inf() - 0.5).abs() < 1e-12,
            "u(12) / u_inf must equal 0.5 exactly"
        );

        // Consecutive fret spacing shrinks by factor 2^(-1/12) every semitone.
        let semitone_ratio = 2.0_f64.powf(-1.0 / 12.0);
        for n in 1..profile.num_frets {
            let prev_gap = profile.fret_u(n as f64) - profile.fret_u((n - 1) as f64);
            let next_gap = profile.fret_u((n + 1) as f64) - profile.fret_u(n as f64);
            assert!((next_gap / prev_gap - semitone_ratio).abs() < 1e-12);
        }

        // Exact physical scale midpoint at fret 12.
        assert!((profile.fret_distance_mm(12.0) - 0.5 * profile.scale_length_mm).abs() < 1e-9);

        // Round-trip uv_to_fret_string across all frets and strings.
        for fret in 0..=profile.num_frets {
            for string in 0..NUM_STRINGS {
                let u = profile.fret_u(fret as f64);
                let v = profile.string_v(string as f64);
                let (f_out, s_out) = uv_to_fret_string(&profile, u, v);
                assert!((f_out - fret as f32).abs() < 1e-4);
                assert!((s_out - string as f32).abs() < 1e-4);
            }
        }

        // Canonical 8 keypoints check.
        let kps = profile.canonical_keypoints();
        assert_eq!(kps.len(), 8);
        assert!((kps[0].0 - 0.0).abs() < 1e-12 && (kps[0].1 - 0.0).abs() < 1e-12);
        assert!((kps[1].0 - 0.0).abs() < 1e-12 && (kps[1].1 - 1.0).abs() < 1e-12);
        assert!((kps[6].0 - 1.0).abs() < 1e-12 && (kps[6].1 - 0.0).abs() < 1e-12);
        assert!((kps[7].0 - 1.0).abs() < 1e-12 && (kps[7].1 - 1.0).abs() < 1e-12);
    }

    #[test]
    fn test_homography_recovery_with_3_missing_keypoints() {
        let profile = GuitarProfile::epiphone_lp_junior();
        let h_gt = synthetic_perspective_homography();
        let kps = profile.canonical_keypoints();

        // Simulate hand completely occluding frets 5 (KP2, KP3) and nut low-E (KP0) -> 3 of 8 missing!
        let missing = [0usize, 2, 3];
        let mut obs = Vec::new();
        for (i, &(u, v)) in kps.iter().enumerate() {
            if missing.contains(&i) {
                continue;
            }
            let (x, y) = h_gt.project(u, v);
            obs.push(KeypointObservation {
                index: i,
                x,
                y,
                confidence: 0.95,
            });
        }

        let fit = Homography::fit_from_keypoints(&profile, &obs, RansacConfig::default())
            .expect("RANSAC fit succeeds with 5 visible keypoints");
        assert_eq!(fit.inlier_indices.len(), 5);

        // Verify reprojection error across ALL 8 keypoints (including the 3 missing ones!) is < 0.5 px.
        let mut max_err_all = 0.0_f64;
        for &(u, v) in &kps {
            let gt = h_gt.project(u, v);
            let err = fit.homography.reprojection_error((u, v), gt);
            max_err_all = max_err_all.max(err);
        }
        assert!(
            max_err_all < 0.5,
            "Expected < 0.5 px error with 3 missing keypoints, got {max_err_all:.4} px"
        );

        // Also check forward/inverse roundtrip across every fret and string.
        for fret in 0..=profile.num_frets {
            let u = profile.fret_u(fret as f64);
            let v = profile.string_v(2.5);
            let (px, py) = fit.homography.project(u, v);
            let (u_rec, v_rec) = fit.homography.unproject(px, py).expect("unproject ok");
            assert!((u_rec - u).abs() < 1e-6);
            assert!((v_rec - v).abs() < 1e-6);
        }
    }

    #[test]
    fn test_homography_recovery_with_3_severe_outliers_and_subpixel_noise() {
        let profile = GuitarProfile::epiphone_lp_junior();
        let h_gt = synthetic_perspective_homography();
        let kps = profile.canonical_keypoints();
        let mut rng = StdRng::seed_from_u64(1337);

        // Corrupt 3 of 8 keypoints by 60–250 px (e.g. hand/fretwrap false detections),
        // and add tiny +/-0.15 px noise to the 5 inliers.
        let outlier_indices = [1usize, 2, 5];
        let mut obs = Vec::new();
        for (i, &(u, v)) in kps.iter().enumerate() {
            let (mut x, mut y) = h_gt.project(u, v);
            if outlier_indices.contains(&i) {
                x += rng.gen_range(80.0..220.0) * if i % 2 == 0 { 1.0 } else { -1.0 };
                y += rng.gen_range(60.0..180.0) * if i % 3 == 0 { 1.0 } else { -1.0 };
            } else {
                x += rng.gen_range(-0.15..0.15);
                y += rng.gen_range(-0.15..0.15);
            }
            obs.push(KeypointObservation {
                index: i,
                x,
                y,
                confidence: 0.90,
            });
        }

        let fit = Homography::fit_from_keypoints(&profile, &obs, RansacConfig::default())
            .expect("RANSAC must recover homography despite 3/8 severe outliers");
        assert_eq!(fit.inlier_indices.len(), 5);
        for &oi in &outlier_indices {
            assert!(
                !fit.inlier_indices.contains(&oi),
                "Outlier keypoint {oi} should be rejected"
            );
        }

        // Mean reprojection error across all 8 true keypoints must be < 0.5 px!
        let mut sum_err = 0.0;
        let mut max_err = 0.0_f64;
        for &(u, v) in &kps {
            let gt = h_gt.project(u, v);
            let err = fit.homography.reprojection_error((u, v), gt);
            sum_err += err;
            max_err = max_err.max(err);
        }
        let mean_err = sum_err / kps.len() as f64;
        println!(
            "[geom] 3/8 severe outliers recovery: mean_err={mean_err:.4} px, max_err={max_err:.4} px"
        );
        assert!(
            max_err < 0.5,
            "Expected max reprojection error < 0.5 px, got {max_err:.4} px"
        );
    }

    #[test]
    fn test_kalman_reduces_rms_jitter_over_60_percent_and_survives_dropouts() {
        let mut rng = StdRng::seed_from_u64(2026);
        let dt = 1.0 / 60.0;
        let num_frames = 300;
        let base_corners = [
            (200.0, 400.0),
            (215.0, 470.0),
            (1010.0, 300.0),
            (980.0, 200.0),
        ];

        // Configure smoother tuned for 60 fps webcam jitter (`sigma = 4.0 px`).
        let mut kf = CornerKalmanFilter::new(KalmanConfig {
            process_noise_accel: 1200.0,
            measurement_noise_var: 16.0,
            initial_velocity_var: 100.0,
            coast_velocity_damping: 0.94,
            max_coast_frames: 15,
        });

        let mut raw_diffs_sq = Vec::new();
        let mut smooth_diffs_sq = Vec::new();
        let mut prev_raw: Option<[(f64, f64); 4]> = None;
        let mut prev_smooth: Option<[(f64, f64); 4]> = None;
        let mut smooth_gt_err_sq = Vec::new();
        let mut raw_gt_err_sq = Vec::new();

        for t in 0..num_frames {
            let time = t as f64 * dt;
            // Smooth realistic guitarist sway trajectory.
            let dx = 18.0 * (1.2 * time).sin();
            let dy = 10.0 * (0.9 * time).cos();
            let gt_corners = base_corners.map(|(x, y)| (x + dx, y + dy));

            // Simulate a 6-frame full-occlusion dropout in the middle (frames 140..146).
            let is_dropped = (140..146).contains(&t);

            // Box-Muller Gaussian pixel noise (sigma = 4.0 px).
            let noisy_corners = gt_corners.map(|(x, y)| {
                let u1: f64 = rng.gen_range(1e-6..1.0);
                let u2: f64 = rng.gen_range(0.0..std::f64::consts::TAU);
                let r = (-2.0 * u1.ln()).sqrt() * 4.0;
                (x + r * u2.cos(), y + r * u2.sin())
            });

            let smoothed = kf
                .step(if is_dropped { None } else { Some(&noisy_corners) }, dt)
                .expect("Kalman filter must coast smoothly through 6-frame dropout");

            // Measure RMS jitter after brief 15-frame warmup, excluding dropout transition frames for fair raw comparison.
            if t >= 15 && !is_dropped {
                for c in 0..4 {
                    raw_gt_err_sq.push(
                        (noisy_corners[c].0 - gt_corners[c].0).powi(2)
                            + (noisy_corners[c].1 - gt_corners[c].1).powi(2),
                    );
                    smooth_gt_err_sq.push(
                        (smoothed[c].0 - gt_corners[c].0).powi(2)
                            + (smoothed[c].1 - gt_corners[c].1).powi(2),
                    );
                }
                if let (Some(pr), Some(ps)) = (prev_raw, prev_smooth) {
                    for c in 0..4 {
                        // Frame-to-frame velocity error relative to ground truth delta.
                        let gt_prev_time = (t - 1) as f64 * dt;
                        let gt_dx = dx - 18.0 * (1.2 * gt_prev_time).sin();
                        let gt_dy = dy - 10.0 * (0.9 * gt_prev_time).cos();
                        let raw_jx = (noisy_corners[c].0 - pr[c].0) - gt_dx;
                        let raw_jy = (noisy_corners[c].1 - pr[c].1) - gt_dy;
                        let sm_jx = (smoothed[c].0 - ps[c].0) - gt_dx;
                        let sm_jy = (smoothed[c].1 - ps[c].1) - gt_dy;
                        raw_diffs_sq.push(raw_jx * raw_jx + raw_jy * raw_jy);
                        smooth_diffs_sq.push(sm_jx * sm_jx + sm_jy * sm_jy);
                    }
                }
            }

            // During the dropout itself, verify coasting stays tightly locked to the neck trajectory.
            if is_dropped {
                let mut sum_err = 0.0;
                for c in 0..4 {
                    let err = ((smoothed[c].0 - gt_corners[c].0).powi(2)
                        + (smoothed[c].1 - gt_corners[c].1).powi(2))
                    .sqrt();
                    sum_err += err;
                    assert!(
                        err < 9.0,
                        "Coasting corner {c} at frame {t} drifted {err:.2} px from GT"
                    );
                }
                assert!(
                    sum_err / 4.0 < 5.0,
                    "Mean coasting error at frame {t} too large: {:.2} px",
                    sum_err / 4.0
                );
            }

            if !is_dropped {
                prev_raw = Some(noisy_corners);
                prev_smooth = Some(smoothed);
            } else {
                prev_raw = None;
                prev_smooth = None;
            }
        }

        let raw_jitter_rms =
            (raw_diffs_sq.iter().sum::<f64>() / raw_diffs_sq.len() as f64).sqrt();
        let smooth_jitter_rms =
            (smooth_diffs_sq.iter().sum::<f64>() / smooth_diffs_sq.len() as f64).sqrt();
        let jitter_reduction_pct = 100.0 * (1.0 - smooth_jitter_rms / raw_jitter_rms);

        let raw_pos_rms = (raw_gt_err_sq.iter().sum::<f64>() / raw_gt_err_sq.len() as f64).sqrt();
        let smooth_pos_rms =
            (smooth_gt_err_sq.iter().sum::<f64>() / smooth_gt_err_sq.len() as f64).sqrt();

        println!(
            "[geom] Kalman jitter RMS: raw={raw_jitter_rms:.3} px/frame -> smoothed={smooth_jitter_rms:.3} px/frame ({jitter_reduction_pct:.1}% reduction); pos RMSE: {raw_pos_rms:.2} -> {smooth_pos_rms:.2} px"
        );

        assert!(
            jitter_reduction_pct > 60.0,
            "Expected > 60% RMS jitter reduction, got {jitter_reduction_pct:.1}%"
        );
        assert!(smooth_pos_rms < raw_pos_rms * 0.6);

        // Verify filter cleanly expires after exceeding max_coast_frames.
        for _ in 0..16 {
            let _ = kf.step(None, dt);
        }
        assert!(!kf.is_initialized());
    }

    #[test]
    fn test_scale_note_generation() {
        let profile = GuitarProfile::epiphone_lp_junior();
        let (root, kind) = parse_scale_spec("A minor pentatonic").expect("parse scale");
        assert_eq!(root, PitchClass::A);
        assert_eq!(kind, ScaleKind::MinorPentatonic);

        let notes = generate_scale_notes(&profile, root, kind);
        // Box 1 of A minor pentatonic: Low-E frets 5 (A), 8 (C); A-string frets 5 (D), 7 (E); etc.
        assert!(notes.iter().any(|n| n.string == 0 && n.fret == 5 && n.is_root));
        assert!(notes.iter().any(|n| n.string == 0 && n.fret == 8 && !n.is_root));
        assert!(notes.iter().any(|n| n.string == 1 && n.fret == 5 && !n.is_root));
        assert!(notes.iter().any(|n| n.string == 1 && n.fret == 7 && !n.is_root));
        assert!(!notes.iter().any(|n| n.string == 0 && n.fret == 6)); // Bb not in A minor pentatonic

        // Verify Blues scale includes the flat-5 blue note (Eb = fret 6 on A-string).
        let blues = generate_scale_notes(&profile, PitchClass::A, ScaleKind::Blues);
        assert!(blues.iter().any(|n| n.string == 1 && n.fret == 6 && n.interval == 6));

        // Verify all 9 scale kinds parse & generate cleanly (including hyphenated CLI style).
        for spec in [
            "A minor pentatonic",
            "a-minor-pentatonic",
            "C major pentatonic",
            "E natural minor",
            "C major",
            "D dorian",
            "G blues",
            "E phrygian",
            "F lydian",
            "G mixolydian",
        ] {
            let (r, k) = parse_scale_spec(spec).expect("valid scale");
            let scale_notes = generate_scale_notes(&profile, r, k);
            assert!(!scale_notes.is_empty());
        }

        // Verify hotkey presets 1..=9 map to all 9 unique scales with valid intervals.
        assert_eq!(ScaleKind::ALL_PRESETS.len(), 9);
        for preset in 1..=9u8 {
            let kind = ScaleKind::from_preset_number(preset).expect("valid preset");
            assert_eq!(kind.intervals()[0], 0);
            assert!(!kind.display_name().is_empty());
        }
        assert!(ScaleKind::from_preset_number(0).is_none());
        assert!(ScaleKind::from_preset_number(10).is_none());

        // Verify PitchClass cycling wraps cleanly across all 12 semitones.
        let mut pc = PitchClass::C;
        for i in 0..12 {
            assert_eq!(pc, PitchClass::ALL[i]);
            pc = pc.next();
        }
        assert_eq!(pc, PitchClass::C);
        assert_eq!(PitchClass::C.prev(), PitchClass::B);
        assert_eq!(PitchClass::B.next(), PitchClass::C);
    }

    #[test]
    fn test_singular_homography_rejected() {
        let singular = Matrix3::zeros();
        assert!(Homography::from_matrix(singular).is_err());
    }
}
