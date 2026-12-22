//! `fretsight-fusion`: Audio-visual fretboard disambiguation solver combining detected MIDI pitch,
//! inverse-homography fretting-hand zone, temporal smoothness, and lookahead Viterbi decoding.

pub mod solver;
pub mod types;

pub use solver::{enumerate_candidates, FretboardSolver, FusionConfig};
pub use types::{ActiveNote, CandidatePosition, HandZone, PitchObservation};

#[cfg(test)]
mod tests {
    use super::*;
    use fretsight_geom::{GuitarProfile, Homography};
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    #[test]
    fn test_candidate_enumeration_ambiguity() {
        let profile = GuitarProfile::epiphone_lp_junior();

        // E4 (MIDI 64) appears in 5 distinct places on a 22-fret guitar!
        // (string 5 fret 0, string 4 fret 5, string 3 fret 9, string 2 fret 14, string 1 fret 19)
        let e4_cands = enumerate_candidates(&profile, 64);
        assert_eq!(e4_cands.len(), 5);
        assert!(e4_cands.contains(&CandidatePosition { string: 5, fret: 0 }));
        assert!(e4_cands.contains(&CandidatePosition { string: 4, fret: 5 }));
        assert!(e4_cands.contains(&CandidatePosition { string: 3, fret: 9 }));
        assert!(e4_cands.contains(&CandidatePosition { string: 2, fret: 14 }));
        assert!(e4_cands.contains(&CandidatePosition { string: 1, fret: 19 }));

        // Low E2 (MIDI 40) is unique: only string 0, fret 0.
        let e2_cands = enumerate_candidates(&profile, 40);
        assert_eq!(e2_cands, vec![CandidatePosition { string: 0, fret: 0 }]);
    }

    #[test]
    fn test_hand_zone_projection_from_bbox() {
        let profile = GuitarProfile::epiphone_lp_junior();
        let src = [(0.0, 0.0), (0.0, 1.0), (1.0, 1.0), (1.0, 0.0)];
        let dst = [(160.0, 360.0), (170.0, 430.0), (1040.0, 310.0), (1010.0, 220.0)];
        let h = Homography::solve_dlt(&src, &dst).expect("valid homography");

        // Project a synthetic hand covering frets 5..8 into pixels, then unproject back to HandZone.
        let (x1, y1) = h.project(profile.fret_u(5.0), 0.0);
        let (x2, y2) = h.project(profile.fret_u(8.0), 1.0);
        let bbox = [x1.min(x2), y1.min(y2), x1.max(x2), y1.max(y2)];
        let hz = HandZone::from_pixel_bbox(&profile, &h, bbox, 0.92).expect("valid hand zone");
        assert!(
            (hz.center_fret - 6.5).abs() < 0.6,
            "Expected hand center near fret 6.5, got {:.2}",
            hz.center_fret
        );
    }

    /// Build a realistic multi-position guitar test suite covering:
    /// - A minor pentatonic Box 1 (frets 5-8)
    /// - A minor pentatonic Box 3 (frets 10-13)
    /// - A minor pentatonic Box 4 (frets 12-15)
    /// - Position-shifting rock lead line (frets 5 -> 12 -> 15 -> 7 -> 2)
    /// - Open-position blues/rock riff mixing open strings and frets 2-3
    /// Returns `(ground_truth_pos, hand_center_gt)`.
    fn build_realistic_guitar_benchmark_phrases() -> Vec<(CandidatePosition, f32)> {
        let mut seq: Vec<(CandidatePosition, f32)> = Vec::new();

        // 1. A minor pentatonic Box 1 ascending & descending (hand centered around fret 6.5)
        let box1 = [
            (0, 5), (0, 8), (1, 5), (1, 7), (2, 5), (2, 7),
            (3, 5), (3, 7), (4, 5), (4, 8), (5, 5), (5, 8),
            (5, 5), (4, 8), (4, 5), (3, 7), (3, 5), (2, 7), (2, 5), (1, 7), (1, 5), (0, 8), (0, 5),
        ];
        for (s, f) in box1 {
            seq.push((CandidatePosition { string: s, fret: f }, 6.5));
        }

        // 2. Sudden position jump to Box 4 / 12th position (hand centered around fret 13.5)
        let box4 = [
            (0, 12), (0, 15), (1, 12), (1, 15), (2, 12), (2, 14),
            (3, 12), (3, 14), (4, 13), (4, 15), (5, 12), (5, 15),
            (5, 12), (4, 15), (4, 13), (3, 14), (3, 12), (2, 14), (2, 12),
        ];
        for (s, f) in box4 {
            seq.push((CandidatePosition { string: s, fret: f }, 13.5));
        }

        // 3. Mid-neck Dorian melody in 7th-10th position (hand centered around fret 8.5)
        let dorian = [
            (1, 7), (1, 9), (1, 10), (2, 7), (2, 9), (2, 10),
            (3, 7), (3, 9), (4, 7), (4, 8), (4, 10), (5, 7), (5, 9), (5, 10),
            (5, 7), (4, 10), (4, 8), (3, 9), (3, 7), (2, 9), (2, 7),
        ];
        for (s, f) in dorian {
            seq.push((CandidatePosition { string: s, fret: f }, 8.5));
        }

        // 4. High lead phrase in frets 14-17 (hand centered around fret 15.5)
        let high_lead = [
            (2, 14), (2, 16), (3, 14), (3, 16), (3, 17),
            (4, 15), (4, 17), (5, 15), (5, 17), (5, 15), (4, 17), (4, 15), (3, 17), (3, 14),
        ];
        for (s, f) in high_lead {
            seq.push((CandidatePosition { string: s, fret: f }, 15.5));
        }

        // 5. Open-position blues riff mixing open strings & frets 1-3 (hand centered around fret 2.0)
        let open_riff = [
            (0, 0), (0, 3), (1, 0), (1, 2), (2, 0), (2, 2),
            (3, 0), (3, 2), (4, 0), (4, 3), (5, 0), (5, 3),
            (5, 0), (4, 3), (3, 2), (3, 0), (2, 2), (1, 2), (0, 3), (0, 0),
        ];
        for (s, f) in open_riff {
            seq.push((CandidatePosition { string: s, fret: f }, 2.0));
        }

        // 6. Repeat with rapid position shifts (3rd -> 10th -> 5th -> 15th -> 7th)
        let shifts = [
            ((1, 3), 3.0), ((2, 2), 3.0), ((2, 5), 3.5), ((3, 2), 3.0), ((3, 4), 3.0),
            ((2, 10), 10.5), ((3, 9), 10.5), ((3, 12), 10.5), ((4, 10), 10.5), ((4, 12), 10.5),
            ((3, 5), 6.0), ((3, 7), 6.0), ((4, 5), 6.0), ((4, 8), 6.0), ((5, 5), 6.0),
            ((3, 14), 15.5), ((4, 15), 15.5), ((5, 15), 15.5), ((5, 17), 15.5),
            ((1, 7), 8.0), ((2, 7), 8.0), ((2, 9), 8.0), ((3, 7), 8.0), ((3, 9), 8.0),
        ];
        for ((s, f), h) in shifts {
            seq.push((CandidatePosition { string: s, fret: f }, h));
        }

        seq
    }

    #[test]
    fn test_fusion_vs_audio_only_ablation_over_95_percent_accuracy() {
        let profile = GuitarProfile::epiphone_lp_junior();
        let base_phrases = build_realistic_guitar_benchmark_phrases();
        let mut rng = StdRng::seed_from_u64(2026);

        // Run across 10 randomized noise seeds (~1,200 note events total) with realistic noisy hand boxes
        // (Gaussian fret jitter sigma = 0.75 frets + 5% dropped hand frames).
        let num_trials = 10;
        let mut total_notes = 0usize;
        let mut audio_only_correct = 0usize;
        let mut fusion_online_correct = 0usize;
        let mut fusion_viterbi3_correct = 0usize;

        for _trial in 0..num_trials {
            let mut fusion_seq: Vec<(PitchObservation, Option<HandZone>)> =
                Vec::with_capacity(base_phrases.len());
            let mut audio_only_seq: Vec<(PitchObservation, Option<HandZone>)> =
                Vec::with_capacity(base_phrases.len());

            for &(gt_pos, gt_hand_center) in &base_phrases {
                let midi = profile.tuning_midi[gt_pos.string as usize] + gt_pos.fret;
                let obs = PitchObservation {
                    midi_pitch: midi,
                    cents_bend: rng.gen_range(-8.0..8.0),
                    confidence: rng.gen_range(0.85..0.99),
                    is_onset: true,
                };

                // Simulate noisy hand-zone box (Box-Muller Gaussian noise sigma = 0.75 frets) + 5% dropout.
                let dropped = rng.gen_bool(0.05);
                let hand_zone = if dropped {
                    None
                } else {
                    let u1: f32 = rng.gen_range(1e-5..1.0);
                    let u2: f32 = rng.gen_range(0.0..std::f32::consts::TAU);
                    let noise = (-2.0 * u1.ln()).sqrt() * u2.cos() * 0.75;
                    let noisy_center = (gt_hand_center + noise).clamp(0.5, profile.num_frets as f32);
                    let noisy_sigma = rng.gen_range(1.6..2.4);
                    Some(HandZone::new(noisy_center, noisy_sigma, rng.gen_range(0.75..0.98)))
                };

                fusion_seq.push((obs, hand_zone));
                audio_only_seq.push((obs, None));
            }

            // 1. Audio-Only baseline
            let mut audio_solver = FretboardSolver::new(profile.clone(), FusionConfig::default());
            for (&(obs, hz), &(gt_pos, _)) in audio_only_seq.iter().zip(base_phrases.iter()) {
                let pred = audio_solver.solve_step(obs, hz).expect("playable note");
                if pred.string == gt_pos.string && pred.fret == gt_pos.fret {
                    audio_only_correct += 1;
                }
            }

            // 2. Audio+Vision Fusion (Online single-frame)
            let mut online_solver = FretboardSolver::new(profile.clone(), FusionConfig::default());
            for (&(obs, hz), &(gt_pos, _)) in fusion_seq.iter().zip(base_phrases.iter()) {
                let pred = online_solver.solve_step(obs, hz).expect("playable note");
                if pred.string == gt_pos.string && pred.fret == gt_pos.fret {
                    fusion_online_correct += 1;
                }
            }

            // 3. Audio+Vision Fusion (3-frame Lookahead Viterbi)
            let viterbi_solver = FretboardSolver::new(profile.clone(), FusionConfig::default());
            let viterbi_preds = viterbi_solver.solve_viterbi_lookahead(&fusion_seq, 3);
            for (pred_opt, &(gt_pos, _)) in viterbi_preds.iter().zip(base_phrases.iter()) {
                let pred = pred_opt.expect("playable note");
                if pred.string == gt_pos.string && pred.fret == gt_pos.fret {
                    fusion_viterbi3_correct += 1;
                }
            }

            total_notes += base_phrases.len();
        }

        let audio_only_acc = 100.0 * audio_only_correct as f64 / total_notes as f64;
        let fusion_online_acc = 100.0 * fusion_online_correct as f64 / total_notes as f64;
        let fusion_viterbi3_acc = 100.0 * fusion_viterbi3_correct as f64 / total_notes as f64;

        println!("\n=== FretSight Audio-Visual Disambiguation Ablation ({total_notes} notes) ===");
        println!("| Mode                              | Exact (string, fret) Accuracy |");
        println!("|-----------------------------------|-------------------------------|");
        println!("| Audio-Only Baseline (No HandZone) | {audio_only_acc:6.2}% ({audio_only_correct}/{total_notes})        |");
        println!("| Audio+Vision Fusion (Online)      | {fusion_online_acc:6.2}% ({fusion_online_correct}/{total_notes})       |");
        println!("| Audio+Vision Fusion (Viterbi-3)   | {fusion_viterbi3_acc:6.2}% ({fusion_viterbi3_correct}/{total_notes})       |");
        println!("===========================================================================\n");

        assert!(
            fusion_online_acc > 95.0,
            "Expected Online Fusion accuracy > 95%, got {fusion_online_acc:.2}%"
        );
        assert!(
            fusion_viterbi3_acc > 95.0,
            "Expected Viterbi-3 Fusion accuracy > 95%, got {fusion_viterbi3_acc:.2}%"
        );
        assert!(
            fusion_viterbi3_acc > audio_only_acc + 25.0,
            "Fusion ({fusion_viterbi3_acc:.2}%) should dramatically outperform Audio-Only ({audio_only_acc:.2}%)"
        );
    }
}
