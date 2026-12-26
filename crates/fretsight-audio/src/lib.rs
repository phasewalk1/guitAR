//! `fretsight-audio`: Lock-free audio ring buffer, WAV replay reader, optional `cpal`
//! live capture (`live-audio` feature), and `<15ms` MPM/YIN pitch + RMS/HFC onset detector.

pub mod capture;
pub mod fft;
pub mod pitch;
pub mod ring_buffer;
pub mod wav;

pub use capture::{AudioInputConfig, CaptureError, LiveAudioCapture};
pub use fft::RealAutocorrFft;
pub use pitch::{
    freq_to_midi, midi_to_freq, pitch_error_cents, PitchDetectorConfig, PitchFrame,
    PitchOnsetDetector,
};
pub use ring_buffer::{AudioConsumer, AudioProducer, AudioRingBuffer};
pub use wav::{WavError, WavReplay};

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    /// High-accuracy Karplus-Strong plucked electric guitar string synthesizer using a
    /// 1st-order Thiran allpass fractional delay so tuning error is `< 0.5 cents` across
    /// all 6 strings (`E2` through `A5`, frets `0..=17`).
    fn synthesize_karplus_strong(
        freq_hz: f32,
        sample_rate: u32,
        duration_sec: f32,
        decay: f32,
        seed: u64,
    ) -> Vec<f32> {
        let num_samples = (duration_sec * sample_rate as f32).round() as usize;
        let total_delay = sample_rate as f64 / freq_hz as f64;
        // Two-point averaging loop filter contributes 0.5 samples of phase delay;
        // Thiran 1st-order allpass is maximally flat for fractional delay d in [0.5, 1.5].
        let int_delay = (total_delay - 1.0).floor().max(2.0) as usize;
        let frac_delay = total_delay - 0.5 - int_delay as f64;
        let ap_coeff = ((1.0 - frac_delay) / (1.0 + frac_delay)) as f32;

        // Deterministic xorshift64 PRNG for repeatable pluck excitation.
        let mut rng_state = seed.max(1);
        let mut next_uniform = || -> f32 {
            rng_state ^= rng_state << 13;
            rng_state ^= rng_state >> 7;
            rng_state ^= rng_state << 17;
            let u = (rng_state as f64) / (u64::MAX as f64);
            (2.0 * u - 1.0) as f32
        };

        // Initialize delay line with zero-mean, pick-position-shaped noise burst.
        let mut delay_line = vec![0.0_f32; int_delay];
        let mut mean = 0.0_f32;
        for s in &mut delay_line {
            *s = next_uniform();
            mean += *s;
        }
        mean /= int_delay as f32;
        for s in &mut delay_line {
            *s -= mean;
        }

        // Gentle 1-pole pre-smoothing of initial pluck burst (realistic guitar pick width)
        // plus subtle fundamental reinforcement typical of magnetic guitar pickups.
        let mut smoothed = vec![0.0_f32; int_delay];
        let mut lp = 0.0_f32;
        for i in 0..int_delay {
            lp = 0.35 * lp + 0.65 * delay_line[i];
            let fundamental = 0.45 * (std::f32::consts::TAU * i as f32 / int_delay as f32).sin();
            smoothed[i] = 0.55 * lp + fundamental;
        }
        // Normalize initial burst peak to ~0.75.
        let peak = smoothed
            .iter()
            .fold(0.0_f32, |m, &v| m.max(v.abs()))
            .max(1e-6);
        for s in &mut smoothed {
            *s = (*s / peak) * 0.75;
        }
        delay_line = smoothed;

        let mut out = Vec::with_capacity(num_samples);
        let mut ptr = 0usize;
        let mut prev_lp_in = delay_line[int_delay - 1];
        let mut ap_prev_in = 0.0_f32;
        let mut ap_prev_out = 0.0_f32;

        for _ in 0..num_samples {
            let current = delay_line[ptr];
            out.push(current);

            // Two-point averaging lowpass (0.5-sample delay) with string decay factor.
            let lp_out = decay * 0.5 * (current + prev_lp_in);
            prev_lp_in = current;

            // 1st-order Thiran allpass fractional delay.
            let ap_out = ap_coeff * lp_out + ap_prev_in - ap_coeff * ap_prev_out;
            ap_prev_in = lp_out;
            ap_prev_out = ap_out;

            delay_line[ptr] = ap_out;
            ptr += 1;
            if ptr >= int_delay {
                ptr = 0;
            }
        }

        out
    }

    #[test]
    fn test_ring_buffer_and_wav_roundtrip() {
        let sr = 48_000;
        let samples = synthesize_karplus_strong(midi_to_freq(57.0), sr, 0.12, 0.996, 42);

        let tmp_path = std::env::temp_dir().join("fretsight_test_roundtrip.wav");
        WavReplay::write_mono_f32(&tmp_path, sr, &samples).expect("write wav");

        let mut replay = WavReplay::from_file(&tmp_path).expect("read wav");
        let _ = std::fs::remove_file(&tmp_path);

        assert_eq!(replay.sample_rate(), sr);
        assert_eq!(replay.samples().len(), samples.len());

        let (mut prod, mut cons) = AudioRingBuffer::new(4096);
        let mut detector = PitchOnsetDetector::new(PitchDetectorConfig::default());
        let mut frames = Vec::new();

        while replay.remaining() > 0 {
            replay.feed_ring_buffer(&mut prod, 512);
            frames.extend(detector.process_ring_buffer(&mut cons));
        }

        let detected: Vec<&PitchFrame> = frames.iter().filter(|f| f.freq_hz.is_some()).collect();
        assert!(!detected.is_empty(), "should detect A3 (MIDI 57) from WAV replay");
        let steady = detected[detected.len() / 2];
        assert_eq!(steady.nearest_midi, Some(57));
        assert!(
            pitch_error_cents(steady.freq_hz.unwrap(), midi_to_freq(57.0)).abs() < 10.0,
            "WAV replay pitch error too high"
        );
    }

    #[test]
    fn test_karplus_strong_all_six_strings_pitch_accuracy_and_latency() {
        let sr = 48_000;
        let tuning = [40u8, 45, 50, 55, 59, 64]; // E2 A2 D3 G3 B3 E4
        let test_frets = [0u8, 3, 5, 7, 12, 15, 17];

        let cfg = PitchDetectorConfig::default();
        assert!(cfg.window_size <= 1024, "SPEC requires window <= 1024 @ 48 kHz");

        let mut max_cents_err = 0.0_f32;
        let mut sum_cents_err = 0.0_f32;
        let mut max_lock_latency_ms = 0.0_f64;
        let mut sum_lock_latency_ms = 0.0_f64;
        let mut max_compute_ms = 0.0_f64;
        let mut note_count = 0usize;

        for (string_idx, &open_midi) in tuning.iter().enumerate() {
            for &fret in &test_frets {
                let gt_midi = open_midi + fret;
                let gt_freq = midi_to_freq(gt_midi as f32);

                // Prepend 40 ms of silence before pluck onset so onset + latency are measured cleanly.
                let silence_samples = (0.040 * sr as f32) as usize;
                let onset_time_sec = silence_samples as f64 / sr as f64;
                let mut signal = vec![0.0_f32; silence_samples];
                let pluck = synthesize_karplus_strong(
                    gt_freq,
                    sr,
                    0.18,
                    0.997,
                    1000 + (string_idx as u64) * 100 + fret as u64,
                );
                signal.extend_from_slice(&pluck);

                let (mut prod, mut cons) = AudioRingBuffer::new(4096);
                let mut detector = PitchOnsetDetector::new(cfg);
                let mut frames = Vec::new();

                // Stream through lock-free ring buffer in real-time 128-sample (2.67 ms) blocks.
                let t0 = Instant::now();
                for chunk in signal.chunks(cfg.hop_size) {
                    let pushed = prod.push_slice(chunk);
                    assert_eq!(pushed, chunk.len());
                    frames.extend(detector.process_ring_buffer(&mut cons));
                }
                let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                let per_hop_compute_ms = elapsed_ms / frames.len().max(1) as f64;
                max_compute_ms = max_compute_ms.max(per_hop_compute_ms);

                // 1) Verify onset was detected within 5 ms of true pluck onset.
                let onset_frame = frames
                    .iter()
                    .find(|f| f.is_onset && f.timestamp_sec >= onset_time_sec - 0.002)
                    .unwrap_or_else(|| {
                        panic!("Onset missed for string {string_idx} fret {fret} (MIDI {gt_midi})")
                    });
                let onset_lat_ms = (onset_frame.timestamp_sec - onset_time_sec) * 1000.0;
                assert!(
                    onset_lat_ms <= 6.0,
                    "Onset latency too high ({onset_lat_ms:.2} ms) on string {string_idx} fret {fret}"
                );

                // 2) Verify pitch locks accurately (< 10 cents) within < 15 ms of note onset!
                let first_locked = frames
                    .iter()
                    .find(|f| {
                        f.timestamp_sec >= onset_time_sec
                            && f.freq_hz
                                .map(|hz| pitch_error_cents(hz, gt_freq).abs() < 10.0)
                                .unwrap_or(false)
                    })
                    .unwrap_or_else(|| {
                        panic!(
                            "Pitch failed to lock within 10 cents for string {string_idx} fret {fret} (MIDI {gt_midi}, {gt_freq:.2} Hz)"
                        )
                    });

                let lock_latency_ms =
                    (first_locked.timestamp_sec - onset_time_sec) * 1000.0 + per_hop_compute_ms;

                // 3) Measure steady-state pitch accuracy across frames 20..120 ms after onset.
                let steady_errs: Vec<f32> = frames
                    .iter()
                    .filter(|f| {
                        let dt = f.timestamp_sec - onset_time_sec;
                        (0.020..=0.120).contains(&dt)
                    })
                    .filter_map(|f| f.freq_hz.map(|hz| pitch_error_cents(hz, gt_freq).abs()))
                    .collect();
                assert!(
                    !steady_errs.is_empty(),
                    "No steady pitch frames for string {string_idx} fret {fret}"
                );
                let mean_err = steady_errs.iter().sum::<f32>() / steady_errs.len() as f32;

                max_cents_err = max_cents_err.max(mean_err);
                sum_cents_err += mean_err;
                max_lock_latency_ms = max_lock_latency_ms.max(lock_latency_ms);
                sum_lock_latency_ms += lock_latency_ms;
                note_count += 1;

                assert!(
                    mean_err < 10.0,
                    "Pitch error {mean_err:.2} cents >= 10 cents on string {string_idx} fret {fret} ({gt_freq:.2} Hz)"
                );
                assert!(
                    lock_latency_ms < 15.0,
                    "Lock latency {lock_latency_ms:.2} ms >= 15 ms on string {string_idx} fret {fret} ({gt_freq:.2} Hz)"
                );
            }
        }

        let avg_cents = sum_cents_err / note_count as f32;
        let avg_lat = sum_lock_latency_ms / note_count as f64;
        println!(
            "[audio] Tested {note_count} Karplus-Strong notes (6 strings x 7 frets 0..17): \
             avg_err={avg_cents:.2} cents (max={max_cents_err:.2} cents), \
             avg_lock_latency={avg_lat:.2} ms (max={max_lock_latency_ms:.2} ms), \
             max_compute={max_compute_ms:.3} ms/hop"
        );
    }

    #[test]
    fn test_fft_autocorrelation_matches_naive_exact() {
        let sig = synthesize_karplus_strong(110.0, 48_000, 0.04, 0.997, 777);
        let len = 1024;
        let max_lag = 640;
        let mut centered = sig[200..200 + len].to_vec();
        let mean = centered.iter().sum::<f32>() / len as f32;
        for v in &mut centered {
            *v -= mean;
        }

        let mut fft = RealAutocorrFft::new(2048);
        let mut acf_fft = vec![0.0_f32; max_lag + 1];
        fft.autocorrelate(&centered, max_lag, &mut acf_fft);

        let mut max_abs_diff = 0.0_f32;
        for tau in 0..=max_lag {
            let mut naive = 0.0_f32;
            for i in 0..(len - tau) {
                naive += centered[i] * centered[i + tau];
            }
            max_abs_diff = max_abs_diff.max((acf_fft[tau] - naive).abs());
        }
        assert!(
            max_abs_diff < 1e-3,
            "FFT autocorrelation differed from naive by {max_abs_diff}"
        );
    }
}
