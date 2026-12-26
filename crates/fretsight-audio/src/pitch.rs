use serde::{Deserialize, Serialize};

use crate::fft::RealAutocorrFft;
use crate::ring_buffer::AudioConsumer;

/// Configuration for the low-latency MPM/YIN pitch and RMS/HFC onset detector.
#[derive(Debug, Clone, Copy)]
pub struct PitchDetectorConfig {
    /// Audio sample rate in Hz (default 48,000 Hz).
    pub sample_rate: u32,
    /// Analysis window size in samples (must be `<= 1024` at 48 kHz per SPEC).
    pub window_size: usize,
    /// Hop size in samples between consecutive analysis frames (default 64 = 1.33 ms @ 48 kHz).
    pub hop_size: usize,
    /// Lowest detectable frequency in Hz (default 75.0 Hz, covering Drop-D / E2 = 82.41 Hz).
    pub min_freq_hz: f32,
    /// Highest detectable frequency in Hz (default 1400.0 Hz, covering up to 24th fret E6).
    pub max_freq_hz: f32,
    /// Minimum signal RMS to consider a frame voiced/active.
    pub rms_gate: f32,
    /// Minimum MPM NSDF clarity in `[0, 1]` required to emit a pitch detection.
    pub clarity_threshold: f32,
    /// Relative MPM peak picking threshold (`k` in McLeod & Wyvill 2005; first key max `>= k * max`).
    pub mpm_peak_ratio: f32,
    /// Minimum correlation overlap samples `(L - tau)` for early post-onset pitch locking.
    pub min_overlap_samples: usize,
    /// Ratio of current hop RMS to running baseline required to trigger an energy onset.
    pub onset_rms_ratio: f32,
    /// Ratio of current hop HFC (high-frequency content) to baseline required to trigger an onset.
    pub onset_hfc_ratio: f32,
    /// Minimum refractory interval between consecutive onsets in milliseconds.
    pub onset_refractory_ms: f32,
    /// Steady-state sustain hop stride multiplier (1 = every hop, 4 = every 4th hop during locked sustain).
    /// Post-onset attacks always run at stride 1 for `< 15 ms` lock latency.
    pub sustain_hop_stride: usize,
}

impl Default for PitchDetectorConfig {
    fn default() -> Self {
        Self {
            sample_rate: 48_000,
            window_size: 1024,
            hop_size: 64,
            min_freq_hz: 75.0,
            max_freq_hz: 1400.0,
            rms_gate: 0.012,
            clarity_threshold: 0.78,
            mpm_peak_ratio: 0.86,
            min_overlap_samples: 48,
            onset_rms_ratio: 2.2,
            onset_hfc_ratio: 3.0,
            onset_refractory_ms: 35.0,
            sustain_hop_stride: 4,
        }
    }
}

/// Output frame emitted every `hop_size` samples by `PitchOnsetDetector`.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct PitchFrame {
    /// Timestamp of the newest sample in this analysis frame (seconds).
    pub timestamp_sec: f64,
    /// Frame RMS amplitude.
    pub rms: f32,
    /// Frame high-frequency content (first-difference energy proxy).
    pub hfc: f32,
    /// True if a new plucked note onset was detected on this hop.
    pub is_onset: bool,
    /// Estimated fundamental frequency in Hz (`None` if silent or unpitched transient).
    pub freq_hz: Option<f32>,
    /// Continuous MIDI pitch (`69 + 12 * log2(f / 440)`).
    pub midi_pitch: Option<f32>,
    /// Nearest integer MIDI note number.
    pub nearest_midi: Option<u8>,
    /// Deviation from `nearest_midi` in cents (`[-50, +50]`).
    pub cents_offset: f32,
    /// NSDF clarity / pitch confidence in `[0.0, 1.0]`.
    pub confidence: f32,
    /// Effective analysis window length used for this frame (samples).
    pub active_window_samples: usize,
}

/// Real-time low-latency pitch + onset detector combining:
/// - **RMS + High-Frequency Content (HFC)** onset detection on every 64-sample (1.33 ms) hop,
/// - **FFT-accelerated post-onset adaptive-window MPM (McLeod Pitch Method / NSDF)** with
///   parabolic lag interpolation (`O(N log N)` exact Wiener–Khinchin autocorrelation, zero per-hop
///   allocations, `< 15 ms` onset-to-pitch latency across all 6 guitar strings),
/// - **Adaptive sustain stride**: runs MPM on every 64-sample hop during post-onset attack and
///   strides every `sustain_hop_stride` hops during locked steady sustain.
pub struct PitchOnsetDetector {
    config: PitchDetectorConfig,
    window: Vec<f32>,
    hop_scratch: Vec<f32>,
    hop_fill: usize,
    centered: Vec<f32>,
    acf_buf: Vec<f32>,
    nsdf: Vec<f32>,
    key_maxima: Vec<(usize, f32)>,
    fft_small: RealAutocorrFft,
    fft_full: RealAutocorrFft,
    total_samples: u64,
    prev_sample: f32,
    rms_env: f32,
    hfc_env: f32,
    samples_since_onset: usize,
    refractory_samples: usize,
    in_active_note: bool,
    sustain_hops_since_eval: usize,
    last_freq_hz: Option<f32>,
    last_confidence: f32,
}

impl PitchOnsetDetector {
    pub fn new(config: PitchDetectorConfig) -> Self {
        assert!(config.window_size >= 256, "window_size must be >= 256");
        assert!(
            config.hop_size > 0 && config.hop_size <= config.window_size,
            "hop_size must be in (0, window_size]"
        );
        let refractory_samples =
            ((config.onset_refractory_ms / 1000.0) * config.sample_rate as f32).round() as usize;

        // Full FFT length must satisfy N >= window_size + max_lag so autocorrelation is strictly linear.
        let sr = config.sample_rate as f32;
        let max_lag_for_freq = (sr / config.min_freq_hz).ceil() as usize;
        let max_lag = max_lag_for_freq.min(config.window_size);
        let full_fft_n = (config.window_size + max_lag + 1).next_power_of_two().max(512);
        let small_fft_n = (full_fft_n / 2).max(512);

        Self {
            window: vec![0.0; config.window_size],
            hop_scratch: vec![0.0; config.hop_size],
            hop_fill: 0,
            centered: vec![0.0; config.window_size],
            acf_buf: vec![0.0; config.window_size + 1],
            nsdf: vec![0.0; config.window_size],
            key_maxima: Vec::with_capacity(32),
            fft_small: RealAutocorrFft::new(small_fft_n),
            fft_full: RealAutocorrFft::new(full_fft_n),
            total_samples: 0,
            prev_sample: 0.0,
            rms_env: 1e-5,
            hfc_env: 1e-6,
            samples_since_onset: config.window_size,
            refractory_samples,
            in_active_note: false,
            sustain_hops_since_eval: 0,
            last_freq_hz: None,
            last_confidence: 0.0,
            config,
        }
    }

    pub fn config(&self) -> PitchDetectorConfig {
        self.config
    }

    /// Nominal algorithmic hop latency in milliseconds (`hop_size / sample_rate * 1000`).
    pub fn hop_latency_ms(&self) -> f64 {
        (self.config.hop_size as f64 / self.config.sample_rate as f64) * 1000.0
    }

    /// Drain all available samples from an `AudioConsumer` ring buffer and return all completed `PitchFrame`s.
    pub fn process_ring_buffer(&mut self, consumer: &mut AudioConsumer) -> Vec<PitchFrame> {
        let mut frames = Vec::new();
        self.process_ring_buffer_into(consumer, &mut frames);
        frames
    }

    /// Drain all available samples from an `AudioConsumer` ring buffer, appending completed
    /// `PitchFrame`s into the caller-supplied reusable `out` buffer (zero per-frame heap allocations).
    pub fn process_ring_buffer_into(
        &mut self,
        consumer: &mut AudioConsumer,
        out: &mut Vec<PitchFrame>,
    ) {
        let mut tmp = [0.0_f32; 512];
        loop {
            let n = consumer.pop_slice(&mut tmp);
            if n == 0 {
                break;
            }
            self.process_samples(&tmp[..n], out);
        }
    }

    /// Push an arbitrary slice of mono `f32` samples and append any completed `PitchFrame`s to `out`.
    pub fn process_samples(&mut self, samples: &[f32], out: &mut Vec<PitchFrame>) {
        let mut idx = 0;
        while idx < samples.len() {
            let need = self.config.hop_size - self.hop_fill;
            let take = need.min(samples.len() - idx);
            self.hop_scratch[self.hop_fill..self.hop_fill + take]
                .copy_from_slice(&samples[idx..idx + take]);
            self.hop_fill += take;
            idx += take;

            if self.hop_fill == self.config.hop_size {
                let frame = self.analyze_hop();
                out.push(frame);
                self.hop_fill = 0;
            }
        }
    }

    /// Analyze one completed hop, update rolling window, detect onset, and estimate pitch.
    fn analyze_hop(&mut self) -> PitchFrame {
        let hop = self.config.hop_size;
        let win = self.config.window_size;

        // Shift rolling window left by `hop` and append new samples.
        self.window.copy_within(hop..win, 0);
        self.window[win - hop..win].copy_from_slice(&self.hop_scratch);
        self.total_samples += hop as u64;

        // Compute hop RMS and HFC (high-frequency content via first-difference energy).
        let mut energy = 0.0_f32;
        let mut hfc_sum = 0.0_f32;
        let mut first_above_gate: Option<usize> = None;
        let mut prev = self.prev_sample;
        let sample_gate = self.config.rms_gate * 0.5;

        for (i, &s) in self.hop_scratch.iter().enumerate() {
            energy += s * s;
            let diff = s - prev;
            hfc_sum += diff * diff;
            prev = s;
            if first_above_gate.is_none() && s.abs() >= sample_gate {
                first_above_gate = Some(i);
            }
        }
        self.prev_sample = prev;

        let rms = (energy / hop as f32).sqrt();
        let hfc = hfc_sum / hop as f32;

        // Onset detection via RMS ratio + HFC spike with refractory gating.
        self.samples_since_onset = self.samples_since_onset.saturating_add(hop);
        let can_trigger = self.samples_since_onset >= self.refractory_samples;
        let rms_jump = rms > self.config.rms_gate
            && (rms > self.rms_env * self.config.onset_rms_ratio || !self.in_active_note);
        let hfc_jump = rms > self.config.rms_gate && hfc > self.hfc_env * self.config.onset_hfc_ratio;
        let is_onset = can_trigger && (rms_jump || hfc_jump);

        if is_onset {
            // Pinpoint onset within the current hop so post-onset window aligns cleanly with attack.
            let offset_in_hop = first_above_gate.unwrap_or(0);
            self.samples_since_onset = hop - offset_in_hop;
            self.in_active_note = true;
            self.sustain_hops_since_eval = 0;
            self.last_freq_hz = None;
            self.last_confidence = 0.0;
        } else if rms < self.config.rms_gate * 0.5 {
            self.in_active_note = false;
            self.last_freq_hz = None;
            self.last_confidence = 0.0;
        }

        // Update exponential envelope trackers (faster attack, slower decay).
        let alpha_rms = if rms > self.rms_env { 0.35 } else { 0.08 };
        let alpha_hfc = if hfc > self.hfc_env { 0.35 } else { 0.06 };
        self.rms_env = (1.0 - alpha_rms) * self.rms_env + alpha_rms * rms.max(1e-5);
        self.hfc_env = (1.0 - alpha_hfc) * self.hfc_env + alpha_hfc * hfc.max(1e-6);

        let timestamp_sec = self.total_samples as f64 / self.config.sample_rate as f64;

        // Gate silent frames immediately.
        if rms < self.config.rms_gate {
            self.last_freq_hz = None;
            self.last_confidence = 0.0;
            return PitchFrame {
                timestamp_sec,
                rms,
                hfc,
                is_onset,
                freq_hz: None,
                midi_pitch: None,
                nearest_midi: None,
                cents_offset: 0.0,
                confidence: 0.0,
                active_window_samples: 0,
            };
        }

        // Select post-onset slice inside the rolling window to avoid pre-onset bleed/silence.
        let active_len = self.samples_since_onset.clamp(hop, win);
        let start = win - active_len;

        // Adaptive hop stride:
        // - Always run full MPM on every 64-sample hop during the first ~28ms after an onset
        //   or whenever pitch is not yet confidently locked (guarantees < 15 ms lock latency!).
        // - During steady locked sustain, evaluate full MPM every `sustain_hop_stride` hops
        //   (e.g., every 256 samples = 5.33 ms = 187.5 Hz update rate, still 6x faster than 30fps).
        let stride = self.config.sustain_hop_stride.max(1);
        let in_steady_sustain = !is_onset
            && self.samples_since_onset >= win + 256
            && self.last_freq_hz.is_some()
            && self.last_confidence >= self.config.clarity_threshold;

        let (freq_hz, confidence) = if in_steady_sustain && self.sustain_hops_since_eval + 1 < stride {
            self.sustain_hops_since_eval += 1;
            (self.last_freq_hz, self.last_confidence)
        } else {
            self.sustain_hops_since_eval = 0;
            let res = self.estimate_pitch_mpm(start, active_len);
            self.last_freq_hz = res.0;
            self.last_confidence = res.1;
            res
        };

        let (midi_pitch, nearest_midi, cents_offset) = match freq_hz {
            Some(f) => {
                let midi = freq_to_midi(f);
                let nearest = midi.round().clamp(0.0, 127.0) as u8;
                let cents = (midi - nearest as f32) * 100.0;
                (Some(midi), Some(nearest), cents)
            }
            None => (None, None, 0.0),
        };

        PitchFrame {
            timestamp_sec,
            rms,
            hfc,
            is_onset,
            freq_hz,
            midi_pitch,
            nearest_midi,
            cents_offset,
            confidence,
            active_window_samples: active_len,
        }
    }

    /// McLeod Pitch Method (NSDF) pitch estimator over `&self.window[start .. start + len]`.
    /// Uses FFT-accelerated linear autocorrelation for `len > 256` and tight contiguous
    /// zero-mean dot products for short early post-onset windows (`len <= 256`).
    fn estimate_pitch_mpm(&mut self, start: usize, len: usize) -> (Option<f32>, f32) {
        let sr = self.config.sample_rate as f32;
        let tau_min = (sr / self.config.max_freq_hz).floor().max(2.0) as usize;
        let max_lag_for_freq = (sr / self.config.min_freq_hz).ceil() as usize;
        let max_lag_for_len = len.saturating_sub(self.config.min_overlap_samples);
        let tau_max = max_lag_for_freq.min(max_lag_for_len);

        if tau_max <= tau_min + 2 {
            return (None, 0.0);
        }

        // Remove DC offset into reusable `centered[..len]` buffer and accumulate total energy.
        let mut sum = 0.0_f32;
        for &v in &self.window[start..start + len] {
            sum += v;
        }
        let mean = sum / len as f32;

        let mut total_sq = 0.0_f32;
        for (dst, &src) in self.centered[..len]
            .iter_mut()
            .zip(&self.window[start..start + len])
        {
            let d = src - mean;
            *dst = d;
            total_sq += d * d;
        }
        if total_sq < 1e-8 {
            return (None, 0.0);
        }

        // Compute linear autocorrelation acf[0..=tau_max].
        if len <= 256 {
            let x = &self.centered[..len];
            self.acf_buf[0] = total_sq;
            for tau in 1..=tau_max {
                let count = len - tau;
                let s0 = &x[..count];
                let s1 = &x[tau..tau + count];
                let mut acf = 0.0_f32;
                for i in 0..count {
                    acf += s0[i] * s1[i];
                }
                self.acf_buf[tau] = acf;
            }
        } else if len + tau_max <= self.fft_small.real_len() {
            self.fft_small
                .autocorrelate(&self.centered[..len], tau_max, &mut self.acf_buf);
        } else {
            self.fft_full
                .autocorrelate(&self.centered[..len], tau_max, &mut self.acf_buf);
        }

        // Normalize into NSDF(tau) = 2 * acf[tau] / (energy_prefix + energy_suffix) in O(tau_max).
        self.nsdf[0] = 1.0;
        let mut energy_prefix = total_sq;
        let mut energy_suffix = total_sq;
        let x = &self.centered[..len];

        for tau in 1..=tau_max {
            let dropped_end = x[len - tau];
            let dropped_start = x[tau - 1];
            energy_prefix -= dropped_end * dropped_end;
            energy_suffix -= dropped_start * dropped_start;
            let denom = energy_prefix + energy_suffix;

            if denom <= 1e-9 {
                self.nsdf[tau] = 0.0;
            } else {
                self.nsdf[tau] = (2.0 * self.acf_buf[tau] / denom).clamp(-1.0, 1.0);
            }
        }

        // Peak picking (McLeod & Wyvill 2005) using reusable `key_maxima` buffer (zero alloc):
        // Find key maxima (highest positive peak in each positive lobe after the first negative zero-crossing).
        self.key_maxima.clear();
        let mut seen_negative = false;
        let mut in_positive_lobe = false;
        let mut lobe_best_tau = 0usize;
        let mut lobe_best_val = f32::NEG_INFINITY;

        for tau in 1..=tau_max {
            let val = self.nsdf[tau];
            if !seen_negative {
                if val <= 0.0 {
                    seen_negative = true;
                }
                continue;
            }
            if val > 0.0 {
                if !in_positive_lobe {
                    in_positive_lobe = true;
                    lobe_best_tau = tau;
                    lobe_best_val = val;
                } else if val > lobe_best_val {
                    lobe_best_tau = tau;
                    lobe_best_val = val;
                }
            } else if in_positive_lobe {
                if lobe_best_tau >= tau_min {
                    self.key_maxima.push((lobe_best_tau, lobe_best_val));
                }
                in_positive_lobe = false;
            }
        }
        // Close trailing positive lobe if it peaked strictly inside (tau_min..tau_max).
        if in_positive_lobe
            && lobe_best_tau >= tau_min
            && lobe_best_tau < tau_max
            && self.nsdf[lobe_best_tau] >= self.nsdf[lobe_best_tau - 1]
            && self.nsdf[lobe_best_tau] >= self.nsdf[lobe_best_tau + 1]
        {
            self.key_maxima.push((lobe_best_tau, lobe_best_val));
        }

        if self.key_maxima.is_empty() {
            return (None, 0.0);
        }

        let max_clarity = self
            .key_maxima
            .iter()
            .map(|&(_, v)| v)
            .fold(0.0_f32, f32::max);
        if max_clarity < self.config.clarity_threshold {
            return (None, max_clarity.max(0.0));
        }

        let cutoff = self.config.mpm_peak_ratio * max_clarity;
        let &(best_tau, best_val) = self
            .key_maxima
            .iter()
            .find(|&&(_, v)| v >= cutoff)
            .unwrap_or(&self.key_maxima[0]);

        // Parabolic interpolation around `best_tau` for sub-sample precision (< 1 cent).
        let refined_tau = if best_tau > 1 && best_tau < tau_max {
            let y_m = self.nsdf[best_tau - 1] as f64;
            let y_0 = self.nsdf[best_tau] as f64;
            let y_p = self.nsdf[best_tau + 1] as f64;
            let denom = 2.0 * (y_m - 2.0 * y_0 + y_p);
            if denom.abs() > 1e-12 {
                let delta = ((y_m - y_p) / denom).clamp(-0.5, 0.5);
                best_tau as f64 + delta
            } else {
                best_tau as f64
            }
        } else {
            best_tau as f64
        };

        let freq_hz = (self.config.sample_rate as f64 / refined_tau) as f32;
        if freq_hz < self.config.min_freq_hz || freq_hz > self.config.max_freq_hz {
            return (None, best_val);
        }

        (Some(freq_hz), best_val)
    }
}

/// Convert frequency in Hz to continuous MIDI pitch (`A4 = 440 Hz -> 69.0`).
#[inline]
pub fn freq_to_midi(freq_hz: f32) -> f32 {
    69.0 + 12.0 * (freq_hz / 440.0).log2()
}

/// Convert MIDI note number (possibly fractional) to frequency in Hz.
#[inline]
pub fn midi_to_freq(midi: f32) -> f32 {
    440.0 * 2.0_f32.powf((midi - 69.0) / 12.0)
}

/// Signed pitch error in cents between estimated and ground-truth frequencies.
#[inline]
pub fn pitch_error_cents(est_hz: f32, gt_hz: f32) -> f32 {
    1200.0 * (est_hz / gt_hz).log2()
}
