use fretsight_geom::{GuitarProfile, NUM_STRINGS};

use crate::types::{ActiveNote, CandidatePosition, HandZone, PitchObservation};

/// Hyperparameters for the audio-visual fretboard disambiguation cost function `J(s, f)`.
#[derive(Debug, Clone, Copy)]
pub struct FusionConfig {
    /// Weight on visual hand-zone quadratic distance `((f - f_hand) / sigma_hand)^2`.
    pub w_vis: f32,
    /// Weight on temporal biomechanical smoothness `|f - f_prev| + 1.5 * |s - s_prev|`.
    pub w_smooth: f32,
    /// Weight on ergonomic stretch / neck-position prior `stretch_cost(s, f)`.
    pub w_pos: f32,
    /// Prior penalty for open strings (`f == 0`) when the hand is up the neck (`f_hand >= 4.5`).
    /// Scaled relative to `w_vis` so any fretted candidate within ~1.6 sigma of `f_hand` wins,
    /// while an open string still wins cleanly when no fretted candidate lies near `f_hand`.
    pub open_string_prior: f32,
    /// Floor for `sigma_hand` (in frets) to keep quadratic visual cost well-conditioned under noisy boxes.
    pub min_sigma_frets: f32,
    /// Minimum vision confidence required to use `HandZone` (otherwise falls back to audio-only smoothness).
    pub min_hand_confidence: f32,
    /// Typical ergonomic hand reach half-span (in frets) before extra stretch penalty applies.
    pub comfort_half_span_frets: f32,
    /// Maximum consecutive steps to coast the last valid `HandZone` (with inflated sigma and
    /// decayed confidence) when the hand detector drops a frame.
    pub max_hand_coast_steps: usize,
    /// Default lookahead horizon (in note events / frames) for offline lookahead Viterbi mode.
    pub default_viterbi_lookahead: usize,
}

impl Default for FusionConfig {
    fn default() -> Self {
        Self {
            w_vis: 2.2,
            w_smooth: 0.25,
            w_pos: 0.18,
            open_string_prior: 6.0,
            min_sigma_frets: 1.5,
            min_hand_confidence: 0.25,
            comfort_half_span_frets: 2.2,
            max_hand_coast_steps: 3,
            default_viterbi_lookahead: 3,
        }
    }
}

/// Enumerate all valid `(string, fret)` fretboard positions on `profile` whose pitch equals `midi_pitch`:
/// `C(p_t) = { (s, f) | open_midi[s] + f == p_t, 0 <= f <= num_frets }`.
pub fn enumerate_candidates(profile: &GuitarProfile, midi_pitch: u8) -> Vec<CandidatePosition> {
    let mut out = Vec::with_capacity(NUM_STRINGS);
    for s in 0..NUM_STRINGS {
        let open = profile.tuning_midi[s];
        if midi_pitch >= open {
            let fret = midi_pitch - open;
            if fret <= profile.num_frets {
                out.push(CandidatePosition {
                    string: s as u8,
                    fret,
                });
            }
        }
    }
    out
}

/// Audio-visual fretboard disambiguation solver combining visual hand-zone estimation,
/// temporal smoothness, ergonomic stretch cost, and optional K-frame lookahead Viterbi decoding.
#[derive(Debug, Clone)]
pub struct FretboardSolver {
    profile: GuitarProfile,
    config: FusionConfig,
    prev_state: Option<CandidatePosition>,
    last_hand: Option<HandZone>,
    hand_missed_steps: usize,
}

impl FretboardSolver {
    pub fn new(profile: GuitarProfile, config: FusionConfig) -> Self {
        Self {
            profile,
            config,
            prev_state: None,
            last_hand: None,
            hand_missed_steps: 0,
        }
    }

    pub fn profile(&self) -> &GuitarProfile {
        &self.profile
    }

    pub fn config(&self) -> FusionConfig {
        self.config
    }

    pub fn reset(&mut self) {
        self.prev_state = None;
        self.last_hand = None;
        self.hand_missed_steps = 0;
    }

    pub fn previous_state(&self) -> Option<CandidatePosition> {
        self.prev_state
    }

    /// Filter incoming `HandZone` with innovation-gated EMA smoothing (suppresses single-frame
    /// hand-box jitter while snapping immediately on genuine neck position shifts) and short
    /// uncertainty-inflated coasting across transient hand-detector dropouts.
    fn filter_hand_zone(&mut self, incoming: Option<HandZone>) -> Option<HandZone> {
        let valid = incoming.filter(|h| h.confidence >= self.config.min_hand_confidence);
        match valid {
            Some(hz) => {
                self.hand_missed_steps = 0;
                let filtered = match self.last_hand {
                    Some(prev) => {
                        let jump = (hz.center_fret - prev.center_fret).abs();
                        // Small jitter (< 2.5 frets): smooth gently; real position shift (>= 2.5): snap!
                        let alpha = if jump < 2.5 { 0.45 } else { 0.92 };
                        let center = prev.center_fret + alpha * (hz.center_fret - prev.center_fret);
                        let sigma = prev.sigma_frets + alpha * (hz.sigma_frets - prev.sigma_frets);
                        HandZone {
                            center_fret: center,
                            sigma_frets: sigma,
                            min_fret: (center - sigma).max(0.0),
                            max_fret: center + sigma,
                            confidence: hz.confidence,
                        }
                    }
                    None => hz,
                };
                self.last_hand = Some(filtered);
                Some(filtered)
            }
            None => {
                let prev = self.last_hand?;
                self.hand_missed_steps += 1;
                if self.hand_missed_steps > self.config.max_hand_coast_steps {
                    self.last_hand = None;
                    return None;
                }
                let inflate = 1.0 + 0.25 * self.hand_missed_steps as f32;
                let decay = 0.80_f32.powi(self.hand_missed_steps as i32);
                Some(HandZone {
                    center_fret: prev.center_fret,
                    sigma_frets: prev.sigma_frets * inflate,
                    min_fret: (prev.center_fret - prev.sigma_frets * inflate).max(0.0),
                    max_fret: prev.center_fret + prev.sigma_frets * inflate,
                    confidence: prev.confidence * decay,
                })
            }
        }
    }

    /// Unary emission cost for candidate `(s, f)` given an optional visual `HandZone`.
    pub fn emission_cost(&self, cand: CandidatePosition, hand_zone: Option<HandZone>) -> f32 {
        let active_hand = hand_zone.filter(|h| h.confidence >= self.config.min_hand_confidence);

        if cand.fret == 0 {
            // Open string: low prior in open position (frets 0..2.5), ramping smoothly to
            // `open_string_prior` up the neck so fretted candidates inside the active hand box win
            // while open strings still win cleanly when no fretted note is near `f_hand`.
            return match active_hand {
                Some(h) => {
                    let t = ((h.center_fret - 2.5) / 2.0).clamp(0.0, 1.0);
                    let open_pos_cost = 0.55;
                    open_pos_cost + t * (self.config.open_string_prior - open_pos_cost)
                }
                None => self.config.open_string_prior * 0.4,
            };
        }

        let vis_cost = match active_hand {
            Some(h) => {
                let sigma = h.sigma_frets.max(self.config.min_sigma_frets);
                let z = (cand.fret as f32 - h.center_fret) / sigma;
                self.config.w_vis * h.confidence * (z * z)
            }
            None => 0.0,
        };

        let stretch = self.stretch_cost(cand, active_hand);
        vis_cost + self.config.w_pos * stretch
    }

    /// Ergonomic stretch / neck-position cost:
    /// - Mild penalty beyond comfortable 4-fret hand span when `hand_zone` is available.
    /// - Gentle preference for lower-middle playable neck positions (frets 1..15) over extreme upper frets
    ///   when visual evidence is absent.
    fn stretch_cost(&self, cand: CandidatePosition, hand_zone: Option<HandZone>) -> f32 {
        let fret = cand.fret as f32;
        let hand_stretch = match hand_zone {
            Some(h) => {
                let excess = ((fret - h.center_fret).abs() - self.config.comfort_half_span_frets)
                    .max(0.0);
                excess * excess * 0.6
            }
            None => 0.0,
        };
        let high_bass_penalty = if cand.fret > 14 && cand.string <= 1 {
            0.25 * (cand.fret - 14) as f32
        } else {
            0.0
        };
        let mild_neck_prior = 0.03 * fret;
        hand_stretch + high_bass_penalty + mild_neck_prior
    }

    /// Temporal transition smoothness cost `w_smooth * (|f - f_prev| + 1.5 * |s - s_prev|)`.
    /// When transitioning to/from an open string (`f == 0`), the fretting hand does not have to
    /// travel down to fret 0, so only the string-crossing penalty `1.5 * |s - s_prev|` applies.
    pub fn transition_cost(&self, prev: CandidatePosition, next: CandidatePosition) -> f32 {
        let string_diff = (next.string as i32 - prev.string as i32).abs() as f32;
        let fret_diff = if prev.fret == 0 || next.fret == 0 {
            0.0
        } else {
            (next.fret as i32 - prev.fret as i32).abs() as f32
        };
        self.config.w_smooth * (fret_diff + 1.5 * string_diff)
    }

    /// Total single-frame cost `J(s, f)` matching `SPEC.md` Section 4.2.
    pub fn candidate_cost(
        &self,
        cand: CandidatePosition,
        hand_zone: Option<HandZone>,
        prev: Option<CandidatePosition>,
    ) -> f32 {
        let emit = self.emission_cost(cand, hand_zone);
        let trans = prev.map_or(0.0, |p| self.transition_cost(p, cand));
        emit + trans
    }

    /// Online single-step solver: filters `hand_zone`, picks `argmin J(s, f)`, and updates state.
    pub fn solve_step(
        &mut self,
        obs: PitchObservation,
        hand_zone: Option<HandZone>,
    ) -> Option<ActiveNote> {
        let effective_hand = self.filter_hand_zone(hand_zone);
        let candidates = enumerate_candidates(&self.profile, obs.midi_pitch);
        if candidates.is_empty() {
            return None;
        }

        let mut best_cand = candidates[0];
        let mut best_cost = f32::INFINITY;
        for &cand in &candidates {
            let cost = self.candidate_cost(cand, effective_hand, self.prev_state);
            if cost < best_cost {
                best_cost = cost;
                best_cand = cand;
            }
        }

        self.prev_state = Some(best_cand);
        Some(ActiveNote {
            string: best_cand.string,
            fret: best_cand.fret,
            midi_pitch: obs.midi_pitch,
            confidence: obs.confidence,
            cents_bend: obs.cents_bend,
            cost: best_cost,
        })
    }

    /// Offline / sliding-window `lookahead`-frame Viterbi solver (default `lookahead = 3` per `SPEC.md`).
    ///
    /// At each step `t`, solves exact dynamic programming over `[t, min(t + lookahead, T))`
    /// conditioned on the committed previous state `(s_{t-1}, f_{t-1})`, then commits the optimal
    /// `(s_t, f_t)` along the minimum-cost lookahead path.
    ///
    /// Passing `lookahead >= sequence.len()` yields exact global Viterbi decoding over the full clip.
    pub fn solve_viterbi_lookahead(
        &self,
        sequence: &[(PitchObservation, Option<HandZone>)],
        lookahead: usize,
    ) -> Vec<Option<ActiveNote>> {
        let horizon = lookahead.max(1);
        let total = sequence.len();
        let mut results = Vec::with_capacity(total);
        let mut committed_prev: Option<CandidatePosition> = None;

        // Pre-filter hand zones causally (matching online filtering & dropout coasting).
        let mut hand_tracker = Self::new(self.profile.clone(), self.config);
        let filtered_hands: Vec<Option<HandZone>> = sequence
            .iter()
            .map(|&(_, hz)| hand_tracker.filter_hand_zone(hz))
            .collect();

        for t in 0..total {
            let end = (t + horizon).min(total);
            let window = &sequence[t..end];
            let hz_window = &filtered_hands[t..end];

            // Build candidate trellis for the lookahead window (skipping unplayable MIDI pitches).
            let mut step_cands: Vec<(usize, Vec<CandidatePosition>)> = Vec::with_capacity(window.len());
            for (offset, &(obs, _)) in window.iter().enumerate() {
                let cands = enumerate_candidates(&self.profile, obs.midi_pitch);
                if !cands.is_empty() {
                    step_cands.push((offset, cands));
                }
            }

            // If current frame `t` has no valid fretboard candidates, emit None.
            let Some(&(first_offset, ref first_cands)) = step_cands.first() else {
                results.push(None);
                continue;
            };
            if first_offset != 0 {
                results.push(None);
                continue;
            }

            // Dynamic programming over the trellis.
            // dp[k][i] = min cost to reach candidate `i` at trellis layer `k`.
            // first_choice[k][i] = index in layer 0 (`first_cands`) on the optimal path to `(k, i)`.
            let mut dp: Vec<f32> = first_cands
                .iter()
                .map(|&c| self.candidate_cost(c, hz_window[0], committed_prev))
                .collect();
            let mut first_choice: Vec<usize> = (0..first_cands.len()).collect();

            for layer in 1..step_cands.len() {
                let (offset, ref curr_cands) = step_cands[layer];
                let (_, ref prev_cands) = step_cands[layer - 1];
                let hz = hz_window[offset];

                let mut next_dp = vec![f32::INFINITY; curr_cands.len()];
                let mut next_first = vec![0usize; curr_cands.len()];

                for (ci, &curr) in curr_cands.iter().enumerate() {
                    let emit = self.emission_cost(curr, hz);
                    for (pi, &prev) in prev_cands.iter().enumerate() {
                        let score = dp[pi] + self.transition_cost(prev, curr) + emit;
                        if score < next_dp[ci] {
                            next_dp[ci] = score;
                            next_first[ci] = first_choice[pi];
                        }
                    }
                }
                dp = next_dp;
                first_choice = next_first;
            }

            // Pick minimum-cost terminal state in the lookahead window and commit its step-0 decision.
            let mut best_end_idx = 0usize;
            let mut best_end_cost = f32::INFINITY;
            for (i, &c) in dp.iter().enumerate() {
                if c < best_end_cost {
                    best_end_cost = c;
                    best_end_idx = i;
                }
            }

            let chosen_idx = first_choice[best_end_idx];
            let chosen = first_cands[chosen_idx];
            let immediate_cost = self.candidate_cost(chosen, hz_window[0], committed_prev);
            committed_prev = Some(chosen);

            let obs = window[0].0;
            results.push(Some(ActiveNote {
                string: chosen.string,
                fret: chosen.fret,
                midi_pitch: obs.midi_pitch,
                confidence: obs.confidence,
                cents_bend: obs.cents_bend,
                cost: immediate_cost,
            }));
        }

        results
    }
}
