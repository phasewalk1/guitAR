//! Interactive live-mode controller state machine (`1`–`9` scales, `R`/`Shift+R` root cycle,
//! `K` Kalman ablation toggle, `F` Fusion vs. Audio-Only toggle, `Space` live `.mp4` recording).

use fretsight_geom::{generate_scale_notes, GuitarProfile, PitchClass, ScaleKind, ScaleNote};
use serde::Serialize;

/// Interactive hotkey / control commands supported by `LiveController`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LiveCommand {
    /// Hotkeys `1`–`9`: select one of the 9 canonical musical scale presets.
    SelectScalePreset(u8),
    /// `r`: advance root pitch class ascending (`C -> C# -> ... -> B -> C`).
    CycleRootNext,
    /// `R` / `Shift+R`: cycle root pitch class descending (`C -> B -> ... -> C# -> C`).
    CycleRootPrev,
    /// `k` / `K`: toggle Constant-Velocity Kalman smoother on/off (instant jitter ablation).
    ToggleKalman,
    /// `f` / `F`: toggle Audio-Visual Sensor Fusion vs. Audio-Only mode live.
    ToggleFusion,
    /// `Space`: toggle live `.mp4` demo recording on/off.
    ToggleRecording,
}

impl LiveCommand {
    /// Parse a single key character or named control token into a `LiveCommand`.
    ///
    /// Note that `"r"` (lowercase) cycles root forward while `"R"` (uppercase / `Shift+R`)
    /// cycles root backward.
    pub fn parse(raw: &str) -> Option<Self> {
        if raw == " " {
            return Some(Self::ToggleRecording);
        }
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return None;
        }
        // Preserve case distinction for `r` vs `R` before normalizing aliases.
        if trimmed == "r" {
            return Some(Self::CycleRootNext);
        }
        if trimmed == "R" {
            return Some(Self::CycleRootPrev);
        }
        if trimmed.len() == 1 {
            let b = trimmed.as_bytes()[0];
            if (b'1'..=b'9').contains(&b) {
                return Some(Self::SelectScalePreset(b - b'0'));
            }
        }

        let lower = trimmed.to_ascii_lowercase();
        if let Some(rest) = lower.strip_prefix("scale:") {
            let num: u8 = rest.parse().ok()?;
            if (1..=9).contains(&num) {
                return Some(Self::SelectScalePreset(num));
            }
            return None;
        }

        match lower.as_str() {
            "root_next" | "next_root" => Some(Self::CycleRootNext),
            "shift+r" | "root_prev" | "prev_root" => Some(Self::CycleRootPrev),
            "k" | "kalman" | "toggle_kalman" => Some(Self::ToggleKalman),
            "f" | "fusion" | "toggle_fusion" => Some(Self::ToggleFusion),
            "space" | "rec" | "record" | "toggle_record" => Some(Self::ToggleRecording),
            _ => None,
        }
    }
}

/// Structured state transition emitted whenever `LiveController` processes a command.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LiveEvent {
    ScaleChanged {
        preset: u8,
        root: PitchClass,
        scale_kind: ScaleKind,
        label: String,
    },
    KalmanToggled(bool),
    FusionToggled(bool),
    RecordingStarted {
        take: u32,
    },
    RecordingStopped {
        take: u32,
    },
}

/// Compact per-frame live telemetry status serialized back to interactive frontends (`scripts/run_live.py`).
#[derive(Debug, Clone, Serialize)]
pub struct LiveStatus {
    pub frame_idx: usize,
    pub fps: f64,
    pub infer_ms: f64,
    pub hand_ms: f64,
    pub audio_ms: f64,
    pub render_ms: f64,
    pub tracked: bool,
    pub coasting: bool,
    pub reproj_px: Option<f64>,
    pub scale_preset: u8,
    pub root: &'static str,
    pub scale: &'static str,
    pub scale_label: String,
    pub kalman_enabled: bool,
    pub fusion_enabled: bool,
    pub recording: bool,
    pub recording_take: u32,
    pub active_note: Option<String>,
}

/// Interactive live-mode state machine driving scale selection, root cycling,
/// real-time Kalman/Fusion ablation toggles, and `.mp4` demo recording state.
pub struct LiveController {
    profile: GuitarProfile,
    root: PitchClass,
    scale_kind: ScaleKind,
    scale_notes: Vec<ScaleNote>,
    scale_label: String,
    kalman_enabled: bool,
    fusion_enabled: bool,
    recording: bool,
    recording_take: u32,
}

impl LiveController {
    pub fn new(profile: GuitarProfile, root: PitchClass, scale_kind: ScaleKind) -> Self {
        let scale_notes = generate_scale_notes(&profile, root, scale_kind);
        let scale_label = format!("{} {}", root.name(), scale_kind.display_name());
        Self {
            profile,
            root,
            scale_kind,
            scale_notes,
            scale_label,
            kalman_enabled: true,
            fusion_enabled: true,
            recording: false,
            recording_take: 0,
        }
    }

    pub fn profile(&self) -> &GuitarProfile {
        &self.profile
    }

    pub fn root(&self) -> PitchClass {
        self.root
    }

    pub fn scale_kind(&self) -> ScaleKind {
        self.scale_kind
    }

    /// 1-based hotkey preset index (`1..=9`) for the currently active scale kind.
    pub fn scale_preset_number(&self) -> u8 {
        ScaleKind::ALL_PRESETS
            .iter()
            .position(|&k| k == self.scale_kind)
            .map(|idx| (idx + 1) as u8)
            .unwrap_or(1)
    }

    pub fn scale_notes(&self) -> &[ScaleNote] {
        &self.scale_notes
    }

    pub fn scale_label(&self) -> &str {
        &self.scale_label
    }

    pub fn kalman_enabled(&self) -> bool {
        self.kalman_enabled
    }

    pub fn fusion_enabled(&self) -> bool {
        self.fusion_enabled
    }

    pub fn is_recording(&self) -> bool {
        self.recording
    }

    pub fn recording_take(&self) -> u32 {
        self.recording_take
    }

    pub fn set_kalman_enabled(&mut self, enabled: bool) {
        self.kalman_enabled = enabled;
    }

    pub fn set_fusion_enabled(&mut self, enabled: bool) {
        self.fusion_enabled = enabled;
    }

    /// Compact HUD badge string shown when non-default ablation modes are toggled live.
    pub fn mode_tag(&self) -> Option<String> {
        match (self.kalman_enabled, self.fusion_enabled) {
            (true, true) => None,
            (false, true) => Some("KF:OFF".to_string()),
            (true, false) => Some("AUD-ONLY".to_string()),
            (false, false) => Some("KF:OFF AUD-ONLY".to_string()),
        }
    }

    /// Apply a raw key/command token (may contain comma/newline-separated tokens).
    pub fn apply_key_sequence(&mut self, raw: &str) -> Vec<LiveEvent> {
        let mut events = Vec::new();
        // Special case: a single literal space means ToggleRecording.
        if raw == " " {
            if let Some(ev) = self.apply_key(" ") {
                events.push(ev);
            }
            return events;
        }
        for tok in raw.split([',', ';', '\n']) {
            if let Some(ev) = self.apply_key(tok) {
                events.push(ev);
            }
        }
        events
    }

    /// Apply a single key/command string if recognized.
    pub fn apply_key(&mut self, key: &str) -> Option<LiveEvent> {
        let cmd = LiveCommand::parse(key)?;
        self.apply_command(cmd)
    }

    /// Apply a parsed `LiveCommand`, updating scale notes and controller state atomically.
    pub fn apply_command(&mut self, cmd: LiveCommand) -> Option<LiveEvent> {
        match cmd {
            LiveCommand::SelectScalePreset(num) => {
                let kind = ScaleKind::from_preset_number(num)?;
                self.scale_kind = kind;
                self.rebuild_scale();
                Some(LiveEvent::ScaleChanged {
                    preset: num,
                    root: self.root,
                    scale_kind: self.scale_kind,
                    label: self.scale_label.clone(),
                })
            }
            LiveCommand::CycleRootNext => {
                self.root = self.root.next();
                self.rebuild_scale();
                Some(LiveEvent::ScaleChanged {
                    preset: self.scale_preset_number(),
                    root: self.root,
                    scale_kind: self.scale_kind,
                    label: self.scale_label.clone(),
                })
            }
            LiveCommand::CycleRootPrev => {
                self.root = self.root.prev();
                self.rebuild_scale();
                Some(LiveEvent::ScaleChanged {
                    preset: self.scale_preset_number(),
                    root: self.root,
                    scale_kind: self.scale_kind,
                    label: self.scale_label.clone(),
                })
            }
            LiveCommand::ToggleKalman => {
                self.kalman_enabled = !self.kalman_enabled;
                Some(LiveEvent::KalmanToggled(self.kalman_enabled))
            }
            LiveCommand::ToggleFusion => {
                self.fusion_enabled = !self.fusion_enabled;
                Some(LiveEvent::FusionToggled(self.fusion_enabled))
            }
            LiveCommand::ToggleRecording => {
                if !self.recording {
                    self.recording = true;
                    self.recording_take += 1;
                    Some(LiveEvent::RecordingStarted {
                        take: self.recording_take,
                    })
                } else {
                    self.recording = false;
                    Some(LiveEvent::RecordingStopped {
                        take: self.recording_take,
                    })
                }
            }
        }
    }

    fn rebuild_scale(&mut self) {
        self.scale_notes = generate_scale_notes(&self.profile, self.root, self.scale_kind);
        self.scale_label = format!("{} {}", self.root.name(), self.scale_kind.display_name());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_live_controller_all_nine_scale_hotkeys() {
        let profile = GuitarProfile::epiphone_lp_junior();
        let mut ctrl = LiveController::new(profile, PitchClass::A, ScaleKind::MinorPentatonic);
        assert_eq!(ctrl.scale_preset_number(), 1);
        assert_eq!(ctrl.scale_label(), "A Minor Pentatonic");

        let expected = [
            (1, ScaleKind::MinorPentatonic, "A Minor Pentatonic"),
            (2, ScaleKind::MajorPentatonic, "A Major Pentatonic"),
            (3, ScaleKind::NaturalMinor, "A Natural Minor"),
            (4, ScaleKind::Major, "A Major"),
            (5, ScaleKind::Dorian, "A Dorian"),
            (6, ScaleKind::Blues, "A Blues"),
            (7, ScaleKind::Phrygian, "A Phrygian"),
            (8, ScaleKind::Lydian, "A Lydian"),
            (9, ScaleKind::Mixolydian, "A Mixolydian"),
        ];

        for (hotkey, kind, label) in expected {
            let key_str = hotkey.to_string();
            let ev = ctrl.apply_key(&key_str).expect("valid preset hotkey");
            assert_eq!(
                ev,
                LiveEvent::ScaleChanged {
                    preset: hotkey,
                    root: PitchClass::A,
                    scale_kind: kind,
                    label: label.to_string(),
                }
            );
            assert_eq!(ctrl.scale_kind(), kind);
            assert_eq!(ctrl.scale_preset_number(), hotkey);
            assert_eq!(ctrl.scale_label(), label);
            assert!(!ctrl.scale_notes().is_empty());
            // Verify root notes are flagged properly on every preset.
            assert!(ctrl.scale_notes().iter().any(|n| n.is_root && n.midi % 12 == 9));
        }

        // Invalid preset numbers ignored cleanly.
        assert!(ctrl.apply_key("0").is_none());
        assert!(ctrl.apply_key("scale:10").is_none());
    }

    #[test]
    fn test_live_controller_root_cycling_forward_and_backward() {
        let profile = GuitarProfile::epiphone_lp_junior();
        let mut ctrl = LiveController::new(profile, PitchClass::C, ScaleKind::Major);

        // Cycle forward `r` across all 12 pitch classes and wrap back to C.
        for expected_pc in PitchClass::ALL.iter().skip(1).chain(std::iter::once(&PitchClass::C)) {
            let ev = ctrl.apply_key("r").expect("r cycles root next");
            assert!(matches!(ev, LiveEvent::ScaleChanged { root, .. } if root == *expected_pc));
            assert_eq!(ctrl.root(), *expected_pc);
        }

        // Cycle backward with `R` and `Shift+R`: C -> B -> A#.
        ctrl.apply_key("R").expect("R cycles root prev");
        assert_eq!(ctrl.root(), PitchClass::B);
        ctrl.apply_key("Shift+R").expect("Shift+R cycles root prev");
        assert_eq!(ctrl.root(), PitchClass::As);
        assert_eq!(ctrl.scale_label(), "A# Major");
    }

    #[test]
    fn test_live_controller_ablation_and_recording_toggles() {
        let profile = GuitarProfile::epiphone_lp_junior();
        let mut ctrl = LiveController::new(profile, PitchClass::A, ScaleKind::MinorPentatonic);

        assert!(ctrl.kalman_enabled());
        assert!(ctrl.fusion_enabled());
        assert!(!ctrl.is_recording());
        assert_eq!(ctrl.mode_tag(), None);

        // Toggle Kalman off (`k`) -> mode_tag reflects KF:OFF.
        assert_eq!(ctrl.apply_key("k"), Some(LiveEvent::KalmanToggled(false)));
        assert!(!ctrl.kalman_enabled());
        assert_eq!(ctrl.mode_tag().as_deref(), Some("KF:OFF"));

        // Toggle Fusion off (`f`) -> mode_tag reflects both KF:OFF and AUD-ONLY.
        assert_eq!(ctrl.apply_key("f"), Some(LiveEvent::FusionToggled(false)));
        assert!(!ctrl.fusion_enabled());
        assert_eq!(ctrl.mode_tag().as_deref(), Some("KF:OFF AUD-ONLY"));

        // Re-enable Kalman (`K`) -> only AUD-ONLY remains.
        assert_eq!(ctrl.apply_key("K"), Some(LiveEvent::KalmanToggled(true)));
        assert_eq!(ctrl.mode_tag().as_deref(), Some("AUD-ONLY"));

        // Re-enable Fusion (`F`) -> back to clean default HUD.
        assert_eq!(ctrl.apply_key("F"), Some(LiveEvent::FusionToggled(true)));
        assert_eq!(ctrl.mode_tag(), None);

        // Toggle recording with literal Space and named `"space"` alias.
        assert_eq!(
            ctrl.apply_key(" "),
            Some(LiveEvent::RecordingStarted { take: 1 })
        );
        assert!(ctrl.is_recording());
        assert_eq!(ctrl.recording_take(), 1);

        assert_eq!(
            ctrl.apply_key("space"),
            Some(LiveEvent::RecordingStopped { take: 1 })
        );
        assert!(!ctrl.is_recording());

        assert_eq!(
            ctrl.apply_key("rec"),
            Some(LiveEvent::RecordingStarted { take: 2 })
        );
        assert_eq!(ctrl.recording_take(), 2);
    }
}
