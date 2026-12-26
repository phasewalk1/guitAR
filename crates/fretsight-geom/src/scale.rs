use std::str::FromStr;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::profile::{GuitarProfile, NUM_STRINGS};

#[derive(Debug, Error)]
pub enum ScaleError {
    #[error("unrecognized pitch class: {0}")]
    InvalidPitchClass(String),
    #[error("unrecognized scale kind: {0}")]
    InvalidScaleKind(String),
    #[error("invalid scale specification '{0}' (expected e.g. 'A minor pentatonic')")]
    InvalidScaleSpec(String),
}

/// Twelve-tone equal-temperament pitch class (`C = 0` .. `B = 11`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum PitchClass {
    C = 0,
    Cs = 1,
    D = 2,
    Ds = 3,
    E = 4,
    F = 5,
    Fs = 6,
    G = 7,
    Gs = 8,
    A = 9,
    As = 10,
    B = 11,
}

impl PitchClass {
    /// All 12 chromatic pitch classes in ascending semitone order (`C` through `B`).
    pub const ALL: [Self; 12] = [
        Self::C,
        Self::Cs,
        Self::D,
        Self::Ds,
        Self::E,
        Self::F,
        Self::Fs,
        Self::G,
        Self::Gs,
        Self::A,
        Self::As,
        Self::B,
    ];

    #[inline]
    pub fn semitone(self) -> u8 {
        self as u8
    }

    #[inline]
    pub fn from_semitone(semitone: u8) -> Self {
        Self::from_midi(semitone)
    }

    /// Next chromatic pitch class ascending (`C -> C# -> ... -> B -> C`).
    #[inline]
    pub fn next(self) -> Self {
        Self::from_midi((self as u8 + 1) % 12)
    }

    /// Previous chromatic pitch class descending (`C -> B -> ... -> C# -> C`).
    #[inline]
    pub fn prev(self) -> Self {
        Self::from_midi((self as u8 + 11) % 12)
    }

    #[inline]
    pub fn from_midi(midi: u8) -> Self {
        match midi % 12 {
            0 => Self::C,
            1 => Self::Cs,
            2 => Self::D,
            3 => Self::Ds,
            4 => Self::E,
            5 => Self::F,
            6 => Self::Fs,
            7 => Self::G,
            8 => Self::Gs,
            9 => Self::A,
            10 => Self::As,
            _ => Self::B,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::C => "C",
            Self::Cs => "C#",
            Self::D => "D",
            Self::Ds => "D#",
            Self::E => "E",
            Self::F => "F",
            Self::Fs => "F#",
            Self::G => "G",
            Self::Gs => "G#",
            Self::A => "A",
            Self::As => "A#",
            Self::B => "B",
        }
    }
}

impl FromStr for PitchClass {
    type Err = ScaleError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_uppercase().as_str() {
            "C" => Ok(Self::C),
            "C#" | "CS" | "DB" => Ok(Self::Cs),
            "D" => Ok(Self::D),
            "D#" | "DS" | "EB" => Ok(Self::Ds),
            "E" => Ok(Self::E),
            "F" => Ok(Self::F),
            "F#" | "FS" | "GB" => Ok(Self::Fs),
            "G" => Ok(Self::G),
            "G#" | "GS" | "AB" => Ok(Self::Gs),
            "A" => Ok(Self::A),
            "A#" | "AS" | "BB" => Ok(Self::As),
            "B" => Ok(Self::B),
            _ => Err(ScaleError::InvalidPitchClass(s.to_string())),
        }
    }
}

/// Supported musical scale types for AR fretboard overlays (9 live hotkey presets `1`–`9`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ScaleKind {
    MinorPentatonic,
    MajorPentatonic,
    NaturalMinor,
    Major,
    Dorian,
    Blues,
    Phrygian,
    Lydian,
    Mixolydian,
}

impl ScaleKind {
    /// Canonical 9 live-mode scale presets bound to hotkeys `1`–`9`.
    pub const ALL_PRESETS: [Self; 9] = [
        Self::MinorPentatonic,
        Self::MajorPentatonic,
        Self::NaturalMinor,
        Self::Major,
        Self::Dorian,
        Self::Blues,
        Self::Phrygian,
        Self::Lydian,
        Self::Mixolydian,
    ];

    /// Look up a scale preset by 1-based hotkey number (`1..=9`).
    #[inline]
    pub fn from_preset_number(num: u8) -> Option<Self> {
        if (1..=9).contains(&num) {
            Some(Self::ALL_PRESETS[(num - 1) as usize])
        } else {
            None
        }
    }

    /// Semitone intervals from the root (always sorted and starting with `0`).
    pub fn intervals(self) -> &'static [u8] {
        match self {
            Self::MinorPentatonic => &[0, 3, 5, 7, 10],
            Self::MajorPentatonic => &[0, 2, 4, 7, 9],
            Self::NaturalMinor => &[0, 2, 3, 5, 7, 8, 10],
            Self::Major => &[0, 2, 4, 5, 7, 9, 11],
            Self::Dorian => &[0, 2, 3, 5, 7, 9, 10],
            Self::Blues => &[0, 3, 5, 6, 7, 10],
            Self::Phrygian => &[0, 1, 3, 5, 7, 8, 10],
            Self::Lydian => &[0, 2, 4, 6, 7, 9, 11],
            Self::Mixolydian => &[0, 2, 4, 5, 7, 9, 10],
        }
    }

    pub fn display_name(self) -> &'static str {
        match self {
            Self::MinorPentatonic => "Minor Pentatonic",
            Self::MajorPentatonic => "Major Pentatonic",
            Self::NaturalMinor => "Natural Minor",
            Self::Major => "Major",
            Self::Dorian => "Dorian",
            Self::Blues => "Blues",
            Self::Phrygian => "Phrygian",
            Self::Lydian => "Lydian",
            Self::Mixolydian => "Mixolydian",
        }
    }
}

impl FromStr for ScaleKind {
    type Err = ScaleError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let normalized = s
            .trim()
            .to_ascii_lowercase()
            .replace(['-', '_'], " ");
        let compact: Vec<&str> = normalized.split_whitespace().collect();
        match compact.join(" ").as_str() {
            "minor pentatonic" | "min pent" | "pentatonic minor" | "pentatonic" => {
                Ok(Self::MinorPentatonic)
            }
            "major pentatonic" | "maj pent" | "pentatonic major" => Ok(Self::MajorPentatonic),
            "major" | "maj" | "ionian" => Ok(Self::Major),
            "natural minor" | "minor" | "min" | "aeolian" => Ok(Self::NaturalMinor),
            "dorian" => Ok(Self::Dorian),
            "blues" | "minor blues" => Ok(Self::Blues),
            "phrygian" => Ok(Self::Phrygian),
            "lydian" => Ok(Self::Lydian),
            "mixolydian" | "mixo" => Ok(Self::Mixolydian),
            _ => Err(ScaleError::InvalidScaleKind(s.to_string())),
        }
    }
}

/// A single fretboard position belonging to a musical scale.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScaleNote {
    /// String index `0..6` (`0` = Low-E, `5` = High-E).
    pub string: u8,
    /// Fret index `0..=num_frets` (`0` = open string).
    pub fret: u8,
    /// Absolute MIDI note number.
    pub midi: u8,
    /// Semitone offset from the scale root (`0..12`).
    pub interval: u8,
    /// True if this note is the tonic/root of the scale.
    pub is_root: bool,
}

/// Parse a human-readable scale string such as `"A minor pentatonic"`, `"a-minor-pentatonic"`, or `"E_blues"`.
pub fn parse_scale_spec(spec: &str) -> Result<(PitchClass, ScaleKind), ScaleError> {
    let cleaned = spec.trim().replace(['_', '-'], " ");
    let mut parts = cleaned.splitn(2, char::is_whitespace);
    let root_str = parts
        .next()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| ScaleError::InvalidScaleSpec(spec.to_string()))?;
    let kind_str = parts
        .next()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| ScaleError::InvalidScaleSpec(spec.to_string()))?;

    let root = PitchClass::from_str(root_str)?;
    let kind = ScaleKind::from_str(kind_str)?;
    Ok((root, kind))
}

/// Generate all fretboard positions belonging to `(root, kind)` on the given `GuitarProfile`.
pub fn generate_scale_notes(
    profile: &GuitarProfile,
    root: PitchClass,
    kind: ScaleKind,
) -> Vec<ScaleNote> {
    let intervals = kind.intervals();
    let root_semi = root.semitone();
    let mut notes = Vec::new();

    for string in 0..NUM_STRINGS {
        let open_midi = profile.tuning_midi[string];
        for fret in 0..=profile.num_frets {
            let midi = open_midi + fret;
            let interval = (midi + 12 - root_semi) % 12;
            if intervals.contains(&interval) {
                notes.push(ScaleNote {
                    string: string as u8,
                    fret,
                    midi,
                    interval,
                    is_root: interval == 0,
                });
            }
        }
    }
    notes
}
