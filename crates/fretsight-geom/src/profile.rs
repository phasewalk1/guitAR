use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Canonical reference frets corresponding to KP0..KP7 pairs:
/// - KP0, KP1: Nut (fret 0)
/// - KP2, KP3: Fret 5
/// - KP4, KP5: Fret 12
/// - KP6, KP7: `profile.ref_fret` (default 17)
pub const NUM_CANONICAL_KEYPOINTS: usize = 8;

/// Number of strings supported in v1.
pub const NUM_STRINGS: usize = 6;

#[derive(Debug, Error)]
pub enum ProfileError {
    #[error("failed to read guitar profile at {path}: {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("failed to parse guitar profile TOML: {0}")]
    Parse(#[from] toml::de::Error),
    #[error("invalid guitar profile: {0}")]
    Validation(String),
}

/// Physical and geometric configuration of a guitar neck loaded from `guitar_profile.toml`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct GuitarProfile {
    pub name: String,
    pub scale_length_mm: f64,
    pub num_frets: u8,
    pub ref_fret: u8,
    pub tuning_midi: [u8; NUM_STRINGS],
    pub string_margin_ratio: f64,
    pub inlay_frets: Vec<u8>,
    pub double_inlay_frets: Vec<u8>,
    pub fretboard_style: String,
}

impl GuitarProfile {
    /// Default profile matching the Epiphone Les Paul Junior (Ebony) from `SPEC.md`.
    pub fn epiphone_lp_junior() -> Self {
        Self {
            name: "Epiphone Les Paul Junior (Ebony)".to_string(),
            scale_length_mm: 628.65,
            num_frets: 22,
            ref_fret: 17,
            tuning_midi: [40, 45, 50, 55, 59, 64],
            string_margin_ratio: 0.08,
            inlay_frets: vec![3, 5, 7, 9, 12, 15, 17, 19, 21],
            double_inlay_frets: vec![12],
            fretboard_style: "dark_unbound".to_string(),
        }
    }

    /// Load and validate a `GuitarProfile` from a TOML file on disk.
    pub fn from_toml_file(path: impl AsRef<Path>) -> Result<Self, ProfileError> {
        let path_ref = path.as_ref();
        let contents = fs::read_to_string(path_ref).map_err(|source| ProfileError::Io {
            path: path_ref.display().to_string(),
            source,
        })?;
        Self::from_toml_str(&contents)
    }

    /// Parse and validate a `GuitarProfile` from a TOML string.
    pub fn from_toml_str(toml_str: &str) -> Result<Self, ProfileError> {
        let profile: Self = toml::from_str(toml_str)?;
        profile.validate()?;
        Ok(profile)
    }

    /// Validate physical invariants of the guitar profile.
    pub fn validate(&self) -> Result<(), ProfileError> {
        if !(self.scale_length_mm.is_finite() && self.scale_length_mm > 0.0) {
            return Err(ProfileError::Validation(
                "scale_length_mm must be positive and finite".into(),
            ));
        }
        if self.num_frets < 12 {
            return Err(ProfileError::Validation(
                "num_frets must be at least 12".into(),
            ));
        }
        if self.ref_fret < 12 || self.ref_fret > self.num_frets {
            return Err(ProfileError::Validation(format!(
                "ref_fret ({}) must be in [12, num_frets ({})]",
                self.ref_fret, self.num_frets
            )));
        }
        if !(0.0..0.5).contains(&self.string_margin_ratio) {
            return Err(ProfileError::Validation(
                "string_margin_ratio must be in [0.0, 0.5)".into(),
            ));
        }
        Ok(())
    }

    /// Denominator `1 - 2^(-N_ref / 12)` normalizing fret `ref_fret` to `u = 1.0`.
    #[inline]
    pub fn ref_denominator(&self) -> f64 {
        1.0 - 2.0_f64.powf(-(self.ref_fret as f64) / 12.0)
    }

    /// Canonical `u` coordinate of the bridge (`n -> infinity`), i.e. `1 / (1 - 2^(-N_ref/12))`.
    /// Note that `fret_u(12.0) / u_inf() == 0.5` identically.
    #[inline]
    pub fn u_inf(&self) -> f64 {
        1.0 / self.ref_denominator()
    }

    /// Exact canonical longitudinal coordinate `u(n) = (1 - 2^(-n/12)) / (1 - 2^(-N_ref/12))`.
    #[inline]
    pub fn fret_u(&self, fret: f64) -> f64 {
        (1.0 - 2.0_f64.powf(-fret / 12.0)) / self.ref_denominator()
    }

    /// Exact physical distance in millimeters from the nut to fret `n`.
    #[inline]
    pub fn fret_distance_mm(&self, fret: f64) -> f64 {
        self.scale_length_mm * (1.0 - 2.0_f64.powf(-fret / 12.0))
    }

    /// Canonical `u` coordinate of the midpoint of fret cell `fret` (between `fret - 1` and `fret`).
    /// For `fret == 0` (open string / nut), returns `0.0`.
    #[inline]
    pub fn fret_center_u(&self, fret: u8) -> f64 {
        if fret == 0 {
            0.0
        } else {
            0.5 * (self.fret_u((fret - 1) as f64) + self.fret_u(fret as f64))
        }
    }

    /// Exact inverse of `fret_u`: maps canonical `u` back to continuous fret number.
    pub fn u_to_fret(&self, u: f64) -> f64 {
        let one_minus_term = 1.0 - u * self.ref_denominator();
        if one_minus_term <= 1e-9 {
            return (self.num_frets as f64) + 12.0;
        }
        -12.0 * one_minus_term.log2()
    }

    /// Exact canonical transverse coordinate `v(s) = m + (1 - 2m) * s / 5`
    /// where `s = 0` is Low-E (thickest string) and `s = 5` is High-E (thinnest string).
    #[inline]
    pub fn string_v(&self, string_idx: f64) -> f64 {
        let m = self.string_margin_ratio;
        m + (1.0 - 2.0 * m) * (string_idx / 5.0)
    }

    /// Inverse of `string_v`: maps canonical `v` back to continuous string index in `[0, 5]`.
    #[inline]
    pub fn v_to_string(&self, v: f64) -> f64 {
        let m = self.string_margin_ratio;
        ((v - m) / (1.0 - 2.0 * m)) * 5.0
    }

    /// Convert canonical `(u, v)` coordinates into continuous `(fret, string)` indices.
    #[inline]
    pub fn uv_to_fret_string(&self, u: f64, v: f64) -> (f32, f32) {
        (self.u_to_fret(u) as f32, self.v_to_string(v) as f32)
    }

    /// Canonical 8 keypoints `(u, v)`:
    /// - `KP0, KP1`: Nut (Low-E edge `v=0`, High-E edge `v=1`)
    /// - `KP2, KP3`: Fret 5 (Low-E edge, High-E edge)
    /// - `KP4, KP5`: Fret 12 (Low-E edge, High-E edge)
    /// - `KP6, KP7`: `ref_fret` (default Fret 17; Low-E edge, High-E edge)
    pub fn canonical_keypoints(&self) -> [(f64, f64); NUM_CANONICAL_KEYPOINTS] {
        let u0 = self.fret_u(0.0);
        let u5 = self.fret_u(5.0);
        let u12 = self.fret_u(12.0);
        let u_ref = self.fret_u(self.ref_fret as f64);
        [
            (u0, 0.0),
            (u0, 1.0),
            (u5, 0.0),
            (u5, 1.0),
            (u12, 0.0),
            (u12, 1.0),
            (u_ref, 0.0),
            (u_ref, 1.0),
        ]
    }

    /// Canonical 4 corners spanning `[0, 1] x [0, 1]` (Nut to `ref_fret`):
    /// `[nut_low_e, nut_high_e, ref_high_e, ref_low_e]`.
    pub fn canonical_ref_corners(&self) -> [(f64, f64); 4] {
        [(0.0, 0.0), (0.0, 1.0), (1.0, 1.0), (1.0, 0.0)]
    }

    /// Canonical 4 corners spanning the full fretboard `[0, u(num_frets)] x [0, 1]`.
    pub fn canonical_full_corners(&self) -> [(f64, f64); 4] {
        let u_max = self.fret_u(self.num_frets as f64);
        [(0.0, 0.0), (0.0, 1.0), (u_max, 1.0), (u_max, 0.0)]
    }
}
