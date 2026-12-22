use fretsight_geom::{GuitarProfile, Homography};
use serde::{Deserialize, Serialize};

/// Fretting-hand zone projected into canonical fret coordinates via `H^-1`.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct HandZone {
    /// Center of the detected fretting hand in fret units (e.g. `6.5` = frets 5–8 box).
    pub center_fret: f32,
    /// Estimated half-width / spread of the hand zone in fret units (`sigma_hand`).
    pub sigma_frets: f32,
    /// Lower fret bound of the projected hand box.
    pub min_fret: f32,
    /// Upper fret bound of the projected hand box.
    pub max_fret: f32,
    /// Vision detector confidence in `[0.0, 1.0]`.
    pub confidence: f32,
}

impl HandZone {
    /// Construct a `HandZone` directly from fret center and half-width sigma.
    pub fn new(center_fret: f32, sigma_frets: f32, confidence: f32) -> Self {
        let sigma = sigma_frets.max(0.5);
        Self {
            center_fret,
            sigma_frets: sigma,
            min_fret: (center_fret - sigma).max(0.0),
            max_fret: center_fret + sigma,
            confidence: confidence.clamp(0.0, 1.0),
        }
    }

    /// Project a 2D pixel bounding box `[x_min, y_min, x_max, y_max]` of the fretting hand
    /// through the inverse fretboard homography `H^-1` into canonical fret coordinates.
    pub fn from_pixel_bbox(
        profile: &GuitarProfile,
        homography: &Homography,
        bbox: [f64; 4],
        confidence: f32,
    ) -> Option<Self> {
        let [x1, y1, x2, y2] = bbox;
        let corners = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)];
        let mut frets = Vec::with_capacity(4);
        for (x, y) in corners {
            if let Some((u, _v)) = homography.unproject(x, y) {
                let f = profile.u_to_fret(u) as f32;
                if f.is_finite() {
                    frets.push(f.clamp(0.0, profile.num_frets as f32));
                }
            }
        }
        if frets.len() < 2 {
            return None;
        }
        let min_fret = frets.iter().copied().fold(f32::INFINITY, f32::min);
        let max_fret = frets.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let center_fret = 0.5 * (min_fret + max_fret);
        let sigma_frets = (0.5 * (max_fret - min_fret)).clamp(1.2, 4.5);

        Some(Self {
            center_fret,
            sigma_frets,
            min_fret,
            max_fret,
            confidence: confidence.clamp(0.0, 1.0),
        })
    }
}

/// Audio pitch observation fed into the multimodal fretboard disambiguation solver.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct PitchObservation {
    /// Nearest integer MIDI note number (e.g. `40 = E2`, `69 = A4`).
    pub midi_pitch: u8,
    /// Deviation from `midi_pitch` in cents (positive = sharp / bent up).
    pub cents_bend: f32,
    /// Pitch tracker clarity / confidence in `[0.0, 1.0]`.
    pub confidence: f32,
    /// Whether this observation coincides with a freshly detected note onset.
    pub is_onset: bool,
}

/// Valid `(string, fret)` candidate on the guitar neck producing a target MIDI pitch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CandidatePosition {
    /// String index `0..6` (`0` = Low-E, `5` = High-E).
    pub string: u8,
    /// Fret number `0..=num_frets` (`0` = open string).
    pub fret: u8,
}

/// Resolved active note emitted by the audio-visual sensor fusion solver.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ActiveNote {
    pub string: u8,
    pub fret: u8,
    pub midi_pitch: u8,
    pub confidence: f32,
    pub cents_bend: f32,
    /// Total disambiguation cost `J(s, f)` for telemetry/debugging.
    pub cost: f32,
}
