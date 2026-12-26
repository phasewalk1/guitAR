use std::path::Path;

use fretsight_fusion::HandZone;
use fretsight_geom::{GuitarProfile, Homography};
use ort::session::{builder::GraphOptimizationLevel, Session};
use ort::value::TensorRef;

use crate::pose::{shared_ort_env, VisionError};

/// Canonical rectified fretboard ROI strip constants matching `ml/export_hand_onnx.py`.
pub const HAND_ROI_W: usize = 128;
pub const HAND_ROI_H: usize = 32;
pub const HAND_ROI_MAX_FRET: f64 = 20.0;
pub const HAND_ROI_V_MIN: f64 = -0.15;
pub const HAND_ROI_V_MAX: f64 = 1.35;

/// Configuration for `HandZoneEstimator`.
#[derive(Debug, Clone, Copy)]
pub struct HandZoneConfig {
    /// Minimum confidence required to emit a `Some(HandZone)`.
    pub min_confidence: f32,
    /// Minimum allowed `sigma_frets` half-width returned to the fusion solver.
    pub min_sigma_frets: f32,
    /// Maximum allowed `sigma_frets` half-width returned to the fusion solver.
    pub max_sigma_frets: f32,
    /// ONNX Runtime thread count when using an optional hand ONNX model.
    pub intra_threads: usize,
}

impl Default for HandZoneConfig {
    fn default() -> Self {
        Self {
            min_confidence: 0.25,
            min_sigma_frets: 1.35,
            max_sigma_frets: 4.0,
            intra_threads: 2,
        }
    }
}

/// Fretting hand-zone estimator projecting image hand evidence into canonical fret range
/// `[min_fret, max_fret]` via the inverse-equivalent fretboard homography mapping.
///
/// Supports:
/// - **Optional ONNX mode** (`HandZoneEstimator::from_onnx`): runs `models/hand_zone.onnx` on the
///   homography-rectified fretboard strip `(1, 3, 32, 128)`.
/// - **Built-in fast Rust fallback** (`HandZoneEstimator::built_in`): zero-dependency fretboard-ROI
///   YCbCr + chromatic skin-tone & occupancy profile detector (`< 0.1 ms` per frame).
pub struct HandZoneEstimator {
    config: HandZoneConfig,
    onnx_session: Option<Session>,
    roi_chw: Vec<f32>,
    profile_1d: Vec<f32>,
    smooth_1d: Vec<f32>,
    gauss_kernel: [f32; 15],
}

impl HandZoneEstimator {
    /// Create a fast built-in fretboard-ROI hand-zone estimator (no external ONNX weights required).
    pub fn built_in(config: HandZoneConfig) -> Self {
        Self::new_inner(config, None)
    }

    /// Load an optional ONNX hand-zone model (`models/hand_zone.onnx`).
    pub fn from_onnx(
        model_path: impl AsRef<Path>,
        config: HandZoneConfig,
    ) -> Result<Self, VisionError> {
        let path = model_path.as_ref();
        if !path.exists() {
            return Err(VisionError::ModelNotFound(path.display().to_string()));
        }
        let env = shared_ort_env()?;
        // Tiny 9.9 KB hand-zone network runs in <0.2ms on 1 thread; disable spinning so its
        // thread pool never contends with PoseDetector on multi-core CPUs.
        let session = Session::builder(&env)
            .map_err(|e| VisionError::Ort(e.to_string()))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| VisionError::Ort(e.to_string()))?
            .with_intra_threads(1)
            .map_err(|e| VisionError::Ort(e.to_string()))?
            .with_inter_threads(1)
            .map_err(|e| VisionError::Ort(e.to_string()))?
            .with_parallel_execution(false)
            .map_err(|e| VisionError::Ort(e.to_string()))?
            .with_intra_op_spinning(false)
            .map_err(|e| VisionError::Ort(e.to_string()))?
            .with_inter_op_spinning(false)
            .map_err(|e| VisionError::Ort(e.to_string()))?
            .with_memory_pattern(true)
            .map_err(|e| VisionError::Ort(e.to_string()))?
            .commit_from_file(path)
            .map_err(|e| VisionError::Ort(e.to_string()))?;
        Ok(Self::new_inner(config, Some(session)))
    }

    /// Convenience loader: uses ONNX model if `model_path` is `Some(p)` and exists, otherwise
    /// falls back cleanly to the built-in fretboard-ROI detector.
    pub fn from_optional_onnx(
        model_path: Option<&Path>,
        config: HandZoneConfig,
    ) -> Result<Self, VisionError> {
        if let Some(p) = model_path {
            if p.exists() {
                return Self::from_onnx(p, config);
            }
        }
        Ok(Self::built_in(config))
    }

    fn new_inner(config: HandZoneConfig, onnx_session: Option<Session>) -> Self {
        let mut gauss_kernel = [0.0_f32; 15];
        let sigma = 3.2_f32;
        let mut sum = 0.0_f32;
        for (i, slot) in gauss_kernel.iter_mut().enumerate() {
            let x = i as f32 - 7.0;
            let w = (-0.5 * (x / sigma) * (x / sigma)).exp();
            *slot = w;
            sum += w;
        }
        for slot in &mut gauss_kernel {
            *slot /= sum;
        }

        Self {
            config,
            onnx_session,
            roi_chw: vec![0.0_f32; 3 * HAND_ROI_H * HAND_ROI_W],
            profile_1d: vec![0.0_f32; HAND_ROI_W],
            smooth_1d: vec![0.0_f32; HAND_ROI_W],
            gauss_kernel,
        }
    }

    pub fn uses_onnx(&self) -> bool {
        self.onnx_session.is_some()
    }

    /// Sample the canonical fretboard strip `(u in [0, u(20)], v in [-0.15, 1.35])` directly from
    /// an RGB24 frame using `H` (inverse-homography warping of the image onto canonical `(u, v)`).
    fn sample_rectified_roi(
        &mut self,
        rgb: &[u8],
        width: usize,
        height: usize,
        profile: &GuitarProfile,
        homography: &Homography,
    ) -> f64 {
        let u_max = profile.fret_u(HAND_ROI_MAX_FRET.min(profile.num_frets as f64));
        let plane = HAND_ROI_H * HAND_ROI_W;
        let inv_255 = 1.0_f32 / 255.0_f32;
        let max_x = (width - 1) as f64;
        let max_y = (height - 1) as f64;

        let hm = homography.matrix();
        let (h00, h01, h02) = (hm[(0, 0)], hm[(0, 1)], hm[(0, 2)]);
        let (h10, h11, h12) = (hm[(1, 0)], hm[(1, 1)], hm[(1, 2)]);
        let (h20, h21, h22) = (hm[(2, 0)], hm[(2, 1)], hm[(2, 2)]);

        let du = u_max / HAND_ROI_W as f64;
        let u_start = 0.5 * du;
        let dx_u = h00 * du;
        let dy_u = h10 * du;
        let dw_u = h20 * du;
        let stride = width * 3;

        let (plane_r, rest) = self.roi_chw.split_at_mut(plane);
        let (plane_g, plane_b) = rest.split_at_mut(plane);

        for row in 0..HAND_ROI_H {
            let v = HAND_ROI_V_MIN
                + (HAND_ROI_V_MAX - HAND_ROI_V_MIN) * (row as f64 / (HAND_ROI_H - 1) as f64);
            let row_off = row * HAND_ROI_W;

            let mut hx = h00 * u_start + h01 * v + h02;
            let mut hy = h10 * u_start + h11 * v + h12;
            let mut hw = h20 * u_start + h21 * v + h22;

            for col in 0..HAND_ROI_W {
                let dst = row_off + col;
                let inv_w = if hw.abs() < 1e-12 {
                    1e12_f64.copysign(hw)
                } else {
                    1.0 / hw
                };
                let px = hx * inv_w;
                let py = hy * inv_w;

                hx += dx_u;
                hy += dy_u;
                hw += dw_u;

                if px >= 0.0 && px < max_x && py >= 0.0 && py < max_y {
                    let x0 = px as usize;
                    let y0 = py as usize;
                    let wx = (px - x0 as f64) as f32;
                    let wy = (py - y0 as f64) as f32;
                    let wx0 = 1.0 - wx;
                    let wy0 = 1.0 - wy;

                    let row0 = y0 * stride + x0 * 3;
                    let row1 = row0 + stride;

                    let w00 = wy0 * wx0;
                    let w01 = wy0 * wx;
                    let w10 = wy * wx0;
                    let w11 = wy * wx;

                    plane_r[dst] = (w00 * rgb[row0] as f32
                        + w01 * rgb[row0 + 3] as f32
                        + w10 * rgb[row1] as f32
                        + w11 * rgb[row1 + 3] as f32)
                        * inv_255;
                    plane_g[dst] = (w00 * rgb[row0 + 1] as f32
                        + w01 * rgb[row0 + 4] as f32
                        + w10 * rgb[row1 + 1] as f32
                        + w11 * rgb[row1 + 4] as f32)
                        * inv_255;
                    plane_b[dst] = (w00 * rgb[row0 + 2] as f32
                        + w01 * rgb[row0 + 5] as f32
                        + w10 * rgb[row1 + 2] as f32
                        + w11 * rgb[row1 + 5] as f32)
                        * inv_255;
                } else {
                    plane_r[dst] = 0.0;
                    plane_g[dst] = 0.0;
                    plane_b[dst] = 0.0;
                }
            }
        }
        u_max
    }

    /// Estimate the fretting hand zone `[min_fret, max_fret]` on the given RGB24 frame.
    pub fn estimate(
        &mut self,
        rgb: &[u8],
        width: usize,
        height: usize,
        profile: &GuitarProfile,
        homography: &Homography,
    ) -> Result<Option<HandZone>, VisionError> {
        let expected = width * height * 3;
        if rgb.len() < expected || width < 2 || height < 2 {
            return Err(VisionError::InvalidFrameBuffer {
                width,
                height,
                expected,
                actual: rgb.len(),
            });
        }

        let u_max = self.sample_rectified_roi(rgb, width, height, profile, homography);

        let (center_u_norm, sigma_u_norm, conf) = if self.onnx_session.is_some() {
            self.run_onnx_roi()?
        } else {
            self.run_builtin_skin_roi()
        };

        if !conf.is_finite() || conf < self.config.min_confidence {
            return Ok(None);
        }

        let center_u = (center_u_norm as f64 * u_max).clamp(0.0, u_max);
        let lo_u = ((center_u_norm - 1.35 * sigma_u_norm) as f64 * u_max).clamp(0.0, u_max);
        let hi_u = ((center_u_norm + 1.35 * sigma_u_norm) as f64 * u_max).clamp(0.0, u_max);

        let center_fret = (profile.u_to_fret(center_u) as f32).clamp(0.0, profile.num_frets as f32);
        let min_fret = (profile.u_to_fret(lo_u) as f32).clamp(0.0, profile.num_frets as f32);
        let max_fret = (profile.u_to_fret(hi_u) as f32).clamp(min_fret, profile.num_frets as f32);
        let sigma_frets = (0.5 * (max_fret - min_fret))
            .clamp(self.config.min_sigma_frets, self.config.max_sigma_frets);

        Ok(Some(HandZone {
            center_fret,
            sigma_frets,
            min_fret: (center_fret - sigma_frets).max(0.0),
            max_fret: (center_fret + sigma_frets).min(profile.num_frets as f32),
            confidence: conf.clamp(0.0, 1.0),
        }))
    }

    fn run_onnx_roi(&mut self) -> Result<(f32, f32, f32), VisionError> {
        let session = self.onnx_session.as_mut().expect("checked is_some");
        let shape = [1usize, 3, HAND_ROI_H, HAND_ROI_W];
        let input = TensorRef::from_array_view((shape, self.roi_chw.as_slice()))
            .map_err(|e| VisionError::Ort(e.to_string()))?;
        let outputs = session
            .run(ort::inputs!["roi" => input])
            .map_err(|e| VisionError::Ort(e.to_string()))?;
        let (out_shape, data) = outputs["hand_zone"]
            .try_extract_tensor::<f32>()
            .map_err(|e| VisionError::Ort(e.to_string()))?;
        if data.len() < 3 {
            return Err(VisionError::InvalidOutputShape(format!("{out_shape:?}")));
        }
        Ok((data[0], data[1], data[2]))
    }

    /// Built-in fast YCbCr + warm-hue skin-probability 1D occupancy estimator on the rectified ROI.
    fn run_builtin_skin_roi(&mut self) -> (f32, f32, f32) {
        let plane = HAND_ROI_H * HAND_ROI_W;
        self.profile_1d.fill(0.0);

        let mut v_weight_sum = 0.0_f32;
        for row in 0..HAND_ROI_H {
            let v = HAND_ROI_V_MIN
                + (HAND_ROI_V_MAX - HAND_ROI_V_MIN) * (row as f64 / (HAND_ROI_H - 1) as f64);
            let vw = if (0.0..=1.25).contains(&v) { 1.0_f32 } else { 0.55_f32 };
            v_weight_sum += vw;
            let row_off = row * HAND_ROI_W;

            for col in 0..HAND_ROI_W {
                let idx = row_off + col;
                let r = self.roi_chw[idx] * 255.0;
                let g = self.roi_chw[plane + idx] * 255.0;
                let b = self.roi_chw[2 * plane + idx] * 255.0;

                let y = 0.299 * r + 0.587 * g + 0.114 * b;
                let cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.500000 * b;
                let cr = 128.0 + 0.500000 * r - 0.418688 * g - 0.081312 * b;

                let p = sigmoid((y - 42.0) * 0.12)
                    * sigmoid((cb - 74.0) * 0.25)
                    * sigmoid((128.0 - cb) * 0.25)
                    * sigmoid((cr - 133.0) * 0.28)
                    * sigmoid((180.0 - cr) * 0.22)
                    * sigmoid((r - g - 6.0) * 0.25)
                    * sigmoid((g - b - 3.0) * 0.25)
                    * sigmoid((r - b - 14.0) * 0.20);

                self.profile_1d[col] += p * vw;
            }
        }
        let inv_v = 1.0 / v_weight_sum.max(1e-6);
        for val in &mut self.profile_1d {
            *val *= inv_v;
        }

        // 1D Gaussian smoothing along `u`.
        let half_k = self.gauss_kernel.len() / 2;
        let mut peak = 0.0_f32;
        for col in 0..HAND_ROI_W {
            let mut acc = 0.0_f32;
            for (k_idx, &kw) in self.gauss_kernel.iter().enumerate() {
                let src = col as isize + k_idx as isize - half_k as isize;
                if src >= 0 && (src as usize) < HAND_ROI_W {
                    acc += self.profile_1d[src as usize] * kw;
                }
            }
            self.smooth_1d[col] = acc;
            if acc > peak {
                peak = acc;
            }
        }

        let conf = sigmoid((peak - 0.09) * 24.0);
        // Numerically stable softmax(smooth * 28.0) for sharp spatial expectation & spread.
        let mut w_sum = 0.0_f32;
        let mut center_u = 0.0_f32;
        for (col, &s) in self.smooth_1d.iter().enumerate() {
            let w = ((s - peak) * 28.0).exp();
            let u_norm = (col as f32 + 0.5) / HAND_ROI_W as f32;
            w_sum += w;
            center_u += w * u_norm;
        }
        center_u /= w_sum.max(1e-8);

        let mut var_u = 0.0_f32;
        for (col, &s) in self.smooth_1d.iter().enumerate() {
            let w = ((s - peak) * 28.0).exp() / w_sum.max(1e-8);
            let du = (col as f32 + 0.5) / HAND_ROI_W as f32 - center_u;
            var_u += w * du * du;
        }
        let sigma_u = var_u.max(1e-5).sqrt();
        (center_u, sigma_u, conf)
    }
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}
