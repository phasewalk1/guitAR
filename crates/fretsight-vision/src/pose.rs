use std::path::Path;
use std::sync::OnceLock;

use fretsight_geom::{KeypointObservation, NUM_CANONICAL_KEYPOINTS};
use ort::environment::Environment;
use ort::session::{builder::GraphOptimizationLevel, Session};
use ort::value::TensorRef;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Default network input dimensions matching `ml/train_pose.py`.
pub const DEFAULT_POSE_INPUT_W: usize = 320;
pub const DEFAULT_POSE_INPUT_H: usize = 192;
const LETTERBOX_PAD_F32: f32 = 114.0 / 255.0;

static SHARED_ORT_ENV: OnceLock<Result<Environment, String>> = OnceLock::new();

/// Process-global ONNX Runtime environment shared across pose and hand sessions.
pub(crate) fn shared_ort_env() -> Result<Environment, VisionError> {
    let res = SHARED_ORT_ENV.get_or_init(|| {
        ort::init()
            .with_name("fretsight")
            .build()
            .map_err(|e| e.to_string())
    });
    match res {
        Ok(env) => Ok(env.clone()),
        Err(msg) => Err(VisionError::Ort(msg.clone())),
    }
}

#[derive(Debug, Error)]
pub enum VisionError {
    #[error("ONNX Runtime error: {0}")]
    Ort(String),
    #[error("invalid RGB frame buffer: expected {expected} bytes for {width}x{height}x3, got {actual}")]
    InvalidFrameBuffer {
        width: usize,
        height: usize,
        expected: usize,
        actual: usize,
    },
    #[error("unexpected ONNX output tensor shape: {0}")]
    InvalidOutputShape(String),
    #[error("model file not found: {0}")]
    ModelNotFound(String),
}

/// Detected 2D fretboard keypoint in source image pixel coordinates.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct Keypoint2D {
    pub x: f64,
    pub y: f64,
    pub confidence: f64,
}

/// Letterbox geometry used to invert normalized network predictions back to source image pixels.
#[derive(Debug, Clone, Copy)]
pub struct LetterboxInfo {
    pub scale: f64,
    pub pad_x: usize,
    pub pad_y: usize,
    pub new_w: usize,
    pub new_h: usize,
    pub dst_w: usize,
    pub dst_h: usize,
}

impl LetterboxInfo {
    pub fn compute(src_w: usize, src_h: usize, dst_w: usize, dst_h: usize) -> Self {
        let scale = (dst_w as f64 / src_w.max(1) as f64).min(dst_h as f64 / src_h.max(1) as f64);
        let new_w = ((src_w as f64 * scale).round() as usize).clamp(1, dst_w);
        let new_h = ((src_h as f64 * scale).round() as usize).clamp(1, dst_h);
        let pad_x = (dst_w - new_w) / 2;
        let pad_y = (dst_h - new_h) / 2;
        Self {
            scale,
            pad_x,
            pad_y,
            new_w,
            new_h,
            dst_w,
            dst_h,
        }
    }

    /// Map normalized network coordinates `(x_norm, y_norm)` in `[0, 1]` back to source image pixels.
    #[inline]
    pub fn unproject_norm(&self, x_norm: f64, y_norm: f64) -> (f64, f64) {
        let x_px = (x_norm * self.dst_w as f64 - self.pad_x as f64) / self.scale;
        let y_px = (y_norm * self.dst_h as f64 - self.pad_y as f64) / self.scale;
        (x_px, y_px)
    }
}

/// Fill only the letterbox border strips with `LETTERBOX_PAD_F32` (avoids touching interior pixels).
#[inline]
fn fill_letterbox_borders(
    out_chw: &mut [f32],
    dst_w: usize,
    dst_h: usize,
    pad_x: usize,
    pad_y: usize,
    new_w: usize,
    new_h: usize,
) {
    let plane = dst_w * dst_h;
    let bot_start = (pad_y + new_h) * dst_w;
    let top_len = pad_y * dst_w;

    for c in 0..3 {
        let base = c * plane;
        if top_len > 0 {
            out_chw[base..base + top_len].fill(LETTERBOX_PAD_F32);
        }
        if bot_start < plane {
            out_chw[base + bot_start..base + plane].fill(LETTERBOX_PAD_F32);
        }
        if pad_x > 0 || pad_x + new_w < dst_w {
            for dy in 0..new_h {
                let row = base + (pad_y + dy) * dst_w;
                if pad_x > 0 {
                    out_chw[row..row + pad_x].fill(LETTERBOX_PAD_F32);
                }
                let right_start = pad_x + new_w;
                if right_start < dst_w {
                    out_chw[row + right_start..row + dst_w].fill(LETTERBOX_PAD_F32);
                }
            }
        }
    }
}

/// Aspect-ratio-preserving letterbox resize from interleaved RGB24 (`src_h x src_w x 3`)
/// into planar NCHW float32 (`3 x dst_h x dst_w`) in `[0.0, 1.0]`.
///
/// Uses specialized exact integer-box downscaling (`4x4` for 720p, `6x6` for 1080p, `2x2` for 360p),
/// general box-area averaging for >= 2x downscale, and bilinear interpolation otherwise — with zero
/// per-frame allocations.
pub fn letterbox_rgb_to_chw(
    rgb: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
    out_chw: &mut [f32],
) -> Result<LetterboxInfo, VisionError> {
    let expected = src_w * src_h * 3;
    if rgb.len() < expected || src_w == 0 || src_h == 0 {
        return Err(VisionError::InvalidFrameBuffer {
            width: src_w,
            height: src_h,
            expected,
            actual: rgb.len(),
        });
    }

    let plane = dst_w * dst_h;
    debug_assert!(out_chw.len() >= 3 * plane);

    let info = LetterboxInfo::compute(src_w, src_h, dst_w, dst_h);
    fill_letterbox_borders(out_chw, dst_w, dst_h, info.pad_x, info.pad_y, info.new_w, info.new_h);

    let inv_255 = 1.0_f32 / 255.0_f32;
    let stride_rgb = src_w * 3;

    // Fast path 1: exact 4x4 box average (e.g. 1280x720 -> 320x180, matching cv2.INTER_AREA).
    if src_w == info.new_w * 4 && src_h == info.new_h * 4 {
        let norm = 1.0_f32 / (16.0_f32 * 255.0_f32);
        let (plane_r, rest) = out_chw.split_at_mut(plane);
        let (plane_g, plane_b) = rest.split_at_mut(plane);

        for dy in 0..info.new_h {
            let sy = dy * 4;
            let r0 = &rgb[sy * stride_rgb..(sy + 1) * stride_rgb];
            let r1 = &rgb[(sy + 1) * stride_rgb..(sy + 2) * stride_rgb];
            let r2 = &rgb[(sy + 2) * stride_rgb..(sy + 3) * stride_rgb];
            let r3 = &rgb[(sy + 3) * stride_rgb..(sy + 4) * stride_rgb];
            let dst_row = (info.pad_y + dy) * dst_w + info.pad_x;
            let out_r = &mut plane_r[dst_row..dst_row + info.new_w];
            let out_g = &mut plane_g[dst_row..dst_row + info.new_w];
            let out_b = &mut plane_b[dst_row..dst_row + info.new_w];

            for dx in 0..info.new_w {
                let x = dx * 12; // 4 pixels * 3 channels
                let c0 = &r0[x..x + 12];
                let c1 = &r1[x..x + 12];
                let c2 = &r2[x..x + 12];
                let c3 = &r3[x..x + 12];

                let sr = (c0[0] as u32 + c0[3] as u32 + c0[6] as u32 + c0[9] as u32)
                    + (c1[0] as u32 + c1[3] as u32 + c1[6] as u32 + c1[9] as u32)
                    + (c2[0] as u32 + c2[3] as u32 + c2[6] as u32 + c2[9] as u32)
                    + (c3[0] as u32 + c3[3] as u32 + c3[6] as u32 + c3[9] as u32);
                let sg = (c0[1] as u32 + c0[4] as u32 + c0[7] as u32 + c0[10] as u32)
                    + (c1[1] as u32 + c1[4] as u32 + c1[7] as u32 + c1[10] as u32)
                    + (c2[1] as u32 + c2[4] as u32 + c2[7] as u32 + c2[10] as u32)
                    + (c3[1] as u32 + c3[4] as u32 + c3[7] as u32 + c3[10] as u32);
                let sb = (c0[2] as u32 + c0[5] as u32 + c0[8] as u32 + c0[11] as u32)
                    + (c1[2] as u32 + c1[5] as u32 + c1[8] as u32 + c1[11] as u32)
                    + (c2[2] as u32 + c2[5] as u32 + c2[8] as u32 + c2[11] as u32)
                    + (c3[2] as u32 + c3[5] as u32 + c3[8] as u32 + c3[11] as u32);

                out_r[dx] = sr as f32 * norm;
                out_g[dx] = sg as f32 * norm;
                out_b[dx] = sb as f32 * norm;
            }
        }
        return Ok(info);
    }

    // Fast path 2: exact 2x2 box average (e.g. 640x360 -> 320x180).
    if src_w == info.new_w * 2 && src_h == info.new_h * 2 {
        let norm = 1.0_f32 / (4.0_f32 * 255.0_f32);
        let (plane_r, rest) = out_chw.split_at_mut(plane);
        let (plane_g, plane_b) = rest.split_at_mut(plane);

        for dy in 0..info.new_h {
            let sy = dy * 2;
            let r0 = &rgb[sy * stride_rgb..(sy + 1) * stride_rgb];
            let r1 = &rgb[(sy + 1) * stride_rgb..(sy + 2) * stride_rgb];
            let dst_row = (info.pad_y + dy) * dst_w + info.pad_x;
            let out_r = &mut plane_r[dst_row..dst_row + info.new_w];
            let out_g = &mut plane_g[dst_row..dst_row + info.new_w];
            let out_b = &mut plane_b[dst_row..dst_row + info.new_w];

            for dx in 0..info.new_w {
                let x = dx * 6;
                let c0 = &r0[x..x + 6];
                let c1 = &r1[x..x + 6];
                let sr = c0[0] as u32 + c0[3] as u32 + c1[0] as u32 + c1[3] as u32;
                let sg = c0[1] as u32 + c0[4] as u32 + c1[1] as u32 + c1[4] as u32;
                let sb = c0[2] as u32 + c0[5] as u32 + c1[2] as u32 + c1[5] as u32;
                out_r[dx] = sr as f32 * norm;
                out_g[dx] = sg as f32 * norm;
                out_b[dx] = sb as f32 * norm;
            }
        }
        return Ok(info);
    }

    let scale_x = src_w as f64 / info.new_w as f64;
    let scale_y = src_h as f64 / info.new_h as f64;
    let use_area = scale_x >= 2.0 && scale_y >= 2.0;

    if use_area {
        // General box-area downsampling matching cv2.INTER_AREA (e.g. 1920x1080 -> 320x180).
        for dy in 0..info.new_h {
            let sy0 = ((dy as f64 * scale_y).floor() as usize).min(src_h - 1);
            let sy1 = (((dy + 1) as f64 * scale_y).ceil() as usize).clamp(sy0 + 1, src_h);
            let out_row = (info.pad_y + dy) * dst_w;

            for dx in 0..info.new_w {
                let sx0 = ((dx as f64 * scale_x).floor() as usize).min(src_w - 1);
                let sx1 = (((dx + 1) as f64 * scale_x).ceil() as usize).clamp(sx0 + 1, src_w);

                let mut sr = 0u32;
                let mut sg = 0u32;
                let mut sb = 0u32;
                let count = ((sy1 - sy0) * (sx1 - sx0)) as f32;

                for sy in sy0..sy1 {
                    let row_off = sy * stride_rgb;
                    for sx in sx0..sx1 {
                        let idx = row_off + sx * 3;
                        sr += rgb[idx] as u32;
                        sg += rgb[idx + 1] as u32;
                        sb += rgb[idx + 2] as u32;
                    }
                }
                let norm = inv_255 / count;
                let dst_idx = out_row + info.pad_x + dx;
                out_chw[dst_idx] = sr as f32 * norm;
                out_chw[plane + dst_idx] = sg as f32 * norm;
                out_chw[2 * plane + dst_idx] = sb as f32 * norm;
            }
        }
    } else {
        // Bilinear interpolation.
        for dy in 0..info.new_h {
            let fy = ((dy as f64 + 0.5) * scale_y - 0.5).clamp(0.0, (src_h - 1) as f64);
            let y0 = fy.floor() as usize;
            let y1 = (y0 + 1).min(src_h - 1);
            let wy = (fy - y0 as f64) as f32;
            let wy0 = 1.0 - wy;
            let out_row = (info.pad_y + dy) * dst_w;

            for dx in 0..info.new_w {
                let fx = ((dx as f64 + 0.5) * scale_x - 0.5).clamp(0.0, (src_w - 1) as f64);
                let x0 = fx.floor() as usize;
                let x1 = (x0 + 1).min(src_w - 1);
                let wx = (fx - x0 as f64) as f32;
                let wx0 = 1.0 - wx;

                let i00 = (y0 * src_w + x0) * 3;
                let i01 = (y0 * src_w + x1) * 3;
                let i10 = (y1 * src_w + x0) * 3;
                let i11 = (y1 * src_w + x1) * 3;

                let w00 = wy0 * wx0;
                let w01 = wy0 * wx;
                let w10 = wy * wx0;
                let w11 = wy * wx;

                let dst_idx = out_row + info.pad_x + dx;
                for c in 0..3 {
                    let v = w00 * rgb[i00 + c] as f32
                        + w01 * rgb[i01 + c] as f32
                        + w10 * rgb[i10 + c] as f32
                        + w11 * rgb[i11 + c] as f32;
                    out_chw[c * plane + dst_idx] = v * inv_255;
                }
            }
        }
    }

    Ok(info)
}

/// Configuration for ONNX fretboard pose inference.
#[derive(Debug, Clone, Copy)]
pub struct PoseDetectorConfig {
    pub input_width: usize,
    pub input_height: usize,
    pub intra_threads: usize,
}

impl Default for PoseDetectorConfig {
    fn default() -> Self {
        Self {
            input_width: DEFAULT_POSE_INPUT_W,
            input_height: DEFAULT_POSE_INPUT_H,
            intra_threads: 2,
        }
    }
}

/// ONNX Runtime wrapper for the 8-keypoint Fretboard Pose Detector (`models/fretboard_pose.onnx`).
pub struct PoseDetector {
    session: Session,
    config: PoseDetectorConfig,
    input_buf: Vec<f32>,
}

impl PoseDetector {
    /// Load an ONNX fretboard pose model from disk with latency-tuned ONNX Runtime options.
    pub fn from_file(
        model_path: impl AsRef<Path>,
        config: PoseDetectorConfig,
    ) -> Result<Self, VisionError> {
        let path = model_path.as_ref();
        if !path.exists() {
            return Err(VisionError::ModelNotFound(path.display().to_string()));
        }

        let env = shared_ort_env()?;
        let session = Session::builder(&env)
            .map_err(|e| VisionError::Ort(e.to_string()))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| VisionError::Ort(e.to_string()))?
            .with_intra_threads(config.intra_threads.max(1))
            .map_err(|e| VisionError::Ort(e.to_string()))?
            .with_inter_threads(1)
            .map_err(|e| VisionError::Ort(e.to_string()))?
            .with_parallel_execution(false)
            .map_err(|e| VisionError::Ort(e.to_string()))?
            .with_memory_pattern(true)
            .map_err(|e| VisionError::Ort(e.to_string()))?
            .with_intra_op_spinning(false)
            .map_err(|e| VisionError::Ort(e.to_string()))?
            .with_inter_op_spinning(false)
            .map_err(|e| VisionError::Ort(e.to_string()))?
            .with_dimension_override("batch", 1)
            .map_err(|e| VisionError::Ort(e.to_string()))?
            .commit_from_file(path)
            .map_err(|e| VisionError::Ort(e.to_string()))?;

        let input_buf = vec![0.0_f32; 3 * config.input_height * config.input_width];
        Ok(Self {
            session,
            config,
            input_buf,
        })
    }

    pub fn config(&self) -> PoseDetectorConfig {
        self.config
    }

    /// Run letterbox preprocessing + ONNX Runtime inference + unletterbox postprocessing
    /// on an interleaved RGB24 image buffer, returning `[Keypoint2D; 8]` in source pixel coords.
    pub fn detect(
        &mut self,
        rgb: &[u8],
        width: usize,
        height: usize,
    ) -> Result<[Keypoint2D; NUM_CANONICAL_KEYPOINTS], VisionError> {
        let info = letterbox_rgb_to_chw(
            rgb,
            width,
            height,
            self.config.input_width,
            self.config.input_height,
            &mut self.input_buf,
        )?;

        let shape = [1usize, 3, self.config.input_height, self.config.input_width];
        let input_tensor = TensorRef::from_array_view((shape, self.input_buf.as_slice()))
            .map_err(|e| VisionError::Ort(e.to_string()))?;
        let outputs = self
            .session
            .run(ort::inputs!["images" => input_tensor])
            .map_err(|e| VisionError::Ort(e.to_string()))?;

        let (out_shape, out_data) = outputs["keypoints"]
            .try_extract_tensor::<f32>()
            .map_err(|e| VisionError::Ort(e.to_string()))?;
        let expected_len = NUM_CANONICAL_KEYPOINTS * 3;
        if out_data.len() < expected_len {
            return Err(VisionError::InvalidOutputShape(format!(
                "{out_shape:?} (len={}, expected >= {expected_len})",
                out_data.len()
            )));
        }

        let mut kps = [Keypoint2D::default(); NUM_CANONICAL_KEYPOINTS];
        for i in 0..NUM_CANONICAL_KEYPOINTS {
            let xn = out_data[i * 3] as f64;
            let yn = out_data[i * 3 + 1] as f64;
            let conf = (out_data[i * 3 + 2] as f64).clamp(0.0, 1.0);
            let (px, py) = info.unproject_norm(xn, yn);
            kps[i] = Keypoint2D {
                x: px,
                y: py,
                confidence: conf,
            };
        }
        Ok(kps)
    }
}

/// Convert `[Keypoint2D; 8]` into `fretsight_geom::KeypointObservation`s ready for RANSAC homography.
pub fn keypoints_to_observations(
    kps: &[Keypoint2D; NUM_CANONICAL_KEYPOINTS],
) -> Vec<KeypointObservation> {
    kps.iter()
        .enumerate()
        .map(|(index, kp)| KeypointObservation {
            index,
            x: kp.x,
            y: kp.y,
            confidence: kp.confidence,
        })
        .collect()
}
