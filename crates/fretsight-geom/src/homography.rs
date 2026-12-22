use nalgebra::{DMatrix, Matrix3, Vector2, Vector3};
use rand::rngs::StdRng;
use rand::{seq::SliceRandom, SeedableRng};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::profile::GuitarProfile;

#[derive(Debug, Error)]
pub enum HomographyError {
    #[error("need at least 4 point correspondences, got {0}")]
    InsufficientPoints(usize),
    #[error("point configuration is degenerate or collinear")]
    DegenerateConfiguration,
    #[error("failed to invert homography matrix")]
    SingularMatrix,
    #[error("RANSAC failed to find a valid model with at least {min_inliers} inliers")]
    RansacFailed { min_inliers: usize },
}

/// A detected fretboard keypoint observation in image pixel coordinates.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct KeypointObservation {
    /// Canonical keypoint index `0..8` (`KP0..KP7`).
    pub index: usize,
    /// Image X coordinate in pixels.
    pub x: f64,
    /// Image Y coordinate in pixels.
    pub y: f64,
    /// Detector confidence in `[0.0, 1.0]`.
    pub confidence: f64,
}

/// Configuration parameters for RANSAC homography estimation.
#[derive(Debug, Clone, Copy)]
pub struct RansacConfig {
    /// Forward reprojection error threshold in pixels to classify a correspondence as an inlier.
    pub reprojection_threshold_px: f64,
    /// Minimum number of inliers required for a valid fit (must be >= 4).
    pub min_inliers: usize,
    /// Minimum keypoint confidence to include in estimation.
    pub min_confidence: f64,
    /// Maximum random RANSAC iterations when `N > 10` (for `N <= 10`, all 4-subsets are checked exhaustively).
    pub max_iterations: usize,
    /// Deterministic RNG seed for `N > 10`.
    pub seed: u64,
    /// Run Gauss-Newton / Levenberg-Marquardt nonlinear refinement on the inlier set.
    pub refine_inliers: bool,
}

impl Default for RansacConfig {
    fn default() -> Self {
        Self {
            reprojection_threshold_px: 4.0,
            min_inliers: 4,
            min_confidence: 0.25,
            max_iterations: 256,
            seed: 42,
            refine_inliers: true,
        }
    }
}

/// Result of a RANSAC homography fit, including inlier telemetry.
#[derive(Debug, Clone)]
pub struct HomographyFit {
    pub homography: Homography,
    /// Indices into the input correspondence slice that were classified as inliers.
    pub inlier_indices: Vec<usize>,
    /// Mean L2 reprojection error in pixels across all inliers.
    pub mean_reproj_error_px: f64,
    /// Maximum L2 reprojection error in pixels across all inliers.
    pub max_inlier_error_px: f64,
}

/// Planar projective transformation `H: (u, v) -> (x, y)` between canonical fretboard space
/// and image pixel space, storing both `H` and `H^-1`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Homography {
    h: Matrix3<f64>,
    h_inv: Matrix3<f64>,
}

impl Homography {
    /// Construct a `Homography` from a 3x3 matrix, normalizing `h[(2, 2)]` and precomputing `H^-1`.
    pub fn from_matrix(mut h: Matrix3<f64>) -> Result<Self, HomographyError> {
        if !h.iter().all(|v| v.is_finite()) {
            return Err(HomographyError::SingularMatrix);
        }
        let scale = if h[(2, 2)].abs() > 1e-12 {
            h[(2, 2)]
        } else {
            let norm = h.norm();
            if norm < 1e-12 {
                return Err(HomographyError::SingularMatrix);
            }
            norm
        };
        h /= scale;

        let det = h.determinant();
        if !det.is_finite() || det.abs() < 1e-12 {
            return Err(HomographyError::SingularMatrix);
        }
        let h_inv = h.try_inverse().ok_or(HomographyError::SingularMatrix)?;
        Ok(Self { h, h_inv })
    }

    /// Raw 3x3 homography matrix `H`.
    #[inline]
    pub fn matrix(&self) -> &Matrix3<f64> {
        &self.h
    }

    /// Precomputed inverse 3x3 homography matrix `H^-1`.
    #[inline]
    pub fn inverse_matrix(&self) -> &Matrix3<f64> {
        &self.h_inv
    }

    /// Forward project canonical `(u, v)` to image pixel coordinates `(x, y)`.
    #[inline]
    pub fn project(&self, u: f64, v: f64) -> (f64, f64) {
        let p = self.h * Vector3::new(u, v, 1.0);
        let w = if p.z.abs() < 1e-12 {
            1e-12_f64.copysign(p.z)
        } else {
            p.z
        };
        (p.x / w, p.y / w)
    }

    /// Inverse project image pixel coordinates `(x, y)` back to canonical fretboard `(u, v)`.
    #[inline]
    pub fn unproject(&self, x: f64, y: f64) -> Option<(f64, f64)> {
        let p = self.h_inv * Vector3::new(x, y, 1.0);
        if !p.z.is_finite() || p.z.abs() < 1e-12 {
            return None;
        }
        Some((p.x / p.z, p.y / p.z))
    }

    /// Convenience helper mapping an image pixel `(x, y)` directly to `(fret, string)`.
    #[inline]
    pub fn pixel_to_fret_string(&self, profile: &GuitarProfile, x: f64, y: f64) -> Option<(f32, f32)> {
        let (u, v) = self.unproject(x, y)?;
        Some(profile.uv_to_fret_string(u, v))
    }

    /// Project the 4 canonical reference corners `[(0,0), (0,1), (1,1), (1,0)]` into pixel coordinates.
    pub fn project_ref_corners(&self) -> [(f64, f64); 4] {
        [
            self.project(0.0, 0.0),
            self.project(0.0, 1.0),
            self.project(1.0, 1.0),
            self.project(1.0, 0.0),
        ]
    }

    /// Reconstruct a `Homography` from the 4 projected canonical reference corners
    /// corresponding to `[(0,0), (0,1), (1,1), (1,0)]`.
    pub fn from_ref_corners(corners: &[(f64, f64); 4]) -> Result<Self, HomographyError> {
        let src = [(0.0, 0.0), (0.0, 1.0), (1.0, 1.0), (1.0, 0.0)];
        Self::solve_dlt(&src, corners)
    }

    /// Forward L2 reprojection error in pixels for a single correspondence `(u, v) -> (x, y)`.
    #[inline]
    pub fn reprojection_error(&self, src: (f64, f64), dst: (f64, f64)) -> f64 {
        let (px, py) = self.project(src.0, src.1);
        ((px - dst.0).powi(2) + (py - dst.1).powi(2)).sqrt()
    }

    /// Solve planar homography via Hartley-normalized Direct Linear Transform (DLT).
    pub fn solve_dlt(src: &[(f64, f64)], dst: &[(f64, f64)]) -> Result<Self, HomographyError> {
        let n = src.len();
        if n != dst.len() || n < 4 {
            return Err(HomographyError::InsufficientPoints(n.min(dst.len())));
        }

        let (t_src, src_norm) = hartley_normalize(src).ok_or(HomographyError::DegenerateConfiguration)?;
        let (t_dst, dst_norm) = hartley_normalize(dst).ok_or(HomographyError::DegenerateConfiguration)?;

        // Ensure at least 9 rows so nalgebra's thin SVD always returns all 9 right singular vectors
        // (including the 9th nullspace vector when `n == 4`, where `2 * n == 8`).
        let rows = (2 * n).max(9);
        let mut a = DMatrix::<f64>::zeros(rows, 9);
        for i in 0..n {
            let (u, v) = src_norm[i];
            let (x, y) = dst_norm[i];
            let r0 = 2 * i;
            let r1 = 2 * i + 1;

            a[(r0, 0)] = -u;
            a[(r0, 1)] = -v;
            a[(r0, 2)] = -1.0;
            a[(r0, 6)] = x * u;
            a[(r0, 7)] = x * v;
            a[(r0, 8)] = x;

            a[(r1, 3)] = -u;
            a[(r1, 4)] = -v;
            a[(r1, 5)] = -1.0;
            a[(r1, 6)] = y * u;
            a[(r1, 7)] = y * v;
            a[(r1, 8)] = y;
        }

        let svd = a.svd(false, true);
        let v_t = svd.v_t.ok_or(HomographyError::DegenerateConfiguration)?;

        // Explicitly find the right singular vector with the smallest singular value.
        let mut min_idx = 0usize;
        let mut min_sv = f64::INFINITY;
        for (i, &sv) in svd.singular_values.iter().enumerate() {
            if sv < min_sv {
                min_sv = sv;
                min_idx = i;
            }
        }
        let null_row = v_t.row(min_idx);
        let h_norm = Matrix3::new(
            null_row[0],
            null_row[1],
            null_row[2],
            null_row[3],
            null_row[4],
            null_row[5],
            null_row[6],
            null_row[7],
            null_row[8],
        );

        let t_dst_inv = t_dst
            .try_inverse()
            .ok_or(HomographyError::DegenerateConfiguration)?;
        let h = t_dst_inv * h_norm * t_src;
        Self::from_matrix(h)
    }

    /// Solve planar homography robustly using RANSAC (exhaustive over all 4-point subsets when
    /// `N <= 10`, guaranteeing deterministic recovery even with 3–4 severe outliers out of 8 keypoints).
    pub fn solve_ransac(
        src: &[(f64, f64)],
        dst: &[(f64, f64)],
        config: RansacConfig,
    ) -> Result<HomographyFit, HomographyError> {
        let n = src.len();
        if n != dst.len() || n < 4 {
            return Err(HomographyError::InsufficientPoints(n.min(dst.len())));
        }
        let min_inliers = config.min_inliers.max(4);
        let thresh = config.reprojection_threshold_px.max(1e-6);
        let thresh_sq = thresh * thresh;

        let candidate_subsets: Vec<[usize; 4]> = if n <= 10 {
            let mut subsets = Vec::new();
            for i in 0..n {
                for j in (i + 1)..n {
                    for k in (j + 1)..n {
                        for l in (k + 1)..n {
                            subsets.push([i, j, k, l]);
                        }
                    }
                }
            }
            subsets
        } else {
            let mut rng = StdRng::seed_from_u64(config.seed);
            let mut indices: Vec<usize> = (0..n).collect();
            let mut subsets = Vec::with_capacity(config.max_iterations);
            for _ in 0..config.max_iterations {
                indices.shuffle(&mut rng);
                subsets.push([indices[0], indices[1], indices[2], indices[3]]);
            }
            subsets
        };

        let mut best_inliers: Vec<usize> = Vec::new();
        let mut best_msac_cost = f64::INFINITY;
        let mut best_homography: Option<Homography> = None;

        for subset in candidate_subsets {
            let s4 = [src[subset[0]], src[subset[1]], src[subset[2]], src[subset[3]]];
            let d4 = [dst[subset[0]], dst[subset[1]], dst[subset[2]], dst[subset[3]]];

            if !is_non_degenerate_quad(&s4, 1e-6) || !is_non_degenerate_quad(&d4, 1e-2) {
                continue;
            }

            let candidate = match Self::solve_dlt(&s4, &d4) {
                Ok(h) => h,
                Err(_) => continue,
            };

            if !has_consistent_chirality(&candidate, &s4) {
                continue;
            }

            let mut inliers = Vec::with_capacity(n);
            let mut msac_cost = 0.0;
            for i in 0..n {
                let err = candidate.reprojection_error(src[i], dst[i]);
                let err_sq = err * err;
                if err_sq < thresh_sq {
                    inliers.push(i);
                    msac_cost += err_sq;
                } else {
                    msac_cost += thresh_sq;
                }
            }

            let is_better = inliers.len() > best_inliers.len()
                || (inliers.len() == best_inliers.len() && msac_cost < best_msac_cost);

            if is_better && inliers.len() >= min_inliers {
                best_inliers = inliers;
                best_msac_cost = msac_cost;
                best_homography = Some(candidate);
            }
        }

        let initial = best_homography.ok_or(HomographyError::RansacFailed { min_inliers })?;

        // Refit normalized DLT on all discovered inliers.
        let inlier_src: Vec<(f64, f64)> = best_inliers.iter().map(|&i| src[i]).collect();
        let inlier_dst: Vec<(f64, f64)> = best_inliers.iter().map(|&i| dst[i]).collect();

        let mut refined = Self::solve_dlt(&inlier_src, &inlier_dst).unwrap_or(initial);
        if config.refine_inliers && inlier_src.len() >= 4 {
            if let Some(lm) = refine_homography_lm(refined, &inlier_src, &inlier_dst, 8) {
                refined = lm;
            }
        }

        // Re-evaluate final inlier set with refined homography.
        let mut final_inliers = Vec::with_capacity(n);
        let mut sum_err = 0.0;
        let mut max_err = 0.0_f64;
        for i in 0..n {
            let err = refined.reprojection_error(src[i], dst[i]);
            if err < thresh {
                final_inliers.push(i);
                sum_err += err;
                max_err = max_err.max(err);
            }
        }

        if final_inliers.len() < min_inliers {
            // Fall back to pre-refinement inliers if refinement somehow drifted.
            let mut sum_prev = 0.0;
            let mut max_prev = 0.0_f64;
            for &i in &best_inliers {
                let err = initial.reprojection_error(src[i], dst[i]);
                sum_prev += err;
                max_prev = max_prev.max(err);
            }
            return Ok(HomographyFit {
                homography: initial,
                mean_reproj_error_px: sum_prev / best_inliers.len() as f64,
                max_inlier_error_px: max_prev,
                inlier_indices: best_inliers,
            });
        }

        Ok(HomographyFit {
            homography: refined,
            mean_reproj_error_px: sum_err / final_inliers.len() as f64,
            max_inlier_error_px: max_err,
            inlier_indices: final_inliers,
        })
    }

    /// Fit a fretboard homography directly from detected `KeypointObservation`s and a `GuitarProfile`.
    pub fn fit_from_keypoints(
        profile: &GuitarProfile,
        observations: &[KeypointObservation],
        config: RansacConfig,
    ) -> Result<HomographyFit, HomographyError> {
        let canonical = profile.canonical_keypoints();
        let mut src = Vec::with_capacity(observations.len());
        let mut dst = Vec::with_capacity(observations.len());
        let mut orig_indices = Vec::with_capacity(observations.len());

        for (obs_idx, obs) in observations.iter().enumerate() {
            if obs.index < canonical.len()
                && obs.confidence >= config.min_confidence
                && obs.x.is_finite()
                && obs.y.is_finite()
            {
                src.push(canonical[obs.index]);
                dst.push((obs.x, obs.y));
                orig_indices.push(obs_idx);
            }
        }

        let mut fit = Self::solve_ransac(&src, &dst, config)?;
        fit.inlier_indices = fit
            .inlier_indices
            .into_iter()
            .map(|i| orig_indices[i])
            .collect();
        Ok(fit)
    }
}

/// Convenience free function converting canonical `(u, v)` coordinates to continuous `(fret, string)`.
#[inline]
pub fn uv_to_fret_string(profile: &GuitarProfile, u: f64, v: f64) -> (f32, f32) {
    profile.uv_to_fret_string(u, v)
}

/// Hartley isotropic point normalization: zero mean and mean distance `sqrt(2)`.
fn hartley_normalize(pts: &[(f64, f64)]) -> Option<(Matrix3<f64>, Vec<(f64, f64)>)> {
    let n = pts.len() as f64;
    if n < 1.0 {
        return None;
    }
    let (mut mx, mut my) = (0.0, 0.0);
    for &(x, y) in pts {
        mx += x;
        my += y;
    }
    mx /= n;
    my /= n;

    let mut mean_dist = 0.0;
    for &(x, y) in pts {
        mean_dist += ((x - mx).powi(2) + (y - my).powi(2)).sqrt();
    }
    mean_dist /= n;
    if !mean_dist.is_finite() || mean_dist < 1e-12 {
        return None;
    }

    let s = std::f64::consts::SQRT_2 / mean_dist;
    let t = Matrix3::new(s, 0.0, -s * mx, 0.0, s, -s * my, 0.0, 0.0, 1.0);
    let normalized = pts
        .iter()
        .map(|&(x, y)| ((x - mx) * s, (y - my) * s))
        .collect();
    Some((t, normalized))
}

/// Verify that no 3 of the 4 points are collinear.
fn is_non_degenerate_quad(pts: &[(f64, f64); 4], min_area: f64) -> bool {
    const TRIPLES: [(usize, usize, usize); 4] = [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)];
    for (a, b, c) in TRIPLES {
        let p0 = Vector2::new(pts[a].0, pts[a].1);
        let p1 = Vector2::new(pts[b].0, pts[b].1);
        let p2 = Vector2::new(pts[c].0, pts[c].1);
        let area2 = ((p1.x - p0.x) * (p2.y - p0.y) - (p1.y - p0.y) * (p2.x - p0.x)).abs();
        if area2 < 2.0 * min_area {
            return false;
        }
    }
    true
}

/// Ensure all 4 points lie on the same side of the line at infinity under `H`.
fn has_consistent_chirality(h: &Homography, src: &[(f64, f64); 4]) -> bool {
    let m = h.matrix();
    let mut sign = 0.0_f64;
    for &(u, v) in src {
        let w = m[(2, 0)] * u + m[(2, 1)] * v + m[(2, 2)];
        if w.abs() < 1e-9 {
            return false;
        }
        if sign == 0.0 {
            sign = w.signum();
        } else if w.signum() != sign {
            return false;
        }
    }
    true
}

/// Damped Gauss-Newton (Levenberg-Marquardt) nonlinear refinement of the 8 free parameters of `H`
/// (with `h22 = 1.0`), minimizing exact forward L2 reprojection error.
fn refine_homography_lm(
    initial: Homography,
    src: &[(f64, f64)],
    dst: &[(f64, f64)],
    max_iters: usize,
) -> Option<Homography> {
    let m = initial.matrix();
    if m[(2, 2)].abs() < 1e-9 {
        return None;
    }
    let mut p = [
        m[(0, 0)] / m[(2, 2)],
        m[(0, 1)] / m[(2, 2)],
        m[(0, 2)] / m[(2, 2)],
        m[(1, 0)] / m[(2, 2)],
        m[(1, 1)] / m[(2, 2)],
        m[(1, 2)] / m[(2, 2)],
        m[(2, 0)] / m[(2, 2)],
        m[(2, 1)] / m[(2, 2)],
    ];

    let eval_cost = |params: &[f64; 8]| -> f64 {
        let mut cost = 0.0;
        for (&(u, v), &(x, y)) in src.iter().zip(dst.iter()) {
            let w = params[6] * u + params[7] * v + 1.0;
            if w.abs() < 1e-9 {
                return f64::INFINITY;
            }
            let px = (params[0] * u + params[1] * v + params[2]) / w;
            let py = (params[3] * u + params[4] * v + params[5]) / w;
            cost += (px - x).powi(2) + (py - y).powi(2);
        }
        cost
    };

    let mut current_cost = eval_cost(&p);
    let mut lambda = 1e-3;

    for _ in 0..max_iters {
        let mut jtj = nalgebra::SMatrix::<f64, 8, 8>::zeros();
        let mut jtr = nalgebra::SVector::<f64, 8>::zeros();

        for (&(u, v), &(x, y)) in src.iter().zip(dst.iter()) {
            let w = p[6] * u + p[7] * v + 1.0;
            if w.abs() < 1e-9 {
                return None;
            }
            let inv_w = 1.0 / w;
            let px = (p[0] * u + p[1] * v + p[2]) * inv_w;
            let py = (p[3] * u + p[4] * v + p[5]) * inv_w;
            let rx = px - x;
            let ry = py - y;

            let jx = nalgebra::SVector::<f64, 8>::from([
                u * inv_w,
                v * inv_w,
                inv_w,
                0.0,
                0.0,
                0.0,
                -px * u * inv_w,
                -px * v * inv_w,
            ]);
            let jy = nalgebra::SVector::<f64, 8>::from([
                0.0,
                0.0,
                0.0,
                u * inv_w,
                v * inv_w,
                inv_w,
                -py * u * inv_w,
                -py * v * inv_w,
            ]);

            jtj += jx * jx.transpose() + jy * jy.transpose();
            jtr += jx * rx + jy * ry;
        }

        let mut damped = jtj;
        for d in 0..8 {
            damped[(d, d)] += lambda * (jtj[(d, d)].max(1e-6));
        }

        let delta = match damped.lu().solve(&(-jtr)) {
            Some(d) => d,
            None => {
                lambda *= 10.0;
                continue;
            }
        };

        let mut next_p = p;
        for i in 0..8 {
            next_p[i] += delta[i];
        }
        let next_cost = eval_cost(&next_p);
        if next_cost < current_cost {
            let improvement = current_cost - next_cost;
            p = next_p;
            current_cost = next_cost;
            lambda = (lambda * 0.3).max(1e-9);
            if improvement < 1e-12 {
                break;
            }
        } else {
            lambda = (lambda * 10.0).min(1e9);
        }
    }

    let h = Matrix3::new(p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], 1.0);
    Homography::from_matrix(h).ok()
}
