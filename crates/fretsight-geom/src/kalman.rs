use nalgebra::{Matrix2, Matrix2x4, Matrix4, Matrix4x2, Vector2, Vector4};

use crate::homography::{Homography, HomographyError};

/// Configuration for the Constant-Velocity Kalman filter smoothing the 4 projected fretboard corners.
#[derive(Debug, Clone, Copy)]
pub struct KalmanConfig {
    /// Acceleration process noise spectral density (`px^2 / s^4` equivalent scaling).
    /// Smaller values yield smoother trajectories; larger values track faster neck snaps.
    pub process_noise_accel: f64,
    /// Measurement position noise variance in `px^2` (e.g. `4.0` corresponds to `sigma = 2.0 px`).
    pub measurement_noise_var: f64,
    /// Initial velocity variance when initializing on the first frame (`(px/s)^2`).
    pub initial_velocity_var: f64,
    /// Velocity damping factor per dropped/occluded frame (`0 < damping <= 1`) so coasting
    /// decelerates gently rather than drifting off screen.
    pub coast_velocity_damping: f64,
    /// Maximum consecutive dropped/occluded frames before marking the track as stale/lost.
    pub max_coast_frames: usize,
}

impl Default for KalmanConfig {
    fn default() -> Self {
        Self {
            process_noise_accel: 1200.0,
            measurement_noise_var: 9.0,
            initial_velocity_var: 250.0,
            coast_velocity_damping: 0.92,
            max_coast_frames: 20,
        }
    }
}

/// Single 2D constant-velocity Kalman filter tracking state `[x, y, vx, vy]^T`.
#[derive(Debug, Clone)]
struct Corner2DKalman {
    x: Vector4<f64>,
    p: Matrix4<f64>,
}

impl Corner2DKalman {
    fn new(px: f64, py: f64, meas_var: f64, init_vel_var: f64) -> Self {
        Self {
            x: Vector4::new(px, py, 0.0, 0.0),
            p: Matrix4::from_diagonal(&Vector4::new(
                meas_var,
                meas_var,
                init_vel_var,
                init_vel_var,
            )),
        }
    }

    fn predict(&mut self, dt: f64, accel_var: f64) {
        let f = Matrix4::new(
            1.0, 0.0, dt, 0.0,
            0.0, 1.0, 0.0, dt,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        );

        let dt2 = dt * dt;
        let dt3 = dt2 * dt;
        let dt4 = dt2 * dt2;
        let q11 = 0.25 * dt4 * accel_var;
        let q13 = 0.5 * dt3 * accel_var;
        let q33 = dt2 * accel_var;

        let q = Matrix4::new(
            q11, 0.0, q13, 0.0,
            0.0, q11, 0.0, q13,
            q13, 0.0, q33, 0.0,
            0.0, q13, 0.0, q33,
        );

        self.x = f * self.x;
        self.p = f * self.p * f.transpose() + q;
    }

    fn update(&mut self, meas_x: f64, meas_y: f64, meas_var: f64) {
        let h = Matrix2x4::new(
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
        );
        let z = Vector2::new(meas_x, meas_y);
        let y = z - h * self.x;

        let r = Matrix2::new(meas_var, 0.0, 0.0, meas_var);
        let s = h * self.p * h.transpose() + r;
        let s_inv = match s.try_inverse() {
            Some(inv) => inv,
            None => return,
        };

        let k: Matrix4x2<f64> = self.p * h.transpose() * s_inv;
        self.x += k * y;

        // Joseph stabilized covariance update for numerical symmetry & PSD preservation.
        let i_kh = Matrix4::identity() - k * h;
        self.p = i_kh * self.p * i_kh.transpose() + k * r * k.transpose();
    }

    fn damp_velocity(&mut self, factor: f64) {
        self.x[2] *= factor;
        self.x[3] *= factor;
    }

    #[inline]
    fn position(&self) -> (f64, f64) {
        (self.x[0], self.x[1])
    }

    #[inline]
    fn velocity(&self) -> (f64, f64) {
        (self.x[2], self.x[3])
    }
}

/// Constant-Velocity Kalman smoother operating over the 4 projected fretboard corners
/// (8-D position + 8-D velocity = 16-D block-diagonal state).
///
/// Gracefully handles dropped or fully-occluded frames via damped constant-velocity prediction.
#[derive(Debug, Clone)]
pub struct CornerKalmanFilter {
    config: KalmanConfig,
    corners: Option<[Corner2DKalman; 4]>,
    missed_frames: usize,
}

impl CornerKalmanFilter {
    pub fn new(config: KalmanConfig) -> Self {
        Self {
            config,
            corners: None,
            missed_frames: 0,
        }
    }

    /// Reset filter state (e.g., after a scene cut or prolonged tracking loss).
    pub fn reset(&mut self) {
        self.corners = None;
        self.missed_frames = 0;
    }

    /// Returns true if the filter currently holds an active track.
    #[inline]
    pub fn is_initialized(&self) -> bool {
        self.corners.is_some()
    }

    /// Number of consecutive frames coasted without a valid visual measurement.
    #[inline]
    pub fn missed_frames(&self) -> usize {
        self.missed_frames
    }

    /// Step the filter with an optional new corner measurement (4 projected canonical corners)
    /// and elapsed time `dt` in seconds.
    ///
    /// - If `measurement` is `Some(corners)`: predicts and updates all 4 corners.
    /// - If `measurement` is `None` (dropped/occluded frame): predicts using constant velocity
    ///   with gentle velocity damping up to `max_coast_frames`, then returns `None` if track is lost.
    pub fn step(
        &mut self,
        measurement: Option<&[(f64, f64); 4]>,
        dt: f64,
    ) -> Option<[(f64, f64); 4]> {
        self.step_with_noise_scale(measurement, dt, 1.0)
    }

    /// Same as `step`, allowing per-frame scaling of measurement noise variance
    /// (e.g., inflating `R` when RANSAC reprojection error is elevated or fewer keypoints are visible).
    pub fn step_with_noise_scale(
        &mut self,
        measurement: Option<&[(f64, f64); 4]>,
        dt: f64,
        meas_var_scale: f64,
    ) -> Option<[(f64, f64); 4]> {
        let dt = dt.clamp(1e-4, 0.5);
        let meas_var = (self.config.measurement_noise_var * meas_var_scale.max(0.1)).max(1e-4);

        match measurement {
            Some(meas) => {
                self.missed_frames = 0;
                match &mut self.corners {
                    None => {
                        let init = [
                            Corner2DKalman::new(meas[0].0, meas[0].1, meas_var, self.config.initial_velocity_var),
                            Corner2DKalman::new(meas[1].0, meas[1].1, meas_var, self.config.initial_velocity_var),
                            Corner2DKalman::new(meas[2].0, meas[2].1, meas_var, self.config.initial_velocity_var),
                            Corner2DKalman::new(meas[3].0, meas[3].1, meas_var, self.config.initial_velocity_var),
                        ];
                        self.corners = Some(init);
                    }
                    Some(filters) => {
                        for (f, &(mx, my)) in filters.iter_mut().zip(meas.iter()) {
                            f.predict(dt, self.config.process_noise_accel);
                            f.update(mx, my, meas_var);
                        }
                    }
                }
                self.positions()
            }
            None => {
                let filters = self.corners.as_mut()?;
                self.missed_frames += 1;
                if self.missed_frames > self.config.max_coast_frames {
                    self.corners = None;
                    return None;
                }
                for f in filters.iter_mut() {
                    f.predict(dt, self.config.process_noise_accel);
                    f.damp_velocity(self.config.coast_velocity_damping);
                }
                self.positions()
            }
        }
    }

    /// Convenience helper: smooth a detected `Homography` (or coast on `None`) and return the
    /// reconstructed smoothed `Homography`.
    pub fn step_homography(
        &mut self,
        measurement: Option<&Homography>,
        dt: f64,
    ) -> Result<Option<Homography>, HomographyError> {
        let meas_corners = measurement.map(|h| h.project_ref_corners());
        match self.step(meas_corners.as_ref(), dt) {
            Some(smoothed) => Ok(Some(Homography::from_ref_corners(&smoothed)?)),
            None => Ok(None),
        }
    }

    /// Current smoothed corner positions `[(x0, y0), ..., (x3, y3)]`.
    pub fn positions(&self) -> Option<[(f64, f64); 4]> {
        let f = self.corners.as_ref()?;
        Some([
            f[0].position(),
            f[1].position(),
            f[2].position(),
            f[3].position(),
        ])
    }

    /// Current estimated corner velocities `[(vx0, vy0), ..., (vx3, vy3)]` in `px/s`.
    pub fn velocities(&self) -> Option<[(f64, f64); 4]> {
        let f = self.corners.as_ref()?;
        Some([
            f[0].velocity(),
            f[1].velocity(),
            f[2].velocity(),
            f[3].velocity(),
        ])
    }
}
