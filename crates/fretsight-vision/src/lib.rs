//! `fretsight-vision`: ONNX Runtime (`ort`) 8-keypoint fretboard pose detector and
//! inverse-homography fretting hand-zone estimator (optional ONNX + fast built-in fallback).

pub mod hand;
pub mod pose;

pub use hand::{
    HandZoneConfig, HandZoneEstimator, HAND_ROI_H, HAND_ROI_MAX_FRET, HAND_ROI_W,
};
pub use pose::{
    keypoints_to_observations, letterbox_rgb_to_chw, Keypoint2D, LetterboxInfo, PoseDetector,
    PoseDetectorConfig, VisionError, DEFAULT_POSE_INPUT_H, DEFAULT_POSE_INPUT_W,
};

#[cfg(test)]
mod tests {
    use super::*;
    use fretsight_geom::{GuitarProfile, Homography};
    use std::path::Path;

    #[test]
    fn test_letterbox_roundtrip_720p() {
        let info = LetterboxInfo::compute(1280, 720, 320, 192);
        assert!((info.scale - 0.25).abs() < 1e-9);
        assert_eq!(info.new_w, 320);
        assert_eq!(info.new_h, 180);
        assert_eq!(info.pad_x, 0);
        assert_eq!(info.pad_y, 6);

        // Verify a 720p pixel round-trips through normalized letterbox coords cleanly.
        let (x_src, y_src) = (640.0, 360.0);
        let xn = (x_src * info.scale + info.pad_x as f64) / info.dst_w as f64;
        let yn = (y_src * info.scale + info.pad_y as f64) / info.dst_h as f64;
        let (rx, ry) = info.unproject_norm(xn, yn);
        assert!((rx - x_src).abs() < 1e-9);
        assert!((ry - y_src).abs() < 1e-9);
    }

    #[test]
    fn test_letterbox_rgb_to_chw_values() {
        let w = 640usize;
        let h = 360usize;
        let mut rgb = vec![0u8; w * h * 3];
        for px in rgb.chunks_exact_mut(3) {
            px[0] = 255;
            px[1] = 128;
            px[2] = 0;
        }
        let mut chw = vec![0.0_f32; 3 * 192 * 320];
        let info = letterbox_rgb_to_chw(&rgb, w, h, 320, 192, &mut chw).expect("letterbox");
        assert_eq!(info.pad_y, 6);
        let plane = 320 * 192;
        // Padding row 0 should equal 114/255.
        assert!((chw[0] - 114.0 / 255.0).abs() < 1e-4);
        // Active center pixel should match [1.0, ~0.502, 0.0].
        let mid = 96 * 320 + 160;
        assert!((chw[mid] - 1.0).abs() < 1e-3);
        assert!((chw[plane + mid] - 128.0 / 255.0).abs() < 1e-2);
        assert!(chw[2 * plane + mid].abs() < 1e-3);
    }

    #[test]
    fn test_builtin_hand_zone_estimator_locates_synthetic_hand() {
        let profile = GuitarProfile::epiphone_lp_junior();
        let w = 1280usize;
        let h = 720usize;
        let mut rgb = vec![24u8; w * h * 3]; // Dark ebony fretboard & dark studio background

        let src = [(0.0, 0.0), (0.0, 1.0), (1.0, 1.0), (1.0, 0.0)];
        let dst = [(160.0, 340.0), (165.0, 420.0), (1040.0, 310.0), (1035.0, 230.0)];
        let hom = Homography::solve_dlt(&src, &dst).expect("homography");

        // Paint a realistic warm skin-tone hand blob over frets 5.5 .. 8.5.
        let u_lo = profile.fret_u(5.5);
        let u_hi = profile.fret_u(8.5);
        for y in 0..h {
            for x in 0..w {
                if let Some((u, v)) = hom.unproject(x as f64, y as f64) {
                    if u >= u_lo && u <= u_hi && (-0.05..=1.25).contains(&v) {
                        let idx = (y * w + x) * 3;
                        rgb[idx] = 204;     // R
                        rgb[idx + 1] = 154; // G
                        rgb[idx + 2] = 120; // B
                    }
                }
            }
        }

        let mut est = HandZoneEstimator::built_in(HandZoneConfig::default());
        let hz = est
            .estimate(&rgb, w, h, &profile, &hom)
            .expect("estimate ok")
            .expect("should detect hand");
        assert!(
            (hz.center_fret - 7.0).abs() < 0.75,
            "Expected hand center near fret 7.0, got {:.2}",
            hz.center_fret
        );
        assert!(hz.confidence > 0.7);
    }

    #[test]
    fn test_onnx_hand_zone_if_present() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/hand_zone.onnx");
        if !path.exists() {
            return;
        }
        let profile = GuitarProfile::epiphone_lp_junior();
        let w = 640usize;
        let h = 360usize;
        let mut rgb = vec![24u8; w * h * 3];
        let src = [(0.0, 0.0), (0.0, 1.0), (1.0, 1.0), (1.0, 0.0)];
        let dst = [(80.0, 170.0), (82.0, 210.0), (520.0, 155.0), (518.0, 115.0)];
        let hom = Homography::solve_dlt(&src, &dst).expect("homography");

        let u_lo = profile.fret_u(11.0);
        let u_hi = profile.fret_u(14.0);
        for y in 0..h {
            for x in 0..w {
                if let Some((u, v)) = hom.unproject(x as f64, y as f64) {
                    if u >= u_lo && u <= u_hi && (0.0..=1.2).contains(&v) {
                        let idx = (y * w + x) * 3;
                        rgb[idx] = 198;
                        rgb[idx + 1] = 148;
                        rgb[idx + 2] = 114;
                    }
                }
            }
        }

        let mut est = HandZoneEstimator::from_onnx(&path, HandZoneConfig::default()).expect("load onnx");
        assert!(est.uses_onnx());
        let hz = est
            .estimate(&rgb, w, h, &profile, &hom)
            .expect("onnx estimate")
            .expect("should detect hand via ONNX");
        assert!(
            (hz.center_fret - 12.5).abs() < 1.0,
            "Expected ONNX hand center near fret 12.5, got {:.2}",
            hz.center_fret
        );
    }
}
