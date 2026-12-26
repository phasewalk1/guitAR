use std::fmt::Write as _;

use fretsight_fusion::{ActiveNote, HandZone};
use fretsight_geom::{GuitarProfile, Homography, PitchClass, ScaleNote, NUM_STRINGS};

/// Telemetry snapshot rendered in the top dark translucent HUD bar.
#[derive(Debug, Clone)]
pub struct HudTelemetry {
    pub fps: f64,
    pub infer_ms: f64,
    pub audio_ms: f64,
    pub reproj_px: Option<f64>,
    pub scale_label: String,
    pub detected_note: Option<String>,
    pub hand_zone: Option<HandZone>,
    pub tracking_state: TrackingState,
    /// Optional live-mode status badge (e.g., `"KF:OFF"`, `"AUD-ONLY"`).
    pub mode_tag: Option<String>,
    /// True when live `.mp4` recording is actively running (draws pulsing red REC pill).
    pub recording: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrackingState {
    Locked,
    Coasting,
    Searching,
}

/// Format a MIDI note number as e.g. `"A2"`, `"C#3"`, `"E4"`.
pub fn format_midi_note(midi: u8) -> String {
    let pc = PitchClass::from_midi(midi);
    let octave = (midi as i32 / 12) - 1;
    format!("{}{}", pc.name(), octave)
}

/// Write a MIDI note name directly into an existing `String` without allocating.
#[inline]
pub fn write_midi_note(out: &mut String, midi: u8) {
    let pc = PitchClass::from_midi(midi);
    let octave = (midi as i32 / 12) - 1;
    let _ = write!(out, "{}{}", pc.name(), octave);
}

/// Premultiplied RGBA sprite texel stored in `DotSpriteLut` for single-pass integer blitting:
/// `dst = min(255, ((dst * inv_a) >> 8) + premul_c)`.
#[derive(Debug, Clone, Copy, Default)]
struct SpriteTexel {
    pr: u8,
    pg: u8,
    pb: u8,
    /// `256 - alpha_256`, where `256` is fully transparent and `0` is fully opaque.
    inv_a: u16,
}

/// Precomputed tight-AABB sprite for a quantized circle/glow/ring radius with row span bounds.
struct PrecomputedSprite {
    half_size: isize,
    size: usize,
    /// Per-row active `[x_start, x_end)` range skipping transparent corners completely.
    row_spans: Vec<(usize, usize)>,
    texels: Vec<SpriteTexel>,
}

impl PrecomputedSprite {
    #[allow(clippy::too_many_arguments)]
    fn build_dot_with_ring(
        radius: f64,
        core_col: [u8; 3],
        glow_col: [u8; 3],
        dot_alpha: f32,
        ring_thickness: f64,
        ring_col: [u8; 3],
        ring_alpha: f32,
    ) -> Self {
        let outer = (radius * 2.1).max(radius + ring_thickness * 0.5 + 1.2);
        let half_size = outer.ceil() as isize;
        let size = (half_size * 2 + 1) as usize;
        let half_t = ring_thickness * 0.5;

        let mut texels = vec![
            SpriteTexel {
                pr: 0,
                pg: 0,
                pb: 0,
                inv_a: 256,
            };
            size * size
        ];
        let mut row_spans = vec![(size, 0usize); size];

        for iy in 0..size {
            let dy = (iy as isize - half_size) as f64;
            let mut x_min = size;
            let mut x_max = 0usize;

            for ix in 0..size {
                let dx = (ix as isize - half_size) as f64;
                let d = (dx * dx + dy * dy).sqrt();

                // Layer 1: core + radial halo.
                let (c1, a1) = if d <= radius + 1.0 {
                    let cov = (radius + 1.0 - d).clamp(0.0, 1.0) as f32;
                    (core_col, (dot_alpha * cov).clamp(0.0, 1.0))
                } else if d < radius * 2.1 {
                    let t = (1.0 - (d - radius) / (radius * 1.1)) as f32;
                    (glow_col, (dot_alpha * 0.42 * t * t).clamp(0.0, 1.0))
                } else {
                    ([0, 0, 0], 0.0)
                };

                // Layer 2: anti-aliased hollow ring.
                let ring_dist = (d - radius).abs();
                let a2 = if ring_dist < half_t + 1.0 {
                    let cov = (half_t + 1.0 - ring_dist).clamp(0.0, 1.0) as f32;
                    (ring_alpha * cov).clamp(0.0, 1.0)
                } else {
                    0.0
                };

                // Exact Porter-Duff source-over composition of Layer 2 over Layer 1:
                // out = bg * (1 - a1)*(1 - a2) + [c1*a1*(1 - a2) + c2*a2]
                let inv_total = (1.0 - a1) * (1.0 - a2);
                let inv_a = (inv_total * 256.0).round().clamp(0.0, 256.0) as u16;
                if inv_a < 256 {
                    let w1 = a1 * (1.0 - a2);
                    let pr = (c1[0] as f32 * w1 + ring_col[0] as f32 * a2)
                        .round()
                        .clamp(0.0, 255.0) as u8;
                    let pg = (c1[1] as f32 * w1 + ring_col[1] as f32 * a2)
                        .round()
                        .clamp(0.0, 255.0) as u8;
                    let pb = (c1[2] as f32 * w1 + ring_col[2] as f32 * a2)
                        .round()
                        .clamp(0.0, 255.0) as u8;
                    texels[iy * size + ix] = SpriteTexel { pr, pg, pb, inv_a };
                    if ix < x_min {
                        x_min = ix;
                    }
                    if ix + 1 > x_max {
                        x_max = ix + 1;
                    }
                }
            }
            row_spans[iy] = (x_min, x_max);
        }

        Self {
            half_size,
            size,
            row_spans,
            texels,
        }
    }

    #[inline]
    fn blit(&self, rgb: &mut [u8], width: usize, height: usize, cx: f64, cy: f64) {
        let icx = cx.round() as isize;
        let icy = cy.round() as isize;
        let x0 = icx - self.half_size;
        let y0 = icy - self.half_size;

        let w_i = width as isize;
        let h_i = height as isize;
        if x0 + self.size as isize <= 0 || y0 + self.size as isize <= 0 || x0 >= w_i || y0 >= h_i {
            return;
        }

        let sy_start = (-y0).max(0) as usize;
        let sy_end = (h_i - y0).min(self.size as isize) as usize;
        let stride = width * 3;

        for sy in sy_start..sy_end {
            let (span_lo, span_hi) = self.row_spans[sy];
            if span_lo >= span_hi {
                continue;
            }
            let sx_start = span_lo.max((-x0).max(0) as usize);
            let sx_end = span_hi.min((w_i - x0).max(0) as usize);
            if sx_start >= sx_end {
                continue;
            }

            let dst_y = (y0 + sy as isize) as usize;
            let dst_row = dst_y * stride;
            let src_row = sy * self.size;

            for sx in sx_start..sx_end {
                let t = self.texels[src_row + sx];
                let inv = t.inv_a;
                if inv >= 256 {
                    continue;
                }
                let idx = dst_row + (x0 + sx as isize) as usize * 3;
                rgb[idx] = (((rgb[idx] as u16 * inv) >> 8) + t.pr as u16).min(255) as u8;
                rgb[idx + 1] = (((rgb[idx + 1] as u16 * inv) >> 8) + t.pg as u16).min(255) as u8;
                rgb[idx + 2] = (((rgb[idx + 2] as u16 * inv) >> 8) + t.pb as u16).min(255) as u8;
            }
        }
    }
}

const DOT_LUT_MIN_R: f64 = 3.0;
const DOT_LUT_STEP: f64 = 0.5;
const DOT_LUT_COUNT: usize = 24; // 3.0 ..= 14.5 px

/// Zero-allocation reusable AR overlay renderer with precomputed dot/ring/glow alpha LUTs
/// and reusable HUD string scratch buffers.
pub struct ArRenderer {
    root_dot_luts: Vec<PrecomputedSprite>,
    scale_dot_luts: Vec<PrecomputedSprite>,
    /// 256-entry LUT mapping `u = (d/r)^2 in [0, 1]` -> `((1 - sqrt(u))^2 * 256)` for zero-sqrt glows.
    radial_glow_lut: [u16; 256],
    /// Reusable scratch strings for badge & HUD formatting (zero per-frame heap allocations).
    hud_buf: String,
    badge_buf: String,
}

impl Default for ArRenderer {
    fn default() -> Self {
        Self::new()
    }
}

impl ArRenderer {
    pub fn new() -> Self {
        let mut root_dot_luts = Vec::with_capacity(DOT_LUT_COUNT);
        let mut scale_dot_luts = Vec::with_capacity(DOT_LUT_COUNT);

        for i in 0..DOT_LUT_COUNT {
            let r = DOT_LUT_MIN_R + i as f64 * DOT_LUT_STEP;
            root_dot_luts.push(PrecomputedSprite::build_dot_with_ring(
                r,
                [255, 196, 48],
                [255, 145, 20],
                0.84,
                1.3,
                [255, 245, 205],
                0.85,
            ));
            scale_dot_luts.push(PrecomputedSprite::build_dot_with_ring(
                r,
                [36, 224, 255],
                [18, 165, 235],
                0.70,
                1.0,
                [190, 250, 255],
                0.60,
            ));
        }

        let mut radial_glow_lut = [0u16; 256];
        for (i, slot) in radial_glow_lut.iter_mut().enumerate() {
            let u = i as f64 / 255.0;
            let t = (1.0 - u.sqrt()).max(0.0);
            *slot = (t * t * 256.0).round().clamp(0.0, 256.0) as u16;
        }

        Self {
            root_dot_luts,
            scale_dot_luts,
            radial_glow_lut,
            hud_buf: String::with_capacity(192),
            badge_buf: String::with_capacity(32),
        }
    }

    #[inline]
    fn radius_to_lut_idx(radius: f64) -> usize {
        (((radius - DOT_LUT_MIN_R) / DOT_LUT_STEP).round() as isize)
            .clamp(0, (DOT_LUT_COUNT - 1) as isize) as usize
    }

    /// Render the full AR guitar fretboard overlay + glowing scale dots + active-note highlight +
    /// translucent telemetry HUD directly onto an interleaved RGB24 frame buffer (zero allocations).
    #[allow(clippy::too_many_arguments)]
    pub fn render(
        &mut self,
        rgb: &mut [u8],
        width: usize,
        height: usize,
        profile: &GuitarProfile,
        homography: Option<&Homography>,
        scale_notes: &[ScaleNote],
        active_note: Option<ActiveNote>,
        hand_zone: Option<HandZone>,
        timestamp_sec: f64,
        telemetry: &HudTelemetry,
    ) {
        if let Some(h) = homography {
            self.render_fretboard_ar(
                rgb,
                width,
                height,
                profile,
                h,
                scale_notes,
                active_note,
                hand_zone,
                timestamp_sec,
            );
        }

        self.render_telemetry_hud(rgb, width, height, telemetry, timestamp_sec);
    }

    #[allow(clippy::too_many_arguments)]
    fn render_fretboard_ar(
        &mut self,
        rgb: &mut [u8],
        width: usize,
        height: usize,
        profile: &GuitarProfile,
        h: &Homography,
        scale_notes: &[ScaleNote],
        active_note: Option<ActiveNote>,
        hand_zone: Option<HandZone>,
        timestamp_sec: f64,
    ) {
        let u_max = profile.fret_u(profile.num_frets as f64);

        // 1. Subtle luminous fretboard boundary rails (Low-E edge v=0, High-E edge v=1).
        let top_l = h.project(0.0, 0.0);
        let top_r = h.project(u_max, 0.0);
        let bot_l = h.project(0.0, 1.0);
        let bot_r = h.project(u_max, 1.0);
        draw_aa_line_fast(rgb, width, height, top_l, top_r, 2.2, [40, 210, 245], 0.55);
        draw_aa_line_fast(rgb, width, height, bot_l, bot_r, 2.2, [40, 210, 245], 0.55);

        // 2. Projected anti-aliased fret wires (0..=num_frets) + cache per-fret neck height!
        //    Caching per-fret center neck height eliminates ~130 redundant homography projections per frame.
        let mut fret_u_arr = [0.0_f64; 32];
        let mut fret_neck_h = [40.0_f64; 32];
        let max_fret = (profile.num_frets as usize).min(31);

        for fret in 0..=max_fret {
            let u = profile.fret_u(fret as f64);
            fret_u_arr[fret] = u;
            let p0 = h.project(u, 0.0);
            let p1 = h.project(u, 1.0);
            fret_neck_h[fret] = ((p1.0 - p0.0).powi(2) + (p1.1 - p0.1).powi(2)).sqrt();

            let is_ref = fret == 0 || fret == 5 || fret == 12 || fret == profile.ref_fret as usize;
            let (col, thick, alpha) = if fret == 0 {
                ([255, 224, 110], 2.6, 0.85)
            } else if is_ref {
                ([90, 232, 255], 1.9, 0.65)
            } else {
                ([120, 200, 225], 1.15, 0.36)
            };
            draw_aa_line_fast(rgb, width, height, p0, p1, thick, col, alpha);
        }

        // 3. Projected string lines (0 = Low-E .. 5 = High-E); illuminate active string subtly!
        for s in 0..NUM_STRINGS {
            let v = profile.string_v(s as f64);
            let p0 = h.project(0.0, v);
            let p1 = h.project(u_max, v);
            let is_active_string = active_note.map_or(false, |an| an.string as usize == s);
            if is_active_string {
                draw_aa_line_fast(rgb, width, height, p0, p1, 3.6, [255, 195, 60], 0.32);
                draw_aa_line_fast(rgb, width, height, p0, p1, 1.6, [255, 235, 155], 0.85);
            } else {
                draw_aa_line_fast(rgb, width, height, p0, p1, 1.05, [195, 225, 240], 0.30);
            }
        }

        // 4. Subtle visual fretting-hand zone bracket along fretboard edges when detected.
        if let Some(hz) = hand_zone {
            let u_lo = profile.fret_u(hz.min_fret.max(0.0) as f64);
            let u_hi = profile.fret_u((hz.max_fret as f64).min(profile.num_frets as f64));
            let b0 = h.project(u_lo, -0.07);
            let b1 = h.project(u_hi, -0.07);
            let b2 = h.project(u_lo, 1.07);
            let b3 = h.project(u_hi, 1.07);
            draw_aa_line_fast(rgb, width, height, b0, b1, 2.8, [186, 118, 255], 0.72);
            draw_aa_line_fast(rgb, width, height, b2, b3, 2.8, [186, 118, 255], 0.72);
        }

        // 5. Glowing translucent scale-degree dots via precomputed single-pass sprite LUTs.
        let mut string_v_arr = [0.0_f64; NUM_STRINGS];
        for s in 0..NUM_STRINGS {
            string_v_arr[s] = profile.string_v(s as f64);
        }

        for note in scale_notes {
            if active_note.map_or(false, |an| an.string == note.string && an.fret == note.fret) {
                continue;
            }
            let f_idx = (note.fret as usize).min(max_fret);
            let u = if f_idx == 0 {
                0.0
            } else {
                0.5 * (fret_u_arr[f_idx - 1] + fret_u_arr[f_idx])
            };
            let v = string_v_arr[(note.string as usize).min(NUM_STRINGS - 1)];
            let (cx, cy) = h.project(u, v);

            let neck_h = if f_idx == 0 {
                fret_neck_h[0]
            } else {
                0.5 * (fret_neck_h[f_idx - 1] + fret_neck_h[f_idx])
            };
            let base_r = (neck_h * 0.072).clamp(3.2, 10.5);

            if note.is_root {
                let idx = Self::radius_to_lut_idx(base_r * 1.18);
                self.root_dot_luts[idx].blit(rgb, width, height, cx, cy);
            } else {
                let idx = Self::radius_to_lut_idx(base_r * 0.96);
                self.scale_dot_luts[idx].blit(rgb, width, height, cx, cy);
            }
        }

        // 6. Pulsing bright highlight ring + note name badge on the actively played `(string, fret)`.
        if let Some(an) = active_note {
            let f_idx = (an.fret as usize).min(max_fret);
            let u = if f_idx == 0 {
                0.0
            } else {
                0.5 * (fret_u_arr[f_idx - 1] + fret_u_arr[f_idx])
            };
            let v = string_v_arr[(an.string as usize).min(NUM_STRINGS - 1)];
            let (ax, ay) = h.project(u, v);

            let neck_h = if f_idx == 0 {
                fret_neck_h[0]
            } else {
                0.5 * (fret_neck_h[f_idx - 1] + fret_neck_h[f_idx])
            };
            let core_r = (neck_h * 0.095).clamp(5.0, 13.0);

            let pulse = 0.5 + 0.5 * (timestamp_sec * 12.0).sin();
            let outer_r = core_r * (1.75 + 0.45 * pulse);

            // Wide luminous bloom halo (zero-sqrt LUT).
            draw_radial_glow_fast(
                rgb,
                width,
                height,
                ax,
                ay,
                outer_r * 1.85,
                [255, 120, 40],
                0.55,
                &self.radial_glow_lut,
            );
            draw_radial_glow_fast(
                rgb,
                width,
                height,
                ax,
                ay,
                core_r * 2.1,
                [255, 220, 80],
                0.72,
                &self.radial_glow_lut,
            );

            // Solid glowing active core + crisp white-gold double ring.
            draw_glow_dot_fast(
                rgb,
                width,
                height,
                ax,
                ay,
                core_r,
                [255, 248, 210],
                [255, 165, 35],
                0.96,
            );
            draw_aa_ring_fast(rgb, width, height, ax, ay, outer_r, 2.4, [255, 232, 110], 0.92);
            draw_aa_ring_fast(
                rgb,
                width,
                height,
                ax,
                ay,
                core_r * 1.28,
                1.6,
                [255, 255, 255],
                0.95,
            );

            // Floating sleek note badge just above the played fret/string (zero heap allocation).
            self.badge_buf.clear();
            write_midi_note(&mut self.badge_buf, an.midi_pitch);
            let string_num = 6 - an.string; // Guitarist convention: 6=Low-E .. 1=High-E
            let _ = write!(self.badge_buf, "  S{}:F{}", string_num, an.fret);

            let scale = 2usize;
            let text_w = measure_text_px(&self.badge_buf, scale);
            let pad_x = 10isize;
            let badge_w = text_w as isize + pad_x * 2;
            let badge_h = (7 * scale) as isize + 12;

            let bx = (ax.round() as isize - badge_w / 2).clamp(12, width as isize - badge_w - 12);
            let by = (ay.round() as isize - (outer_r.round() as isize) - badge_h - 14)
                .clamp(60, height as isize - badge_h - 12);

            draw_aa_line_fast(
                rgb,
                width,
                height,
                ((bx + badge_w / 2) as f64, (by + badge_h) as f64),
                (ax, ay - outer_r),
                1.6,
                [255, 224, 105],
                0.85,
            );

            draw_translucent_rect_fast(
                rgb,
                width,
                height,
                bx,
                by,
                badge_w,
                badge_h,
                [14, 18, 28],
                0.86,
                Some(([255, 200, 62], 0.92)),
            );
            draw_text_fast(
                rgb,
                width,
                height,
                &self.badge_buf,
                bx + pad_x,
                by + 6,
                scale,
                [255, 242, 185],
            );
        }
    }

    fn render_telemetry_hud(
        &mut self,
        rgb: &mut [u8],
        width: usize,
        height: usize,
        t: &HudTelemetry,
        timestamp_sec: f64,
    ) {
        let margin = 14isize;
        let bar_h = 44isize;
        let bar_w = (width as isize - 2 * margin).max(200);

        // Dark translucent top glass HUD bar with crisp accent border.
        draw_translucent_rect_fast(
            rgb,
            width,
            height,
            margin,
            10,
            bar_w,
            bar_h,
            [10, 14, 22],
            0.80,
            Some(([54, 188, 220], 0.55)),
        );

        // Status indicator dot + brand tag on left.
        let status_col = match t.tracking_state {
            TrackingState::Locked => [56, 238, 130],
            TrackingState::Coasting => [255, 194, 52],
            TrackingState::Searching => [255, 86, 86],
        };
        draw_glow_dot_fast(
            rgb,
            width,
            height,
            (margin + 18) as f64,
            (10 + bar_h / 2) as f64,
            5.5,
            status_col,
            status_col,
            0.95,
        );

        let text_y = 10 + (bar_h - 14) / 2;
        let left_txt = "FRETSIGHT";
        draw_text_fast(rgb, width, height, left_txt, margin + 32, text_y, 2, [82, 232, 255]);

        // Zero-allocation HUD text formatting into reusable `self.hud_buf`.
        self.hud_buf.clear();
        let _ = write!(
            self.hud_buf,
            "FPS {:4.1} | INF {:4.1}ms | AUD {:4.2}ms | ERR ",
            t.fps, t.infer_ms, t.audio_ms
        );
        match t.reproj_px {
            Some(px) => {
                let _ = write!(self.hud_buf, "{px:3.1}px");
            }
            None => {
                self.hud_buf.push_str("   --");
            }
        }
        self.hud_buf.push_str(" | HAND ");
        match t.hand_zone {
            Some(hz) => {
                let _ = write!(self.hud_buf, "F{:.0}-{:.0}", hz.min_fret, hz.max_fret);
            }
            None => {
                self.hud_buf.push_str("--   ");
            }
        }
        let note_str = t.detected_note.as_deref().unwrap_or("--");
        let _ = write!(self.hud_buf, " | NOTE {:<9} | {}", note_str, t.scale_label);
        if let Some(ref tag) = t.mode_tag {
            if !tag.is_empty() {
                let _ = write!(self.hud_buf, " | {tag}");
            }
        }

        let left_end = margin + 32 + measure_text_px(left_txt, 2) as isize + 18;
        let right_reserve = if t.recording { 84isize } else { 12isize };
        let avail = (margin + bar_w - right_reserve) - left_end;
        let scale = if (measure_text_px(&self.hud_buf, 2) as isize) <= avail {
            2
        } else {
            1
        };
        let hud_y = 10 + (bar_h - (7 * scale) as isize) / 2;
        draw_text_fast(
            rgb,
            width,
            height,
            &self.hud_buf,
            left_end,
            hud_y,
            scale,
            [232, 240, 248],
        );

        // Pulsing REC pill on right side of HUD bar when recording live demo MP4.
        if t.recording {
            let rec_w = 66isize;
            let rec_h = 24isize;
            let rec_x = margin + bar_w - rec_w - 10;
            let rec_y = 10 + (bar_h - rec_h) / 2;
            draw_translucent_rect_fast(
                rgb,
                width,
                height,
                rec_x,
                rec_y,
                rec_w,
                rec_h,
                [60, 14, 18],
                0.88,
                Some(([255, 68, 76], 0.95)),
            );
            let blink = (timestamp_sec * 3.0).sin() >= -0.35;
            if blink {
                draw_glow_dot_fast(
                    rgb,
                    width,
                    height,
                    (rec_x + 12) as f64,
                    (rec_y + rec_h / 2) as f64,
                    4.0,
                    [255, 62, 62],
                    [255, 40, 40],
                    0.98,
                );
            }
            draw_text_fast(
                rgb,
                width,
                height,
                "REC",
                rec_x + 24,
                rec_y + 5,
                2,
                [255, 224, 224],
            );
        }

        // Bottom-left compact legend pill.
        let leg_text = "GOLD: Root   CYAN: Scale   RING: Active Note   PURPLE: Hand Zone";
        let leg_scale = 1usize;
        let leg_w = measure_text_px(leg_text, leg_scale) as isize + 20;
        let leg_h = 22isize;
        let leg_y = height as isize - leg_h - 10;
        draw_translucent_rect_fast(
            rgb,
            width,
            height,
            margin,
            leg_y,
            leg_w,
            leg_h,
            [10, 14, 22],
            0.70,
            Some(([72, 92, 118], 0.45)),
        );
        draw_text_fast(
            rgb,
            width,
            height,
            leg_text,
            margin + 10,
            leg_y + 7,
            leg_scale,
            [192, 206, 222],
        );
    }
}

/// Convenience one-shot wrapper around `ArRenderer` (prefer reusing an `ArRenderer` instance in hot loops).
#[allow(clippy::too_many_arguments, dead_code)]
pub fn render_ar_overlay(
    rgb: &mut [u8],
    width: usize,
    height: usize,
    profile: &GuitarProfile,
    homography: Option<&Homography>,
    scale_notes: &[ScaleNote],
    active_note: Option<ActiveNote>,
    hand_zone: Option<HandZone>,
    timestamp_sec: f64,
    telemetry: &HudTelemetry,
) {
    let mut renderer = ArRenderer::new();
    renderer.render(
        rgb,
        width,
        height,
        profile,
        homography,
        scale_notes,
        active_note,
        hand_zone,
        timestamp_sec,
        telemetry,
    );
}

/// Fast fixed-point alpha blend (`a256` in `0..=256`).
#[inline(always)]
fn blend_idx_u8(rgb: &mut [u8], idx: usize, col: [u8; 3], a256: u16) {
    if a256 == 0 {
        return;
    }
    if a256 >= 256 {
        rgb[idx] = col[0];
        rgb[idx + 1] = col[1];
        rgb[idx + 2] = col[2];
        return;
    }
    let inv = 256 - a256;
    rgb[idx] = ((rgb[idx] as u16 * inv + col[0] as u16 * a256 + 128) >> 8) as u8;
    rgb[idx + 1] = ((rgb[idx + 1] as u16 * inv + col[1] as u16 * a256 + 128) >> 8) as u8;
    rgb[idx + 2] = ((rgb[idx + 2] as u16 * inv + col[2] as u16 * a256 + 128) >> 8) as u8;
}

/// Fast major-axis scanline-band anti-aliased line segment.
///
/// Walks along the dominant axis (`X` if `|dx| >= |dy|`, else `Y`) and only evaluates pixels inside
/// the narrow perpendicular band around the line (`~3–7 px` tall instead of the full `dx * dy` AABB),
/// using exact incremental signed perpendicular distance (`NO sqrt()` inside the inner loop!) and
/// fixed-point integer alpha blending.
#[allow(clippy::too_many_arguments)]
fn draw_aa_line_fast(
    rgb: &mut [u8],
    width: usize,
    height: usize,
    p0: (f64, f64),
    p1: (f64, f64),
    thickness: f64,
    col: [u8; 3],
    alpha: f32,
) {
    let dx = p1.0 - p0.0;
    let dy = p1.1 - p0.1;
    let len_sq = dx * dx + dy * dy;
    if len_sq < 1e-6 || alpha <= 0.002 {
        return;
    }
    let len = len_sq.sqrt();
    let inv_len = 1.0 / len;
    // Unit tangent (ux, uy) and unit normal (nx, ny) = (-uy, ux).
    let ux = dx * inv_len;
    let uy = dy * inv_len;
    let nx = -uy;
    let ny = ux;

    let half_w = thickness * 0.5;
    let edge = half_w + 1.0;
    let a_max = (alpha.clamp(0.0, 1.0) * 256.0) as f64;
    let stride = width * 3;
    let max_xi = width as isize - 1;
    let max_yi = height as isize - 1;

    if dx.abs() >= dy.abs() {
        // X-major walk: `|ux| >= 0.7071`, so vertical half-band is at most ~1.42 * edge pixels!
        let (a, b) = if p0.0 <= p1.0 { (p0, p1) } else { (p1, p0) };
        let slope = (b.1 - a.1) / (b.0 - a.0);
        let band = (edge / ux.abs()).ceil() as isize;
        let x_start = (a.0 - edge).floor().max(0.0) as isize;
        let x_end = (b.0 + edge).ceil().min(max_xi as f64) as isize;
        if x_start > x_end {
            return;
        }

        let cap_pad = edge + 1.0;
        for x in x_start..=x_end {
            let fx = x as f64;
            let x_clamped = fx.clamp(a.0, b.0);
            let y_center = a.1 + slope * (x_clamped - a.0);
            let y_lo = (y_center.floor() as isize - band).max(0);
            let y_hi = (y_center.ceil() as isize + band).min(max_yi);
            if y_lo > y_hi {
                continue;
            }

            let near_end = fx < a.0 + cap_pad || fx > b.0 - cap_pad;
            let rel_x = fx - p0.0;

            if !near_end {
                // Interior fast path: zero sqrt(), incremental perpendicular distance!
                let mut d_perp = rel_x * nx + (y_lo as f64 - p0.1) * ny;
                for y in y_lo..=y_hi {
                    let ad = d_perp.abs();
                    if ad < edge {
                        let cov = (edge - ad).min(1.0);
                        let a256 = (a_max * cov) as u16;
                        blend_idx_u8(rgb, y as usize * stride + x as usize * 3, col, a256);
                    }
                    d_perp += ny;
                }
            } else {
                // Endpoint cap path: exact segment distance for rounded anti-aliased caps.
                for y in y_lo..=y_hi {
                    let rel_y = y as f64 - p0.1;
                    let proj = (rel_x * ux + rel_y * uy).clamp(0.0, len);
                    let ex = rel_x - proj * ux;
                    let ey = rel_y - proj * uy;
                    let d2 = ex * ex + ey * ey;
                    if d2 < edge * edge {
                        let cov = (edge - d2.sqrt()).clamp(0.0, 1.0);
                        let a256 = (a_max * cov) as u16;
                        blend_idx_u8(rgb, y as usize * stride + x as usize * 3, col, a256);
                    }
                }
            }
        }
    } else {
        // Y-major walk (e.g., fret wires): `|uy| >= 0.7071`, horizontal half-band is ~2–4 px!
        let (a, b) = if p0.1 <= p1.1 { (p0, p1) } else { (p1, p0) };
        let inv_slope = (b.0 - a.0) / (b.1 - a.1);
        let band = (edge / uy.abs()).ceil() as isize;
        let y_start = (a.1 - edge).floor().max(0.0) as isize;
        let y_end = (b.1 + edge).ceil().min(max_yi as f64) as isize;
        if y_start > y_end {
            return;
        }

        let cap_pad = edge + 1.0;
        for y in y_start..=y_end {
            let fy = y as f64;
            let y_clamped = fy.clamp(a.1, b.1);
            let x_center = a.0 + inv_slope * (y_clamped - a.1);
            let x_lo = (x_center.floor() as isize - band).max(0);
            let x_hi = (x_center.ceil() as isize + band).min(max_xi);
            if x_lo > x_hi {
                continue;
            }

            let near_end = fy < a.1 + cap_pad || fy > b.1 - cap_pad;
            let rel_y = fy - p0.1;
            let row_off = y as usize * stride;

            if !near_end {
                let mut d_perp = (x_lo as f64 - p0.0) * nx + rel_y * ny;
                for x in x_lo..=x_hi {
                    let ad = d_perp.abs();
                    if ad < edge {
                        let cov = (edge - ad).min(1.0);
                        let a256 = (a_max * cov) as u16;
                        blend_idx_u8(rgb, row_off + x as usize * 3, col, a256);
                    }
                    d_perp += nx;
                }
            } else {
                for x in x_lo..=x_hi {
                    let rel_x = x as f64 - p0.0;
                    let proj = (rel_x * ux + rel_y * uy).clamp(0.0, len);
                    let ex = rel_x - proj * ux;
                    let ey = rel_y - proj * uy;
                    let d2 = ex * ex + ey * ey;
                    if d2 < edge * edge {
                        let cov = (edge - d2.sqrt()).clamp(0.0, 1.0);
                        let a256 = (a_max * cov) as u16;
                        blend_idx_u8(rgb, row_off + x as usize * 3, col, a256);
                    }
                }
            }
        }
    }
}

/// Zero-sqrt soft radial glow halo using a precomputed 256-entry falloff LUT.
#[allow(clippy::too_many_arguments)]
fn draw_radial_glow_fast(
    rgb: &mut [u8],
    width: usize,
    height: usize,
    cx: f64,
    cy: f64,
    radius: f64,
    col: [u8; 3],
    max_alpha: f32,
    lut: &[u16; 256],
) {
    if radius <= 0.5 || max_alpha <= 0.002 {
        return;
    }
    let min_x = (cx - radius).floor().max(0.0) as isize;
    let max_x = (cx + radius).ceil().min((width - 1) as f64) as isize;
    let min_y = (cy - radius).floor().max(0.0) as isize;
    let max_y = (cy + radius).ceil().min((height - 1) as f64) as isize;
    if min_x > max_x || min_y > max_y {
        return;
    }

    let r2 = (radius * radius) as f32;
    let inv_r2_255 = 255.0_f32 / r2;
    let a_max = (max_alpha.clamp(0.0, 1.0) * 256.0).round() as u32;
    let cxf = cx as f32;
    let cyf = cy as f32;
    let stride = width * 3;

    for y in min_y..=max_y {
        let dy = y as f32 - cyf;
        let dy2 = dy * dy;
        if dy2 >= r2 {
            continue;
        }
        let row_off = y as usize * stride;
        for x in min_x..=max_x {
            let dx = x as f32 - cxf;
            let d2 = dx * dx + dy2;
            if d2 < r2 {
                let idx = (d2 * inv_r2_255) as usize;
                let a256 = ((a_max * lut[idx.min(255)] as u32) >> 8) as u16;
                blend_idx_u8(rgb, row_off + x as usize * 3, col, a256);
            }
        }
    }
}

/// Fast glowing translucent dot with integer blending and squared-distance early rejection.
#[allow(clippy::too_many_arguments)]
fn draw_glow_dot_fast(
    rgb: &mut [u8],
    width: usize,
    height: usize,
    cx: f64,
    cy: f64,
    radius: f64,
    core_col: [u8; 3],
    glow_col: [u8; 3],
    alpha: f32,
) {
    let outer = radius * 2.1;
    let min_x = (cx - outer).floor().max(0.0) as isize;
    let max_x = (cx + outer).ceil().min((width - 1) as f64) as isize;
    let min_y = (cy - outer).floor().max(0.0) as isize;
    let max_y = (cy + outer).ceil().min((height - 1) as f64) as isize;
    if min_x > max_x || min_y > max_y {
        return;
    }

    let outer2 = outer * outer;
    let core_inner = (radius - 1.0).max(0.0);
    let core_inner2 = core_inner * core_inner;
    let core_edge = radius + 1.0;
    let inv_halo = 1.0 / (outer - radius).max(1e-6);
    let a_core_u16 = (alpha.clamp(0.0, 1.0) * 256.0).round() as u16;
    let a_max_f = alpha.clamp(0.0, 1.0) as f64 * 256.0;
    let stride = width * 3;

    for y in min_y..=max_y {
        let dy = y as f64 - cy;
        let dy2 = dy * dy;
        if dy2 >= outer2 {
            continue;
        }
        let row_off = y as usize * stride;
        for x in min_x..=max_x {
            let dx = x as f64 - cx;
            let d2 = dx * dx + dy2;
            if d2 >= outer2 {
                continue;
            }
            if d2 <= core_inner2 {
                blend_idx_u8(rgb, row_off + x as usize * 3, core_col, a_core_u16);
                continue;
            }
            let d = d2.sqrt();
            if d <= core_edge {
                let cov = (core_edge - d).clamp(0.0, 1.0);
                blend_idx_u8(rgb, row_off + x as usize * 3, core_col, (a_max_f * cov) as u16);
            } else {
                let t = 1.0 - (d - radius) * inv_halo;
                let a256 = (a_max_f * 0.42 * t * t) as u16;
                blend_idx_u8(rgb, row_off + x as usize * 3, glow_col, a256);
            }
        }
    }
}

/// Fast anti-aliased hollow circle ring with inner/outer squared-distance annulus culling.
#[allow(clippy::too_many_arguments)]
fn draw_aa_ring_fast(
    rgb: &mut [u8],
    width: usize,
    height: usize,
    cx: f64,
    cy: f64,
    radius: f64,
    thickness: f64,
    col: [u8; 3],
    alpha: f32,
) {
    let half_t = thickness * 0.5;
    let band = half_t + 1.0;
    let outer = radius + band;
    let inner = (radius - band).max(0.0);
    let min_x = (cx - outer).floor().max(0.0) as isize;
    let max_x = (cx + outer).ceil().min((width - 1) as f64) as isize;
    let min_y = (cy - outer).floor().max(0.0) as isize;
    let max_y = (cy + outer).ceil().min((height - 1) as f64) as isize;
    if min_x > max_x || min_y > max_y {
        return;
    }

    let outer2 = outer * outer;
    let inner2 = inner * inner;
    let a_max = alpha.clamp(0.0, 1.0) as f64 * 256.0;
    let stride = width * 3;

    for y in min_y..=max_y {
        let dy = y as f64 - cy;
        let dy2 = dy * dy;
        if dy2 >= outer2 {
            continue;
        }
        let row_off = y as usize * stride;
        for x in min_x..=max_x {
            let dx = x as f64 - cx;
            let d2 = dx * dx + dy2;
            if d2 <= inner2 || d2 >= outer2 {
                continue;
            }
            let ring_dist = (d2.sqrt() - radius).abs();
            if ring_dist < band {
                let cov = (band - ring_dist).clamp(0.0, 1.0);
                blend_idx_u8(rgb, row_off + x as usize * 3, col, (a_max * cov) as u16);
            }
        }
    }
}

/// Fast dark translucent HUD panel rectangle with contiguous row-slice integer blending.
#[allow(clippy::too_many_arguments)]
fn draw_translucent_rect_fast(
    rgb: &mut [u8],
    width: usize,
    height: usize,
    x0: isize,
    y0: isize,
    w: isize,
    h: isize,
    fill: [u8; 3],
    alpha: f32,
    border: Option<([u8; 3], f32)>,
) {
    let x1 = (x0 + w - 1).min(width as isize - 1);
    let y1 = (y0 + h - 1).min(height as isize - 1);
    let sx = x0.max(0);
    let sy = y0.max(0);
    if sx > x1 || sy > y1 {
        return;
    }

    let fill_a = (alpha.clamp(0.0, 1.0) * 256.0).round() as u16;
    let fill_inv = 256 - fill_a;
    let fr = fill[0] as u16 * fill_a + 128;
    let fg = fill[1] as u16 * fill_a + 128;
    let fb = fill[2] as u16 * fill_a + 128;
    let stride = width * 3;

    for y in sy..=y1 {
        let row_off = y as usize * stride;
        let is_tb = y == y0 || y == y0 + h - 1;

        if is_tb {
            if let Some((bcol, balpha)) = border {
                let ba = (balpha.clamp(0.0, 1.0) * 256.0).round() as u16;
                for x in sx..=x1 {
                    blend_idx_u8(rgb, row_off + x as usize * 3, bcol, ba);
                }
                continue;
            }
        }

        let mut ix_lo = sx;
        let mut ix_hi = x1;
        if let Some((bcol, balpha)) = border {
            let ba = (balpha.clamp(0.0, 1.0) * 256.0).round() as u16;
            if sx == x0 {
                blend_idx_u8(rgb, row_off + sx as usize * 3, bcol, ba);
                ix_lo += 1;
            }
            if x1 == x0 + w - 1 && ix_hi >= ix_lo {
                blend_idx_u8(rgb, row_off + x1 as usize * 3, bcol, ba);
                ix_hi -= 1;
            }
        }

        if ix_lo <= ix_hi {
            let slice = &mut rgb[row_off + ix_lo as usize * 3..row_off + (ix_hi as usize + 1) * 3];
            for px in slice.chunks_exact_mut(3) {
                px[0] = ((px[0] as u16 * fill_inv + fr) >> 8) as u8;
                px[1] = ((px[1] as u16 * fill_inv + fg) >> 8) as u8;
                px[2] = ((px[2] as u16 * fill_inv + fb) >> 8) as u8;
            }
        }
    }
}

#[inline]
fn measure_text_px(text: &str, scale: usize) -> usize {
    if text.is_empty() {
        0
    } else {
        text.chars().count() * 6 * scale - scale
    }
}

/// Draw crisp 5x7 bitmap text with subtle 1px drop shadow using pure integer blending.
#[allow(clippy::too_many_arguments)]
fn draw_text_fast(
    rgb: &mut [u8],
    width: usize,
    height: usize,
    text: &str,
    x: isize,
    y: isize,
    scale: usize,
    col: [u8; 3],
) {
    let mut cursor_x = x;
    let step = (6 * scale) as isize;
    let w_i = width as isize;
    let h_i = height as isize;
    let stride = width * 3;
    const SHADOW_COL: [u8; 3] = [4, 6, 10];
    const SHADOW_A: u16 = 184; // ~0.72 * 256
    const TEXT_A: u16 = 251; // ~0.98 * 256

    for ch in text.chars() {
        if cursor_x >= w_i {
            break;
        }
        if cursor_x + step > 0 {
            let glyph = glyph_5x7(ch);
            for (row, &bits) in glyph.iter().enumerate() {
                if bits == 0 {
                    continue;
                }
                for col_i in 0..5 {
                    if (bits >> (4 - col_i)) & 1 != 0 {
                        let base_px = cursor_x + (col_i * scale) as isize;
                        let base_py = y + (row * scale) as isize;
                        for sy in 0..scale as isize {
                            let py = base_py + sy;
                            for sx in 0..scale as isize {
                                let px = base_px + sx;
                                if px + 1 >= 0 && px + 1 < w_i && py + 1 >= 0 && py + 1 < h_i {
                                    blend_idx_u8(
                                        rgb,
                                        (py + 1) as usize * stride + (px + 1) as usize * 3,
                                        SHADOW_COL,
                                        SHADOW_A,
                                    );
                                }
                                if px >= 0 && px < w_i && py >= 0 && py < h_i {
                                    blend_idx_u8(
                                        rgb,
                                        py as usize * stride + px as usize * 3,
                                        col,
                                        TEXT_A,
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
        cursor_x += step;
    }
}

/// Compact 5x7 ASCII bitmap font (uppercase + lowercase mapped cleanly, digits & HUD symbols).
fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch.to_ascii_uppercase() {
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11],
        'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F],
        '3' => [0x1E, 0x01, 0x01, 0x0E, 0x01, 0x01, 0x1E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        '#' => [0x0A, 0x0A, 0x1F, 0x0A, 0x1F, 0x0A, 0x0A],
        ':' => [0x00, 0x04, 0x04, 0x00, 0x04, 0x04, 0x00],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C],
        '-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        '+' => [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00],
        '|' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        '/' => [0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10],
        '(' => [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02],
        ')' => [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08],
        '%' => [0x19, 0x1A, 0x02, 0x04, 0x08, 0x0B, 0x13],
        '[' => [0x0E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0E],
        ']' => [0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0E],
        _ => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
    }
}
