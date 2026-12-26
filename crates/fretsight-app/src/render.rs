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

/// Render the full AR guitar fretboard overlay + glowing scale dots + active-note highlight +
/// sleek dark translucent telemetry HUD directly onto an interleaved RGB24 frame buffer.
#[allow(clippy::too_many_arguments)]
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
    if let Some(h) = homography {
        render_fretboard_ar(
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

    render_telemetry_hud(rgb, width, height, telemetry);
}

#[allow(clippy::too_many_arguments)]
fn render_fretboard_ar(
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
    draw_aa_line(rgb, width, height, top_l, top_r, 2.2, [40, 210, 245], 0.55);
    draw_aa_line(rgb, width, height, bot_l, bot_r, 2.2, [40, 210, 245], 0.55);

    // 2. Projected anti-aliased fret wires (0..=num_frets).
    for fret in 0..=profile.num_frets {
        let u = profile.fret_u(fret as f64);
        let p0 = h.project(u, 0.0);
        let p1 = h.project(u, 1.0);
        let is_ref = fret == 0 || fret == 5 || fret == 12 || fret == profile.ref_fret;
        let (col, thick, alpha) = if fret == 0 {
            ([255, 224, 110], 2.6, 0.85)
        } else if is_ref {
            ([90, 232, 255], 1.9, 0.65)
        } else {
            ([120, 200, 225], 1.15, 0.36)
        };
        draw_aa_line(rgb, width, height, p0, p1, thick, col, alpha);
    }

    // 3. Projected string lines (0 = Low-E .. 5 = High-E); illuminate active string subtly!
    for s in 0..NUM_STRINGS {
        let v = profile.string_v(s as f64);
        let p0 = h.project(0.0, v);
        let p1 = h.project(u_max, v);
        let is_active_string = active_note.map_or(false, |an| an.string as usize == s);
        if is_active_string {
            draw_aa_line(rgb, width, height, p0, p1, 3.6, [255, 195, 60], 0.32);
            draw_aa_line(rgb, width, height, p0, p1, 1.6, [255, 235, 155], 0.85);
        } else {
            draw_aa_line(rgb, width, height, p0, p1, 1.05, [195, 225, 240], 0.30);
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
        draw_aa_line(rgb, width, height, b0, b1, 2.8, [186, 118, 255], 0.72);
        draw_aa_line(rgb, width, height, b2, b3, 2.8, [186, 118, 255], 0.72);
    }

    // 5. Glowing translucent scale-degree dots (Root = Gold/Amber, Scale tones = Cyan).
    for note in scale_notes {
        let u = profile.fret_center_u(note.fret);
        let v = profile.string_v(note.string as f64);
        let (cx, cy) = h.project(u, v);

        // Estimate local neck height at `u` so dot radius adapts naturally with perspective.
        let p_top = h.project(u, 0.0);
        let p_bot = h.project(u, 1.0);
        let neck_h = ((p_bot.0 - p_top.0).powi(2) + (p_bot.1 - p_top.1).powi(2)).sqrt();
        let base_r = (neck_h * 0.072).clamp(3.2, 10.5);

        let is_active =
            active_note.map_or(false, |an| an.string == note.string && an.fret == note.fret);

        if is_active {
            // Active note gets rendered prominently on top in step 6.
            continue;
        }

        if note.is_root {
            // Root note: warm Gold/Amber outer glow + bright amber core + crisp white center dot.
            draw_glow_dot(
                rgb,
                width,
                height,
                cx,
                cy,
                base_r * 1.18,
                [255, 196, 48],
                [255, 145, 20],
                0.84,
            );
            draw_aa_ring(rgb, width, height, cx, cy, base_r * 1.18, 1.3, [255, 245, 205], 0.85);
        } else {
            // Non-root scale tone: cool luminous Cyan/Teal dot.
            draw_glow_dot(
                rgb,
                width,
                height,
                cx,
                cy,
                base_r * 0.96,
                [36, 224, 255],
                [18, 165, 235],
                0.70,
            );
            draw_aa_ring(rgb, width, height, cx, cy, base_r * 0.96, 1.0, [190, 250, 255], 0.60);
        }
    }

    // 6. Pulsing bright highlight ring + note name badge on the actively played `(string, fret)`.
    if let Some(an) = active_note {
        let u = profile.fret_center_u(an.fret);
        let v = profile.string_v(an.string as f64);
        let (ax, ay) = h.project(u, v);

        let p_top = h.project(u, 0.0);
        let p_bot = h.project(u, 1.0);
        let neck_h = ((p_bot.0 - p_top.0).powi(2) + (p_bot.1 - p_top.1).powi(2)).sqrt();
        let core_r = (neck_h * 0.095).clamp(5.0, 13.0);

        let pulse = 0.5 + 0.5 * (timestamp_sec * 12.0).sin();
        let outer_r = core_r * (1.75 + 0.45 * pulse);

        // Wide luminous bloom halo.
        draw_radial_glow(rgb, width, height, ax, ay, outer_r * 1.85, [255, 120, 40], 0.55);
        draw_radial_glow(rgb, width, height, ax, ay, core_r * 2.1, [255, 220, 80], 0.72);

        // Solid glowing active core + crisp white-gold double ring.
        draw_glow_dot(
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
        draw_aa_ring(
            rgb,
            width,
            height,
            ax,
            ay,
            outer_r,
            2.4,
            [255, 232, 110],
            0.92,
        );
        draw_aa_ring(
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

        // Floating sleek note badge just above the played fret/string.
        let note_name = format_midi_note(an.midi_pitch);
        let string_num = 6 - an.string; // Guitarist convention: 6=Low-E .. 1=High-E
        let badge_text = format!("{note_name}  S{string_num}:F{}", an.fret);
        let scale = 2usize;
        let text_w = measure_text_px(&badge_text, scale);
        let pad_x = 10isize;
        let badge_w = text_w as isize + pad_x * 2;
        let badge_h = (7 * scale) as isize + 12;

        let bx = (ax.round() as isize - badge_w / 2).clamp(12, width as isize - badge_w - 12);
        let by = (ay.round() as isize - (outer_r.round() as isize) - badge_h - 14)
            .clamp(60, height as isize - badge_h - 12);

        // Connector tick from badge bottom to outer ring.
        draw_aa_line(
            rgb,
            width,
            height,
            ((bx + badge_w / 2) as f64, (by + badge_h) as f64),
            (ax, ay - outer_r),
            1.6,
            [255, 224, 105],
            0.85,
        );

        draw_translucent_rect(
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
        draw_text(
            rgb,
            width,
            height,
            &badge_text,
            bx + pad_x,
            by + 6,
            scale,
            [255, 242, 185],
        );
    }
}

fn render_telemetry_hud(rgb: &mut [u8], width: usize, height: usize, t: &HudTelemetry) {
    let margin = 14isize;
    let bar_h = 44isize;
    let bar_w = (width as isize - 2 * margin).max(200);

    // Dark translucent top glass HUD bar with crisp accent border.
    draw_translucent_rect(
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
    draw_glow_dot(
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
    let reproj_str = match t.reproj_px {
        Some(px) => format!("{px:.1}px"),
        None => "--".to_string(),
    };
    let note_str = t.detected_note.as_deref().unwrap_or("--");
    let hand_str = match t.hand_zone {
        Some(hz) => format!("F{:.0}-{:.0}", hz.min_fret, hz.max_fret),
        None => "--".to_string(),
    };

    let left_txt = "FRETSIGHT";
    draw_text(rgb, width, height, left_txt, margin + 32, text_y, 2, [82, 232, 255]);

    let hud_line = format!(
        "FPS {:4.1} | INF {:4.1}ms | AUD {:4.2}ms | ERR {:>5} | HAND {:<5} | NOTE {:<9} | {}",
        t.fps, t.infer_ms, t.audio_ms, reproj_str, hand_str, note_str, t.scale_label
    );

    // Automatically pick scale 2 on 720p+ if it fits, else scale 1.
    let left_end = margin + 32 + measure_text_px(left_txt, 2) as isize + 18;
    let avail = (margin + bar_w - 12) - left_end;
    let scale = if (measure_text_px(&hud_line, 2) as isize) <= avail {
        2
    } else {
        1
    };
    let hud_y = 10 + (bar_h - (7 * scale) as isize) / 2;
    draw_text(rgb, width, height, &hud_line, left_end, hud_y, scale, [232, 240, 248]);

    // Bottom-left compact legend pill.
    let leg_text = "GOLD: Root   CYAN: Scale   RING: Active Note   PURPLE: Hand Zone";
    let leg_scale = 1usize;
    let leg_w = measure_text_px(leg_text, leg_scale) as isize + 20;
    let leg_h = 22isize;
    let leg_y = height as isize - leg_h - 10;
    draw_translucent_rect(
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
    draw_text(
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

#[inline]
fn blend_px(rgb: &mut [u8], width: usize, height: usize, x: isize, y: isize, col: [u8; 3], alpha: f32) {
    if x < 0 || y < 0 || x >= width as isize || y >= height as isize || alpha <= 0.002 {
        return;
    }
    let a = alpha.clamp(0.0, 1.0);
    let inv = 1.0 - a;
    let idx = (y as usize * width + x as usize) * 3;
    rgb[idx] = (rgb[idx] as f32 * inv + col[0] as f32 * a).round() as u8;
    rgb[idx + 1] = (rgb[idx + 1] as f32 * inv + col[1] as f32 * a).round() as u8;
    rgb[idx + 2] = (rgb[idx + 2] as f32 * inv + col[2] as f32 * a).round() as u8;
}

/// Smooth anti-aliased line segment using exact point-to-segment distance field over tight bbox.
fn draw_aa_line(
    rgb: &mut [u8],
    width: usize,
    height: usize,
    p0: (f64, f64),
    p1: (f64, f64),
    thickness: f64,
    col: [u8; 3],
    alpha: f32,
) {
    let half_w = thickness * 0.5;
    let pad = half_w + 1.5;
    let min_x = (p0.0.min(p1.0) - pad).floor().max(0.0) as isize;
    let max_x = (p0.0.max(p1.0) + pad).ceil().min((width - 1) as f64) as isize;
    let min_y = (p0.1.min(p1.1) - pad).floor().max(0.0) as isize;
    let max_y = (p0.1.max(p1.1) + pad).ceil().min((height - 1) as f64) as isize;

    let dx = p1.0 - p0.0;
    let dy = p1.1 - p0.1;
    let len_sq = dx * dx + dy * dy;
    if len_sq < 1e-6 {
        return;
    }

    for y in min_y..=max_y {
        let fy = y as f64;
        for x in min_x..=max_x {
            let fx = x as f64;
            let t = (((fx - p0.0) * dx + (fy - p0.1) * dy) / len_sq).clamp(0.0, 1.0);
            let px = p0.0 + t * dx;
            let py = p0.1 + t * dy;
            let dist = ((fx - px).powi(2) + (fy - py).powi(2)).sqrt();
            if dist < half_w + 1.0 {
                let cov = (half_w + 1.0 - dist).clamp(0.0, 1.0) as f32;
                blend_px(rgb, width, height, x, y, col, alpha * cov);
            }
        }
    }
}

/// Soft radial glow halo (additive-like luminous blend).
fn draw_radial_glow(
    rgb: &mut [u8],
    width: usize,
    height: usize,
    cx: f64,
    cy: f64,
    radius: f64,
    col: [u8; 3],
    max_alpha: f32,
) {
    let min_x = (cx - radius).floor().max(0.0) as isize;
    let max_x = (cx + radius).ceil().min((width - 1) as f64) as isize;
    let min_y = (cy - radius).floor().max(0.0) as isize;
    let max_y = (cy + radius).ceil().min((height - 1) as f64) as isize;

    for y in min_y..=max_y {
        let dy = y as f64 - cy;
        for x in min_x..=max_x {
            let dx = x as f64 - cx;
            let d = (dx * dx + dy * dy).sqrt();
            if d < radius {
                let t = (1.0 - d / radius) as f32;
                let a = max_alpha * t * t;
                blend_px(rgb, width, height, x, y, col, a);
            }
        }
    }
}

/// Glowing translucent scale/status dot with smooth outer halo and crisp filled core.
#[allow(clippy::too_many_arguments)]
fn draw_glow_dot(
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

    for y in min_y..=max_y {
        let dy = y as f64 - cy;
        for x in min_x..=max_x {
            let dx = x as f64 - cx;
            let d = (dx * dx + dy * dy).sqrt();
            if d <= radius + 1.0 {
                let cov = (radius + 1.0 - d).clamp(0.0, 1.0) as f32;
                blend_px(rgb, width, height, x, y, core_col, alpha * cov);
            } else if d < outer {
                let t = (1.0 - (d - radius) / (outer - radius)) as f32;
                blend_px(rgb, width, height, x, y, glow_col, alpha * 0.42 * t * t);
            }
        }
    }
}

/// Crisp anti-aliased hollow circle ring.
#[allow(clippy::too_many_arguments)]
fn draw_aa_ring(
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
    let outer = radius + half_t + 1.2;
    let min_x = (cx - outer).floor().max(0.0) as isize;
    let max_x = (cx + outer).ceil().min((width - 1) as f64) as isize;
    let min_y = (cy - outer).floor().max(0.0) as isize;
    let max_y = (cy + outer).ceil().min((height - 1) as f64) as isize;

    for y in min_y..=max_y {
        let dy = y as f64 - cy;
        for x in min_x..=max_x {
            let dx = x as f64 - cx;
            let d = (dx * dx + dy * dy).sqrt();
            let ring_dist = (d - radius).abs();
            if ring_dist < half_t + 1.0 {
                let cov = (half_t + 1.0 - ring_dist).clamp(0.0, 1.0) as f32;
                blend_px(rgb, width, height, x, y, col, alpha * cov);
            }
        }
    }
}

/// Dark translucent HUD panel rectangle with optional 1px accent border.
#[allow(clippy::too_many_arguments)]
fn draw_translucent_rect(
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

    for y in sy..=y1 {
        for x in sx..=x1 {
            let is_edge = x == x0 || x == x0 + w - 1 || y == y0 || y == y0 + h - 1;
            if is_edge {
                if let Some((bcol, balpha)) = border {
                    blend_px(rgb, width, height, x, y, bcol, balpha);
                    continue;
                }
            }
            blend_px(rgb, width, height, x, y, fill, alpha);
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

/// Draw crisp 5x7 bitmap text with subtle 1px drop shadow.
#[allow(clippy::too_many_arguments)]
fn draw_text(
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
    for ch in text.chars() {
        let glyph = glyph_5x7(ch);
        for (row, &bits) in glyph.iter().enumerate() {
            for col_i in 0..5 {
                if (bits >> (4 - col_i)) & 1 != 0 {
                    for sy in 0..scale {
                        for sx in 0..scale {
                            let px = cursor_x + (col_i * scale + sx) as isize;
                            let py = y + (row * scale + sy) as isize;
                            // Subtle dark drop shadow for readability over bright pixels.
                            blend_px(rgb, width, height, px + 1, py + 1, [4, 6, 10], 0.72);
                            blend_px(rgb, width, height, px, py, col, 0.98);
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
        _ => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
    }
}
