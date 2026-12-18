// Senses only clicks, so egui hands a drag starting on it to the view below.

use eframe::egui;
use glam::{Quat, Vec3};

const HALF_SIZE: f32 = 50.0;
const MARGIN: f32 = 8.0;
const SPHERE: f32 = 11.0;
// Virtual eye distance in arm lengths, for the perspective of the sphere sizes.
const EYE: f32 = 4.0;

struct Sphere {
    axis: usize,
    plus: bool,
    pos: egui::Pos2,
    depth: f32,
    scale: f32,
}

// `colors` are ordered +X -X +Y -Y +Z -Z. Call after the view's drag widget, so the gizmo is hit on top.
pub fn show(
    ui: &egui::Ui,
    viewport: egui::Rect,
    rot: Quat,
    colors: &[egui::Color32; 6],
    icons: &[[egui::Image<'static>; 2]; 3],
) -> Option<(usize, bool)> {
    let center = egui::pos2(
        viewport.right() - MARGIN - HALF_SIZE,
        viewport.top() + MARGIN + HALF_SIZE,
    );
    let rect = egui::Rect::from_center_size(center, egui::Vec2::splat(2.0 * HALF_SIZE));
    let to_camera = rot.inverse();
    let mut spheres: Vec<Sphere> = (0..6)
        .map(|k| {
            let (axis, plus) = (k / 2, k % 2 == 0);
            let c = to_camera * (Vec3::AXES[axis] * if plus { 1.0 } else { -1.0 });
            Sphere {
                axis,
                plus,
                pos: center + egui::vec2(c.x, -c.y) * 37.0,
                depth: c.z,
                scale: EYE / (EYE - c.z),
            }
        })
        .collect();
    spheres.sort_by(|a, b| a.depth.total_cmp(&b.depth));

    let response = ui.interact(rect, ui.id().with("gizmo"), egui::Sense::click());
    let picked = response
        .hover_pos()
        .or(response.interact_pointer_pos())
        .and_then(|p| {
            spheres
                .iter()
                .rev()
                .find(|s| s.pos.distance(p) <= SPHERE * s.scale)
        })
        .map(|s| (s.axis, s.plus));

    let painter = ui.painter();
    let background = if ui.visuals().dark_mode {
        egui::Color32::BLACK
    } else {
        egui::Color32::WHITE
    };
    for s in &spheres {
        let base = colors[2 * s.axis + !s.plus as usize];
        let mut color = base.lerp_to_gamma(background, (-s.depth).max(0.0) * 0.3);
        if picked == Some((s.axis, s.plus)) {
            color = color.lerp_to_gamma(egui::Color32::WHITE, 0.3);
        }
        painter.line_segment([center, s.pos], egui::Stroke::new(2.0, color));
        painter.circle_filled(s.pos, SPHERE * s.scale, color);
        icons[s.axis][s.plus as usize]
            .clone()
            .tint(egui::Color32::WHITE)
            .paint_at(
                ui,
                egui::Rect::from_center_size(s.pos, egui::Vec2::splat(20.0 * s.scale)),
            );
    }

    let clicked = response.clicked();
    if picked.is_some() {
        response.on_hover_cursor(egui::CursorIcon::PointingHand);
    }
    if clicked { picked } else { None }
}
