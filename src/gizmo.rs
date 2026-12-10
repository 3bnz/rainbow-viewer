// Blender-style navigation gizmo: six spheres for the signed world axes around a center, turning with the camera.
// Unlike Blender every sphere is filled, each with its own axis direction color (the negative ones with the
// opposite hue), and labeled with the axis icons. Clicking a sphere asks for that axis view; dragging on the
// gizmo orbits. This module only draws and reports; the caller moves the camera.

use eframe::egui;
use glam::{Quat, Vec3};

const RADIUS: f32 = 50.0; // half the side of the gizmo's square, which takes the clicks and drags
const MARGIN: f32 = 8.0; // from the top-right corner of the viewport
const ARM: f32 = 37.0; // distance of a sphere's center from the gizmo's center, for an axis in the screen plane
const SPHERE: f32 = 11.0; // sphere radius, for a sphere in the screen plane through the gizmo's center
const ICON: f32 = 20.0; // size of the icon drawn on a sphere, likewise
// Perspective of the sphere sizes: a virtual eye this many arm lengths from the gizmo's center. A sphere at depth z
// (-1 far .. 1 near) is scaled by EYE / (EYE - z): 0.8 at the back, 1 in the middle, 1.33 at the front.
const EYE: f32 = 4.0;
const BACK_DIM: f32 = 0.3; // spheres pointing away fade this much towards the background
const HOVER_LIGHTEN: f32 = 0.3;

pub struct Output {
    pub clicked: Option<(usize, bool)>, // a sphere was clicked: (axis, positive side)
    pub drag: egui::Vec2,               // primary-button drag on the gizmo this frame
    pub response: egui::Response,
}

// A signed axis as seen on screen.
struct Sphere {
    axis: usize,
    plus: bool,
    pos: egui::Pos2,
    depth: f32, // camera-space z: positive points towards the viewer
    scale: f32, // perspective size factor from depth
}

// `rot` is the camera rotation (camera space to world); `colors` and `icons` are ordered +X -X +Y -Y +Z -Z and
// [axis][plus as usize].
pub fn show(
    ctx: &egui::Context,
    viewport: egui::Rect,
    rot: Quat,
    colors: &[egui::Color32; 6],
    icons: &[[egui::Image<'static>; 2]; 3],
) -> Output {
    let center = egui::pos2(
        viewport.right() - MARGIN - RADIUS,
        viewport.top() + MARGIN + RADIUS,
    );
    let rect = egui::Rect::from_center_size(center, egui::Vec2::splat(2.0 * RADIUS));
    // Orthographic projection of the world axes into camera space (x right, y up, z towards the viewer).
    let to_camera = rot.inverse();
    let mut spheres: Vec<Sphere> = (0..6)
        .map(|k| {
            let (axis, plus) = (k / 2, k % 2 == 0);
            let c = to_camera * (Vec3::AXES[axis] * if plus { 1.0 } else { -1.0 });
            Sphere {
                axis,
                plus,
                pos: center + egui::vec2(c.x, -c.y) * ARM,
                depth: c.z,
                scale: EYE / (EYE - c.z),
            }
        })
        .collect();
    spheres.sort_by(|a, b| a.depth.total_cmp(&b.depth)); // far to near: draw order

    egui::Area::new("gizmo".into())
        .fixed_pos(rect.min)
        .show(ctx, |ui| {
            let response = ui.allocate_rect(rect, egui::Sense::click_and_drag());
            // The front-most sphere under the pointer.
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
                let mut color = base.lerp_to_gamma(background, (-s.depth).max(0.0) * BACK_DIM);
                if picked == Some((s.axis, s.plus)) {
                    color = color.lerp_to_gamma(egui::Color32::WHITE, HOVER_LIGHTEN);
                }
                // Unlike Blender, lines lead to the negative spheres too.
                painter.line_segment([center, s.pos], egui::Stroke::new(2.0, color));
                painter.circle_filled(s.pos, SPHERE * s.scale, color);
                icons[s.axis][s.plus as usize]
                    .clone()
                    .tint(egui::Color32::WHITE)
                    .paint_at(
                        ui,
                        egui::Rect::from_center_size(s.pos, egui::Vec2::splat(ICON * s.scale)),
                    );
            }

            let clicked = if response.clicked() { picked } else { None };
            let drag = if response.dragged_by(egui::PointerButton::Primary) {
                response.drag_delta()
            } else {
                egui::Vec2::ZERO
            };
            let response = if picked.is_some() {
                response.on_hover_cursor(egui::CursorIcon::PointingHand)
            } else {
                response
            };
            Output {
                clicked,
                drag,
                response,
            }
        })
        .inner
}
