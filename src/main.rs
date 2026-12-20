mod camera;
mod gestures;
mod gizmo;
mod mesh;
#[cfg(not(target_arch = "wasm32"))]
mod native;
mod render;
mod settings;
#[cfg(target_arch = "wasm32")]
mod web;

use camera::{Camera, Input, Projection, View};
use eframe::{
    egui::{self, Color32, Image},
    egui_wgpu,
};
use gestures::{Gesture, Gestures};
use glam::{
    Vec2, Vec3,
    camera::rh::{proj::directx, view::look_at_mat4},
};
use mesh::{AXIS_COLORS, Mesh, Model};
#[cfg(not(target_arch = "wasm32"))]
use native::{Platform, report};
use palette::{IntoColor, Oklab, Oklch};
use render::Renderer;
use settings::Configuration;
use std::sync::OnceLock;
#[cfg(target_arch = "wasm32")]
use web::{Platform, report};

const VERTICAL_FOV: f32 = 0.5;
const ARROW_STEP: f32 = std::f32::consts::PI / 12.0;
const ARROW_HOLD_SECS: f64 = 0.25;
const ARROW_ORBIT_SPEED: f32 = std::f32::consts::FRAC_PI_2;
const AXIS_HIDE_DEG: f32 = 5.0;
const ORBIT_PER_POINT: f32 = 0.008;
const HIGHLIGHT_GRAY: Color32 = Color32::from_gray(128);

// Frames per second, averaged over about a second.
#[derive(Default)]
struct Fps {
    elapsed: f32,
    frames: u32,
    latest: Option<f32>,
}

impl Fps {
    fn update(&mut self, dt: f32) {
        self.elapsed += dt;
        self.frames += 1;
        if self.elapsed >= 1.0 {
            self.latest = Some(self.frames as f32 / self.elapsed);
            (self.elapsed, self.frames) = (0.0, 0);
        }
    }
}

fn smoothstep(t: f32) -> f32 {
    t * t * (3.0 - 2.0 * t)
}

struct App {
    model: Model,
    camera: Camera,
    home_plus: bool, // side the Reset button last set: true = positive axes towards the camera
    config: Configuration,
    fps: Fps,
    arrow_start: [Option<f64>; 4], // left, right, up, down
    gestures: Gestures,
}

// Static, so never dropped: the file watcher stays alive for the whole process.
struct Fixed {
    platform: Platform,
    icons: Icons,
    axis_colors: [Color32; 6], // +X -X +Y -Y +Z -Z
    msaa_supported: bool,
}

static FIXED: OnceLock<Fixed> = OnceLock::new();

fn fixed() -> &'static Fixed {
    FIXED.get().expect("FIXED not initialized")
}

struct Icons {
    home: Image<'static>,
    ortho: Image<'static>,
    perspective: Image<'static>,
    eye: Image<'static>,            // display settings
    axes: [[Image<'static>; 2]; 3], // [axis][plus as usize]
}

impl Icons {
    fn new() -> Self {
        // The SVGs are drawn in white, so the button can tint them.
        macro_rules! icon {
            ($name:literal) => {
                Image::from_bytes(
                    concat!("bytes://", $name, ".svg"),
                    include_bytes!(concat!("../assets/", $name, ".svg")).as_slice(),
                )
            };
        }
        Icons {
            home: icon!("home"),
            ortho: icon!("ortho"),
            perspective: icon!("perspective"),
            eye: icon!("eye"),
            axes: [
                [icon!("x_minus"), icon!("x_plus")],
                [icon!("y_minus"), icon!("y_plus")],
                [icon!("z_minus"), icon!("z_plus")],
            ],
        }
    }
}

fn animate(ui: &egui::Ui, id: egui::Id, value: bool) -> f32 {
    ui.ctx()
        .animate_bool_with_time_and_easing(id, value, 0.4, smoothstep)
}

// The SVGs include their padding, so the button adds none.
fn icon_button(
    ui: &mut egui::Ui,
    icon: &Image<'static>,
    selected: bool,
    highlight: Color32,
    hover: &str,
) -> egui::Response {
    let id = ui.next_auto_id();
    let t = animate(ui, id.with("highlight"), selected);
    let visuals = ui
        .ctx()
        .read_response(id)
        .map_or(ui.visuals().widgets.inactive, |r| *ui.style().interact(&r));
    let text = ui
        .visuals()
        .override_text_color
        .unwrap_or(visuals.text_color());
    let image = icon
        .clone()
        .fit_to_original_size(1.0)
        .tint(text.lerp_to_gamma(Color32::WHITE, t));
    let button = egui::Button::image(image)
        .image_tint_follows_text_color(false)
        .fill(visuals.weak_bg_fill.lerp_to_gamma(highlight, t))
        .corner_radius(4)
        .selected(selected);
    let padding = std::mem::replace(&mut ui.spacing_mut().button_padding, egui::Vec2::ZERO);
    let response = ui.add(button);
    ui.spacing_mut().button_padding = padding;
    response.on_hover_text(hover)
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        // A failed load (e.g. a half-written file) keeps the current model; the write completing it reloads again.
        if let Some(result) = fixed().platform.latest_reload(ui.ctx()) {
            match result {
                Ok(mesh) => {
                    let rs = frame.wgpu_render_state().unwrap();
                    let mut egui_renderer = rs.renderer.write();
                    egui_renderer
                        .callback_resources
                        .get_mut::<Renderer>()
                        .unwrap()
                        .upload(&rs.device, &mesh.data, &mesh.axes);
                    self.model = mesh.model;
                }
                Err(e) => report(&format!("reload failed: {e}")),
            }
        }
        let now = ui.input(|i| i.time);
        self.fps.update(ui.input(|i| i.unstable_dt));
        use egui::Key::*;
        let typing = ui.ctx().egui_wants_keyboard_input();
        let shortcut = ui.input(|i| [Num4, Num5].map(|k| !typing && i.key_pressed(k)));
        let axis_key = ui.input(|i| [Num1, Num2, Num3].map(|k| !typing && i.key_pressed(k)));
        // A tap steps on key-up, added to the goal so taps during a transition accumulate. Holding past ARROW_HOLD_SECS
        // orbits continuously instead. OS key repeat is ignored.
        let (mut tap, mut hold) = ([false; 4], [false; 4]);
        let mut wait: Option<f64> = None;
        let mut hold_start = f64::INFINITY;
        ui.input(|i| {
            for (j, k) in [ArrowLeft, ArrowRight, ArrowUp, ArrowDown]
                .into_iter()
                .enumerate()
            {
                let start = &mut self.arrow_start[j];
                if typing {
                    *start = None;
                    continue;
                }
                if i.key_pressed(k) && start.is_none() {
                    *start = Some(now);
                }
                let Some(t0) = *start else { continue };
                if i.key_released(k) {
                    tap[j] = now - t0 < ARROW_HOLD_SECS;
                    *start = None;
                } else if !i.key_down(k) {
                    *start = None; // release lost, e.g. on focus change
                } else if now - t0 >= ARROW_HOLD_SECS {
                    hold[j] = true;
                    hold_start = hold_start.min(t0 + ARROW_HOLD_SECS);
                } else {
                    wait = Some(wait.map_or(ARROW_HOLD_SECS - (now - t0), |w| {
                        w.min(ARROW_HOLD_SECS - (now - t0))
                    }));
                }
            }
        });
        let dir = |[left, right, up, down]: [bool; 4]| {
            (
                (right as i32 - left as i32) as f32,
                (up as i32 - down as i32) as f32,
            )
        };
        let (yaw, pitch) = dir(tap);
        if yaw != 0.0 || pitch != 0.0 {
            let step = View {
                yaw: -yaw * ARROW_STEP,
                pitch: pitch * ARROW_STEP,
                ..View::default()
            };
            let goal = self.camera.goal();
            let projection = self.camera.projection.goal;
            self.camera
                .animate_to((goal + step).wrapped(), projection, now);
        }
        if hold.contains(&true) {
            let (yaw, pitch) = dir(hold);
            let rate = View {
                yaw: -yaw * ARROW_ORBIT_SPEED,
                pitch: pitch * ARROW_ORBIT_SPEED,
                ..View::default()
            };
            self.camera.hold_keys(rate, hold_start, now);
            ui.ctx().request_repaint();
        } else {
            self.camera.release(Input::Keys, now);
            if let Some(w) = wait {
                ui.ctx()
                    .request_repaint_after(std::time::Duration::from_secs_f64(w));
            }
        }
        egui::Area::new("buttons".into())
            .fixed_pos(egui::pos2(8.0, 8.0))
            .show(ui.ctx(), |ui| {
                ui.horizontal(|ui| {
                    // Pressing Reset while its view is active switches to the opposite side.
                    let hover = if self.home_plus {
                        "Reset view, positive axes towards camera (4)"
                    } else {
                        "Reset view, positive axes away from camera (4)"
                    };
                    let fit = fit_log_dist(&self.model);
                    let active = self
                        .camera
                        .heading_to(View::home(self.home_plus, fit), Projection::Perspective);
                    if icon_button(ui, &fixed().icons.home, active, HIGHLIGHT_GRAY, hover).clicked()
                        || shortcut[0]
                    {
                        if active {
                            self.home_plus = !self.home_plus;
                        }
                        self.camera.animate_to(
                            View::home(self.home_plus, fit),
                            Projection::Perspective,
                            now,
                        );
                    }

                    let projection = &mut self.camera.projection.goal;
                    let (icon, hover) = match projection {
                        Projection::Orthographic => (&fixed().icons.ortho, "Orthographic (5)"),
                        Projection::Perspective => (&fixed().icons.perspective, "Perspective (5)"),
                    };
                    if icon_button(ui, icon, false, HIGHLIGHT_GRAY, hover).clicked() || shortcut[1]
                    {
                        *projection = projection.toggled();
                    }

                    let settings = egui::Id::new("settings");
                    let settings_open = egui::Popup::is_id_open(ui.ctx(), settings);
                    // Render continuously while open, so the FPS reading measures real rendering speed.
                    if settings_open {
                        ui.ctx().request_repaint();
                    }
                    let response = icon_button(
                        ui,
                        &fixed().icons.eye,
                        settings_open,
                        HIGHLIGHT_GRAY,
                        "Display settings",
                    );
                    egui::Popup::from_toggle_button_response(&response)
                        .id(settings)
                        .gap(8.0)
                        .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
                        .show(|ui| {
                            settings::show(
                                ui,
                                &mut self.config,
                                fixed().msaa_supported,
                                self.fps.latest,
                                self.model.tri_count,
                            );
                        });
                });
            });
        {
            let rect = ui.max_rect();
            let response = ui.allocate_rect(rect, egui::Sense::drag());
            let aspect = rect.width() / rect.height();

            // VERTICAL_FOV applies to the narrower window side.
            let half_height =
                |view: &View| view.dist() * (VERTICAL_FOV / 2.0).tan() / aspect.min(1.0);
            let h = half_height(&self.camera.current);
            match self.gestures.update(&response) {
                Gesture::None => {}
                Gesture::Catch => self.camera.catch(),
                Gesture::Orbit { delta } => self.camera.move_by(Input::Pointer, orbit(delta), now),
                Gesture::PanZoom { pan, zoom } => {
                    if pan != egui::Vec2::ZERO {
                        let pan = View {
                            pan: Vec2::new(-pan.x, pan.y) * 2.0 * h / rect.height(),
                            ..View::default()
                        };
                        self.camera.move_by(Input::Pointer, pan, now);
                    }
                    self.camera.nudge(View {
                        log_dist: -zoom.ln(),
                        ..View::default()
                    });
                }
                Gesture::Release => self.camera.release(Input::Pointer, now),
            }

            if self.camera.advance(now, self.model.radius) {
                ui.ctx().request_repaint();
            }

            // Projection blend as a dolly zoom, keeping the visible height at the target.
            let view = self.camera.current;
            let (rot, target, dist, h) = (
                view.rot(),
                view.target(self.model.center),
                view.dist(),
                half_height(&view),
            );
            let half_fov = (h / dist).atan() * (1.0 - self.camera.projection.mix.clamp(0.0, 1.0));
            let (eye_dist, proj) = if half_fov < 1e-3 {
                let far = dist + self.model.radius * 10.0;
                (
                    dist,
                    directx::orthographic(-h * aspect, h * aspect, -h, h, -far, far),
                )
            } else {
                // During the bounce past perspective the eye is closer than dist: keep the near plane in front of it.
                let eye_dist = h / half_fov.tan();
                let back = eye_dist - dist;
                (
                    eye_dist,
                    directx::perspective(
                        2.0 * half_fov,
                        aspect,
                        (back + dist * 0.01).max(dist * 1e-3),
                        back + dist + self.model.radius * 10.0,
                    ),
                )
            };
            let view = look_at_mat4(target + rot * Vec3::Z * eye_dist, target, rot * Vec3::Y);
            let mvp = proj * view;
            let light = rot * Vec3::new(0.3, 0.5, 1.0).normalize();
            // Order +X +Y +Z -X -Y -Z, unlike AXIS_COLORS.
            let lab = [29.0, 149.0, 269.0, 209.0, 329.0, 89.0].map(|hue| {
                // TODO: Are we calculating colors on every frame? Can this be cached? I don't like hue to be defined in multiple places. Perhaps instead of a build script we create a cached function, which takes enum x y z, is_positive bool, lightnress, chrome and retuns the color?
                let lab: Oklab =
                    Oklch::new(self.config.lightness, self.config.chroma, hue).into_color();
                [lab.l, lab.a, lab.b, 0.0]
            });
            let forward = rot * Vec3::Z;
            let axis_fade = [0, 1, 2].map(|i| {
                let deg = forward[i].abs().min(1.0).acos().to_degrees();
                smoothstep(((deg - AXIS_HIDE_DEG) / (10.0 - AXIS_HIDE_DEG)).clamp(0.0, 1.0))
            });
            let uniforms = render::Uniforms {
                mvp: mvp.to_cols_array(),
                lab,
                light: light.to_array(),
                shadow: self.config.shadow,
                viewport: [0.0; 2],
                alpha: self.config.opacity,
                mesh_half_width: 0.0,
                axis_half_width: 0.0,
                axis_fade,
            };
            let callback = render::Frame {
                rect,
                uniforms,
                msaa: self.config.msaa,
                peels: self.config.peels as u32,
                show_axes: self.config.show_axes,
                show_mesh: self.config.show_mesh,
            };
            ui.painter()
                .add(egui_wgpu::Callback::new_paint_callback(rect, callback));
            let to_screen = |p: Vec3| {
                let clip = mvp * p.extend(1.0);
                (clip.w > 0.0).then(|| {
                    rect.center()
                        + egui::vec2(
                            clip.x / clip.w * rect.width(),
                            -clip.y / clip.w * rect.height(),
                        ) / 2.0
                })
            };
            let font = egui::FontId::monospace(14.0);
            for i in (0..3).filter(|&i| self.config.show_dimensions && axis_fade[i] > 0.0) {
                for (v, sign) in [
                    (self.model.bounds[0][i], -1.0),
                    (self.model.bounds[1][i], 1.0),
                ] {
                    let p = Vec3::AXES[i] * v;
                    let Some(pos) = to_screen(p) else { continue };
                    let half = 2 * i + (v < 0.0) as usize;
                    let color = fixed().axis_colors[half].gamma_multiply(axis_fade[i]);
                    ui.painter().circle_filled(pos, 4.0, color);
                    let dir = to_screen(p + Vec3::AXES[i] * self.model.radius * 0.01)
                        .map(|q| (q - pos) * sign)
                        .filter(|d| d.length() > 1e-3)
                        .map_or(egui::vec2(1.0, -1.0).normalized(), |d| d.normalized());
                    let galley =
                        ui.painter()
                            .layout_no_wrap(format!("{v:.2}"), font.clone(), color);
                    let size = galley.size();
                    let reach = 6.0 + (dir.x.abs() * size.x + dir.y.abs() * size.y) / 2.0;
                    ui.painter()
                        .galley(pos + dir * reach - size / 2.0, galley, color);
                }
            }

            let clicked = gizmo::show(
                ui,
                rect,
                self.camera.current.rot(),
                &fixed().axis_colors,
                &fixed().icons.axes,
            );
            let key = axis_key.iter().position(|&k| k).map(|i| (i, true));
            if let Some((i, mut plus)) = clicked.or(key) {
                let fit = fit_log_dist(&self.model);
                let ortho = Projection::Orthographic;
                if self.camera.heading_to(View::axis(i, plus, fit), ortho) {
                    plus = !plus;
                }
                self.camera.animate_to(View::axis(i, plus, fit), ortho, now);
                ui.ctx().request_repaint();
            }
        }
    }

    // Background color
    fn clear_color(&self, visuals: &egui::Visuals) -> [f32; 4] {
        if visuals.dark_mode {
            [0.0, 0.0, 0.0, 1.0]
        } else {
            [1.0, 1.0, 1.0, 1.0]
        }
    }
}

fn fit_log_dist(model: &Model) -> f32 {
    (model.radius / (VERTICAL_FOV / 2.0).tan() * 1.1).ln()
}

fn orbit(d: egui::Vec2) -> View {
    View {
        yaw: -d.x * ORBIT_PER_POINT,
        pitch: -d.y * ORBIT_PER_POINT,
        ..View::default()
    }
}

impl App {
    fn new(cc: &eframe::CreationContext, mesh: Mesh, platform: Platform) -> Self {
        let model = mesh.model;
        cc.egui_ctx
            .all_styles_mut(|s| s.override_text_style = Some(egui::TextStyle::Monospace));
        let rs = cc.wgpu_render_state.as_ref().unwrap();
        let renderer = Renderer::new(rs, &mesh.data, &mesh.axes);
        let msaa_supported = renderer.msaa_supported;
        rs.renderer.write().callback_resources.insert(renderer);
        egui_extras::install_image_loaders(&cc.egui_ctx);
        let fixed = Fixed {
            platform,
            icons: Icons::new(),
            axis_colors: AXIS_COLORS.map(|c| {
                let [r, g, b] = c.map(|v| (v * 255.0).round() as u8);
                Color32::from_rgb(r, g, b)
            }),
            msaa_supported,
        };
        if FIXED.set(fixed).is_err() {
            panic!("FIXED initialized twice");
        }
        App {
            model,
            camera: Camera::new(
                View::home(true, fit_log_dist(&model)),
                Projection::Perspective,
            ),
            home_plus: true,
            config: Configuration {
                msaa: msaa_supported,
                ..Default::default()
            },
            fps: Fps::default(),
            arrow_start: [None; 4],
            gestures: Gestures::new(cc),
        }
    }
}

fn main() {
    #[cfg(not(target_arch = "wasm32"))]
    native::main();
    #[cfg(target_arch = "wasm32")]
    web::main();
}
