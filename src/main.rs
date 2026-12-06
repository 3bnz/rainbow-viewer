use eframe::{egui, egui_glow, glow, glow::HasContext};
use palette::{IntoColor, Oklab, Oklch, Srgb};
use glam::{Mat3, Quat, Vec3, camera::rh::{proj::opengl, view::look_at_mat4}};
use notify_debouncer_mini::{DebounceEventResult, DebouncedEventBatch, Debouncer, new_debouncer, notify::{RecommendedWatcher, RecursiveMode}};
use std::io::Read;

const FOV: f32 = 0.5; // vertical field of view in radians; ortho uses the same visible height at the target
const ANIM_SECS: f64 = 0.4; // duration of button-triggered camera transitions
const ARROW_STEP: f32 = std::f32::consts::PI / 12.0; // 15°: orbit per arrow key tap
const FPS_WINDOW: f64 = 0.5; // FPS counter aggregation window in seconds: the worst frame rate is published once per window
const HOLD_SECS: f64 = 0.25; // an arrow key held at least this long orbits continuously instead of stepping
const ORBIT_SPEED: f32 = std::f32::consts::FRAC_PI_2; // 90°/s: continuous orbit while an arrow key is held
const MESH_WIDTH: f32 = 1.0; // wireframe edge width in screen pixels (half drawn by each of the two faces sharing an edge)
const AXIS_WIDTH: f32 = 4.0; // axis line width in screen pixels (drawn at AXIS_WIDTH × the supersampling factor)
// Highlight of the Reset and display-settings buttons: neutral gray at the axis colors' OKLCH lightness 0.6.
const HIGHLIGHT_GRAY: egui::Color32 = egui::Color32::from_gray(128);

// What the view buttons set and compare: orientation (maps camera space, x right / y up / z back, to world),
// target relative to the model center, and projection. Zoom is separate (App::dist) and never part of a view.
#[derive(Clone, Copy, PartialEq)]
struct View {
    rot: Quat,
    offset: Vec3,
    ortho: bool,
}

impl View {
    // Slerp the rotation and lerp the offset; projection is animated separately (App::ortho_mix).
    fn lerp(self, to: View, t: f32) -> View {
        View { rot: self.rot.slerp(to.rot, t), offset: self.offset.lerp(to.offset, t), ortho: self.ortho }
    }
}

struct Anim {
    from: View,
    to: View,
    start: f64,
}

fn smoothstep(t: f32) -> f32 {
    t * t * (3.0 - 2.0 * t)
}

// GL objects; all are plain handles, so the struct is Copy and moves into the paint callback.
#[derive(Clone, Copy)]
struct Gl {
    scene: glow::Program,
    composite: glow::Program,
    vao: glow::VertexArray,
    layer_fbo: glow::Framebuffer, // color = layer, depth = depth[i % 2] (ping-pong per peel)
    accum_fbo: glow::Framebuffer, // color = accum
    layer: glow::Texture,
    accum: glow::Texture,
    depth: [glow::Texture; 2],
    vbo: glow::Buffer, // model triangles followed by the 6 axis line vertices
    max_tex: i32,   // GL_MAX_TEXTURE_SIZE; caps the supersampled target size
    max_line: f32,  // widest supported line (ALIASED_LINE_WIDTH_RANGE max)
}

struct App {
    gl: Gl,
    tri_count: i32,
    center: Vec3,
    radius: f32,
    bounds: [Vec3; 2], // model min/max (without the origin)
    _watcher: Debouncer<RecommendedWatcher>, // kept alive: dropping it stops watching
    reload: std::sync::mpsc::Receiver<Result<Mesh, String>>, // models loaded by the watcher thread
    // Camera: eye = center + view.offset + view.rot * z * dist. view.ortho is the requested projection.
    view: View,
    dist: f32,
    anim: Option<Anim>, // view transition in progress; cancelled by mouse interaction
    ortho_mix: f32,     // current projection, 0 = perspective .. 1 = orthographic; follows view.ortho over ANIM_SECS
    icons: Icons,
    axis_colors: [egui::Color32; 6], // +X -X +Y -Y +Z -Z, see axis_colors()
    plus: [bool; 3],
    home_plus: bool, // side the Reset button last set: true = positive axes towards the camera
    lightness: f32,
    shadow: f32, // shading strength: 0 = flat colors .. 1 = faces turned away from the light go fully black
    chroma: f32,
    opacity: f32,
    show_axes: bool,
    show_mesh: bool,       // white triangle edges over the faces
    show_dimensions: bool, // min/max dots and coordinates on the axes
    peels: i32,
    fps: Option<f32>,    // worst frame rate of the last completed FPS_WINDOW; None = no continuous frames in it
    fps_start: f64,      // start of the current window
    fps_worst_dt: f32,   // longest continuous frame interval in the current window (0 = none yet)
    pointer_down: bool,  // a pointer button was held last frame (drags produce frames continuously)
    arrow_start: [Option<f64>; 4], // when each arrow key (left, right, up, down) went down; None = not held
    ssaa: i32, // supersampling factor: 1 (off), 2 or 4; the 3D view renders at ssaa× per side and is box-filtered down
}

// Button icons, built once; egui caches each rasterized SVG as a texture per URI and size.
struct Icons {
    home: egui::Image<'static>,
    ortho: egui::Image<'static>,
    perspective: egui::Image<'static>,
    eye: egui::Image<'static>, // display settings
    axes: [[egui::Image<'static>; 2]; 3], // [axis][plus as usize]
}

impl Icons {
    fn new() -> Self {
        // The assets stroke with currentColor, which resvg renders black; draw them white so the button tint
        // (image_tint_follows_text_color) gives them the text color.
        fn load(name: &str, svg: &str) -> egui::Image<'static> {
            egui::Image::from_bytes(format!("bytes://{name}.svg"), svg.replace("currentColor", "white").into_bytes())
        }
        macro_rules! icon {
            ($name:literal) => {
                load($name, include_str!(concat!("../assets/", $name, ".svg")))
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

// Fraction of a button-triggered camera transition (ANIM_SECS, smoothstep) towards `value`, as egui animation
// state under `id`; used so highlights fade in step with the camera.
fn animate(ui: &egui::Ui, id: egui::Id, value: bool) -> f32 {
    ui.ctx().animate_bool_with_time_and_easing(id, value, ANIM_SECS as f32, smoothstep)
}

// Icon button. The button is exactly the SVG's own size (rasterized at that size × pixels_per_point); the SVGs
// include their padding, so the button adds none. The SVGs are drawn white: unselected, the icon is tinted
// with the widget text color on the normal fill; selected, it is pure white on the highlight color. Selection
// fades between the two like a camera transition.
fn icon_button(ui: &mut egui::Ui, icon: &egui::Image<'static>, selected: bool, highlight: egui::Color32, hover: &str) -> egui::Response {
    let id = ui.next_auto_id();
    let t = animate(ui, id.with("highlight"), selected);
    // Unselected look for the button's current hover/press state (from last frame's response, as egui does).
    let visuals = ui.ctx().read_response(id).map_or(ui.visuals().widgets.inactive, |r| *ui.style().interact(&r));
    let text = ui.visuals().override_text_color.unwrap_or(visuals.text_color());
    let image = icon.clone().fit_to_original_size(1.0).tint(text.lerp_to_gamma(egui::Color32::WHITE, t));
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

impl App {
    // Where the camera is heading: the end of the running transition (or the current view), with the
    // requested projection.
    fn goal(&self) -> View {
        View { ortho: self.view.ortho, ..self.anim.as_ref().map_or(self.view, |a| a.to) }
    }

    // A button that moves the camera to `target`; highlighted while the goal is exactly that view.
    // Returns (active before the press, pressed by click or shortcut); a press animates to `target`.
    fn view_button(&mut self, ui: &mut egui::Ui, icon: &egui::Image<'static>, highlight: egui::Color32, hover: &str, target: View, shortcut: bool) -> (bool, bool) {
        let active = self.goal() == target;
        let pressed = icon_button(ui, icon, active, highlight, hover).clicked() || shortcut;
        (active, pressed)
    }

    fn animate_to(&mut self, to: View, now: f64) {
        self.anim = Some(Anim { from: self.view, to, start: now });
        self.view.ortho = to.ortho;
    }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        // Apply the newest model from the file watcher. A failed load (e.g. a half-written file) keeps the current
        // model; the write that completes it triggers another load. The camera stays where it is.
        if let Some(result) = self.reload.try_iter().last() {
            match result {
                Ok(mesh) => {
                    unsafe { upload(frame.gl().unwrap(), self.gl.vbo, &mesh.data) };
                    (self.tri_count, self.bounds, self.center, self.radius) = (mesh.tri_count, mesh.bounds, mesh.center, mesh.radius);
                }
                Err(e) => eprintln!("reload failed: {e}"),
            }
        }
        let now = ui.input(|i| i.time);
        // FPS counter: worst frame rate per FPS_WINDOW, updated once per window. Frames only happen on
        // demand, so an interval counts only if the previous frame was part of continuous rendering (it asked for an
        // immediate repaint, e.g. an animation, or a pointer button was held); idle gaps between frames don't count.
        if ui.ctx().requested_repaint_last_pass() || self.pointer_down {
            self.fps_worst_dt = self.fps_worst_dt.max(ui.input(|i| i.unstable_dt));
        }
        if now - self.fps_start >= FPS_WINDOW {
            self.fps = (self.fps_worst_dt > 0.0).then(|| 1.0 / self.fps_worst_dt);
            self.fps_worst_dt = 0.0;
            self.fps_start = now;
        } else if self.fps_worst_dt > 0.0 || self.fps.is_some() {
            // Wake up at the end of the window so the reading is published (or cleared) even if rendering stops.
            ui.ctx().request_repaint_after(std::time::Duration::from_secs_f64(self.fps_start + FPS_WINDOW - now));
        }
        self.pointer_down = ui.input(|i| i.pointer.any_down());
        // Keys 1-5 press the buttons in order (Reset, X, Y, Z, projection), unless a text field has focus.
        use egui::Key::*;
        let typing = ui.ctx().egui_wants_keyboard_input();
        let shortcut = ui.input(|i| [Num1, Num2, Num3, Num4, Num5].map(|k| !typing && i.key_pressed(k)));
        // Arrow keys orbit in the same directions as dragging the view: left/right yaw around world Z, up/down pitch
        // around the camera's right axis. A tap (released within HOLD_SECS) steps ARROW_STEP on key-up; steps are
        // added to the goal, so taps made during a transition accumulate instead of being lost. Holding longer
        // orbits continuously at ORBIT_SPEED until release, with no step on release. OS key repeat is ignored: the
        // press time is recorded once and repeats find it already set.
        let (mut tap, mut hold) = ([false; 4], [false; 4]);
        let mut wait: Option<f64> = None; // time until the earliest pending hold starts
        ui.input(|i| {
            for (j, k) in [ArrowLeft, ArrowRight, ArrowUp, ArrowDown].into_iter().enumerate() {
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
                    tap[j] = now - t0 < HOLD_SECS;
                    *start = None;
                } else if !i.key_down(k) {
                    *start = None; // release lost (e.g. focus change): drop it without a step
                } else if now - t0 >= HOLD_SECS {
                    hold[j] = true;
                } else {
                    wait = Some(wait.map_or(HOLD_SECS - (now - t0), |w| w.min(HOLD_SECS - (now - t0))));
                }
            }
        });
        let dir = |[left, right, up, down]: [bool; 4]| ((right as i32 - left as i32) as f32, (up as i32 - down as i32) as f32);
        let (yaw, pitch) = dir(tap);
        if yaw != 0.0 || pitch != 0.0 {
            let goal = self.goal();
            let rot = (Quat::from_rotation_z(-yaw * ARROW_STEP) * goal.rot * Quat::from_rotation_x(pitch * ARROW_STEP)).normalize();
            self.animate_to(View { rot, ..goal }, now);
        }
        if hold.contains(&true) {
            let (yaw, pitch) = dir(hold);
            let a = ORBIT_SPEED * ui.input(|i| i.stable_dt);
            self.anim = None; // the user takes over from wherever the transition is
            self.view.rot = (Quat::from_rotation_z(-yaw * a) * self.view.rot * Quat::from_rotation_x(pitch * a)).normalize();
            ui.ctx().request_repaint();
        } else if let Some(w) = wait {
            ui.ctx().request_repaint_after(std::time::Duration::from_secs_f64(w));
        }
        // Buttons float on a higher layer, so they draw and take input above the full-window 3D view.
        egui::Area::new("buttons".into()).fixed_pos(egui::pos2(8.0, 8.0)).show(ui.ctx(), |ui| {
            ui.horizontal(|ui| {
                // Like the axis buttons: pressing Reset while its view is active switches to the opposite side.
                let hover = if self.home_plus { "Reset view, positive axes towards camera (1)" } else { "Reset view, positive axes away from camera (1)" };
                let (active, pressed) = self.view_button(ui, &self.icons.home.clone(), HIGHLIGHT_GRAY, hover, home_view(self.home_plus), shortcut[0]);
                if pressed {
                    if active {
                        self.home_plus = !self.home_plus;
                    }
                    self.animate_to(home_view(self.home_plus), now);
                }

                // Each axis button shows the side it last set (+ first); pressing it while that view is active
                // switches to the opposite side.
                for i in 0..3 {
                    let icon = self.icons.axes[i][self.plus[i] as usize].clone();
                    let hover = format!("View from {}{} ({})", if self.plus[i] { "+" } else { "-" }, ["X", "Y", "Z"][i], i + 2);
                    // Switching sides fades the highlight between the + and - colors along with the camera.
                    let minus = animate(ui, egui::Id::new(("axis side", i)), !self.plus[i]);
                    let highlight = self.axis_colors[2 * i].lerp_to_gamma(self.axis_colors[2 * i + 1], minus);
                    let (active, pressed) = self.view_button(ui, &icon, highlight, &hover, axis_view(i, self.plus[i]), shortcut[i + 1]);
                    if pressed {
                        if active {
                            self.plus[i] = !self.plus[i];
                        }
                        self.animate_to(axis_view(i, self.plus[i]), now);
                    }
                }

                let (icon, hover) = if self.view.ortho { (&self.icons.ortho, "Orthographic (5)") } else { (&self.icons.perspective, "Perspective (5)") };
                if icon_button(ui, icon, false, HIGHLIGHT_GRAY, hover).clicked() || shortcut[4] {
                    self.view.ortho = !self.view.ortho;
                }

                let settings = egui::Id::new("settings");
                let settings_open = egui::Popup::is_id_open(ui.ctx(), settings);
                // While the panel is open, render continuously so its FPS reading measures real rendering speed
                // (and setting changes can be judged by it), not just on-demand frames.
                if settings_open {
                    ui.ctx().request_repaint();
                }
                let response = icon_button(ui, &self.icons.eye, settings_open, HIGHLIGHT_GRAY, "Display settings");
                egui::Popup::from_toggle_button_response(&response)
                    .id(settings)
                    .gap(8.0) // between the eye button's bottom and the panel
                    .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
                    .show(|ui| {
                        group(ui, "Objects", |g| {
                            for (label, value) in [("Axes", &mut self.show_axes), ("Mesh", &mut self.show_mesh), ("Dimensions", &mut self.show_dimensions)] {
                                g.row(label, |ui| {
                                    ui.add(egui::Checkbox::without_text(value));
                                });
                            }
                        });
                        group(ui, "Color", |g| {
                            g.row("Theme", |ui| {
                                use egui::ThemePreference::*;
                                let current = ui.ctx().options(|o| o.theme_preference);
                                let mut theme = current;
                                segmented(ui, &mut theme, [(System, "System"), (Dark, "Dark"), (Light, "Light")]);
                                if theme != current {
                                    ui.ctx().set_theme(theme);
                                }
                            });
                            g.row("Shadow", |ui| slider(ui, &mut self.shadow, 0.0..=1.0));
                            g.row("Lightness", |ui| slider(ui, &mut self.lightness, 0.0..=1.0));
                            g.row("Chroma", |ui| slider(ui, &mut self.chroma, 0.0..=0.37));
                        });
                        group(ui, "X-ray", |g| {
                            g.row("Opacity", |ui| slider(ui, &mut self.opacity, 0.0..=1.0));
                            g.row("Depth", |ui| slider(ui, &mut self.peels, 1..=64));
                        });
                        group(ui, "Rendering", |g| {
                            g.row("SSAA", |ui| segmented(ui, &mut self.ssaa, [(1, "Off"), (2, "2x"), (4, "4x")]));
                            g.row("FPS", |ui| {
                                ui.label(self.fps.map_or("idle".to_owned(), |f| format!("{f:.0}")));
                            });
                            g.row("Triangles", |ui| {
                                ui.label(thousands(self.tri_count as u64));
                            });
                        });
                    });
            });
        });
        {
            let rect = ui.max_rect();
            let response = ui.allocate_rect(rect, egui::Sense::drag());
            let aspect = rect.width() / rect.height();

            // Advance the animations; keep frames coming until they finish.
            if let Some(a) = &self.anim {
                let t = ((now - a.start) / ANIM_SECS).min(1.0) as f32;
                // Land exactly on the target (slerp at t = 1 may be off by an ulp), so view buttons compare equal.
                let ortho = self.view.ortho;
                self.view = View { ortho, ..if t >= 1.0 { a.to } else { a.from.lerp(a.to, smoothstep(t)) } };
                if t >= 1.0 {
                    self.anim = None;
                }
            }
            let step = (ui.input(|i| i.stable_dt) as f64 / ANIM_SECS) as f32;
            self.ortho_mix = if self.view.ortho { (self.ortho_mix + step).min(1.0) } else { (self.ortho_mix - step).max(0.0) };
            if self.anim.is_some() || self.ortho_mix != self.view.ortho as i32 as f32 {
                ui.ctx().request_repaint();
            }

            // Half of the visible height at the target; FOV applies to the narrower window side.
            let h = self.dist * (FOV / 2.0).tan() / aspect.min(1.0);
            let delta = response.drag_delta();
            let (scroll, pinch) = ui.input(|i| (i.smooth_scroll_delta.y, i.zoom_delta()));
            let zooming = response.hovered() && (scroll != 0.0 || pinch != 1.0);
            if response.dragged() || zooming {
                self.anim = None; // the user takes over from wherever the transition is
            }
            if response.dragged_by(egui::PointerButton::Primary) {
                // Turntable orbit: yaw around world Z, pitch around the camera's right axis.
                self.view.rot = Quat::from_rotation_z(-delta.x * 0.008) * self.view.rot * Quat::from_rotation_x(-delta.y * 0.008);
            } else if response.dragged_by(egui::PointerButton::Secondary) || response.dragged_by(egui::PointerButton::Middle) {
                self.view.offset -= self.view.rot * Vec3::new(delta.x, -delta.y, 0.0) * 2.0 * h / rect.height();
            }
            if zooming {
                self.dist *= (-scroll * 0.003).exp() / pinch;
            }

            // Projection blend as a dolly zoom: the field of view shrinks towards zero while the eye backs off
            // so the visible height at the target stays h; at (nearly) zero it becomes a true orthographic view.
            let (rot, target, dist) = (self.view.rot, self.center + self.view.offset, self.dist);
            let half_fov = (h / dist).atan() * (1.0 - smoothstep(self.ortho_mix));
            let (eye_dist, proj) = if half_fov < 1e-3 {
                let far = dist + self.radius * 10.0;
                (dist, opengl::orthographic(-h * aspect, h * aspect, -h, h, -far, far))
            } else {
                // Near/far planes stay at the same world positions as in the plain perspective view.
                let eye_dist = h / half_fov.tan();
                let back = eye_dist - dist;
                (eye_dist, opengl::perspective(2.0 * half_fov, aspect, back + dist * 0.01, back + dist + self.radius * 10.0))
            };
            let view = look_at_mat4(target + rot * Vec3::Z * eye_dist, target, rot * Vec3::Y);
            let mvp = proj * view;
            let light = rot * Vec3::new(0.3, 0.5, 1.0).normalize();
            // Direction colors share lightness and chroma and differ only in OKLCH hue, 60° apart
            // (order +X red, +Y green, +Z blue, -X cyan, -Y magenta, -Z yellow); passed to the shader as Oklab.
            let labs: Vec<f32> = [29.0, 149.0, 269.0, 209.0, 329.0, 89.0]
                .into_iter()
                .flat_map(|hue| {
                    let lab: Oklab = Oklch::new(self.lightness, self.chroma, hue).into_color();
                    [lab.l, lab.a, lab.b]
                })
                .collect();
            let (g, tri_count, peels) = (self.gl, self.tri_count, self.peels);
            let ssaa = self.ssaa;
            let (shadow, alpha) = (self.shadow, self.opacity);
            let (show_axes, show_mesh) = (self.show_axes, self.show_mesh);
            ui.painter().add(egui::PaintCallback {
                rect,
                callback: std::sync::Arc::new(egui_glow::CallbackFn::new(move |info, painter| unsafe {
                    let gl = painter.gl();
                    let vp = info.viewport_in_pixels();
                    // (Re)size offscreen targets to the supersampled canvas every frame (frames only happen on input).
                    // Supersampling factor for this frame, reduced if the targets would exceed the texture size limit.
                    let ss = (1..=ssaa).rev().find(|s| vp.width_px.max(vp.height_px) * s <= g.max_tex).unwrap_or(1);
                    let (w, h) = (vp.width_px * ss, vp.height_px * ss);
                    for (tex, internal, format, ty) in [
                        (g.layer, glow::RGBA8, glow::RGBA, glow::UNSIGNED_BYTE),
                        (g.accum, glow::RGBA8, glow::RGBA, glow::UNSIGNED_BYTE),
                        (g.depth[0], glow::DEPTH_COMPONENT32F, glow::DEPTH_COMPONENT, glow::FLOAT),
                        (g.depth[1], glow::DEPTH_COMPONENT32F, glow::DEPTH_COMPONENT, glow::FLOAT),
                    ] {
                        gl.bind_texture(glow::TEXTURE_2D, Some(tex));
                        gl.tex_image_2d(glow::TEXTURE_2D, 0, internal as i32, w, h, 0, format, ty, glow::PixelUnpackData::Slice(None));
                    }
                    gl.disable(glow::SCISSOR_TEST);
                    gl.enable(glow::DEPTH_CLAMP); // don't clip the "infinite" axes at the near/far planes
                    gl.viewport(0, 0, w, h);
                    // Layer -> accum compositing is a 1:1 copy at the supersampled size.
                    gl.use_program(Some(g.composite));
                    gl.uniform_1_i32(gl.get_uniform_location(g.composite, "u_scale").as_ref(), 1);
                    gl.uniform_2_i32(gl.get_uniform_location(g.composite, "u_origin").as_ref(), 0, 0);
                    gl.bind_framebuffer(glow::FRAMEBUFFER, Some(g.accum_fbo));
                    gl.clear_color(0.0, 0.0, 0.0, 0.0);
                    gl.clear(glow::COLOR_BUFFER_BIT);
                    gl.bind_vertex_array(Some(g.vao));
                    // Front-to-back depth peeling: pass i renders the nearest surface strictly behind layer i-1
                    // (whose depth is in depth[(i+1) % 2]), then composites it *under* the accumulated layers.
                    for i in 0..peels {
                        gl.bind_framebuffer(glow::FRAMEBUFFER, Some(g.layer_fbo));
                        gl.framebuffer_texture_2d(glow::FRAMEBUFFER, glow::DEPTH_ATTACHMENT, glow::TEXTURE_2D, Some(g.depth[i as usize % 2]), 0);
                        gl.clear(glow::COLOR_BUFFER_BIT | glow::DEPTH_BUFFER_BIT);
                        gl.disable(glow::BLEND);
                        gl.enable(glow::DEPTH_TEST);
                        gl.use_program(Some(g.scene));
                        gl.uniform_matrix_4_f32_slice(gl.get_uniform_location(g.scene, "u_mvp").as_ref(), false, &mvp.to_cols_array());
                        gl.uniform_3_f32_slice(gl.get_uniform_location(g.scene, "u_light").as_ref(), &light.to_array());
                        gl.uniform_3_f32_slice(gl.get_uniform_location(g.scene, "u_lab").as_ref(), &labs);
                        gl.uniform_1_f32(gl.get_uniform_location(g.scene, "u_shadow").as_ref(), shadow);
                        gl.uniform_1_f32(gl.get_uniform_location(g.scene, "u_alpha").as_ref(), alpha);
                        // Half the edge width in render-target pixels (each face draws its side of a shared edge); 0 = off.
                        let mesh = if show_mesh { MESH_WIDTH / 2.0 * ss as f32 } else { 0.0 };
                        gl.uniform_1_f32(gl.get_uniform_location(g.scene, "u_mesh").as_ref(), mesh);
                        gl.uniform_1_i32(gl.get_uniform_location(g.scene, "u_peel").as_ref(), (i > 0) as i32);
                        gl.bind_texture(glow::TEXTURE_2D, Some(g.depth[(i as usize + 1) % 2]));
                        gl.draw_arrays(glow::TRIANGLES, 0, tri_count * 3);
                        // Scale by the supersampling factor so the axes keep AXIS_WIDTH screen pixels after downsampling.
                        if show_axes {
                            gl.line_width((AXIS_WIDTH * ss as f32).min(g.max_line));
                            gl.draw_arrays(glow::LINES, tri_count * 3, 6);
                            gl.line_width(1.0);
                        }

                        gl.bind_framebuffer(glow::FRAMEBUFFER, Some(g.accum_fbo));
                        gl.disable(glow::DEPTH_TEST);
                        gl.enable(glow::BLEND);
                        gl.blend_func(glow::ONE_MINUS_DST_ALPHA, glow::ONE); // "under": acc += (1 - acc.a) * layer
                        gl.use_program(Some(g.composite));
                        gl.bind_texture(glow::TEXTURE_2D, Some(g.layer));
                        gl.draw_arrays(glow::TRIANGLES, 0, 3);
                    }
                    // Downsample (ss×ss box filter of premultiplied color) and composite with premultiplied
                    // "over" onto egui's framebuffer (the clear color: black in dark mode, white in light mode).
                    gl.bind_framebuffer(glow::FRAMEBUFFER, painter.intermediate_fbo());
                    gl.viewport(vp.left_px, vp.from_bottom_px, vp.width_px, vp.height_px);
                    gl.blend_func(glow::ONE, glow::ONE_MINUS_SRC_ALPHA);
                    gl.uniform_1_i32(gl.get_uniform_location(g.composite, "u_scale").as_ref(), ss);
                    gl.uniform_2_i32(gl.get_uniform_location(g.composite, "u_origin").as_ref(), vp.left_px, vp.from_bottom_px);
                    gl.bind_texture(glow::TEXTURE_2D, Some(g.accum));
                    gl.draw_arrays(glow::TRIANGLES, 0, 3);
                    gl.disable(glow::DEPTH_CLAMP);
                })),
            });
            // Min/max of the model along each axis: a dot on the axis line plus its coordinate, drawn over the 3D view.
            // Each label sits on the outer side of its dot along the axis on screen: the min label before the min dot
            // (towards -axis), the max label after the max dot (towards +axis).
            let to_screen = |p: Vec3| {
                let clip = mvp * p.extend(1.0);
                (clip.w > 0.0).then(|| rect.center() + egui::vec2(clip.x / clip.w * rect.width(), -clip.y / clip.w * rect.height()) / 2.0)
            };
            let font = egui::FontId::monospace(14.0);
            for i in (0..3).filter(|_| self.show_dimensions) {
                let color = self.axis_colors[2 * i];
                for (v, sign) in [(self.bounds[0][i], -1.0), (self.bounds[1][i], 1.0)] {
                    let p = Vec3::AXES[i] * v;
                    let Some(pos) = to_screen(p) else { continue };
                    ui.painter().circle_filled(pos, 4.0, color);
                    // Screen direction of the axis at the dot; falls back to up-right when it points at the viewer.
                    let dir = to_screen(p + Vec3::AXES[i] * self.radius * 0.01)
                        .map(|q| (q - pos) * sign)
                        .filter(|d| d.length() > 1e-3)
                        .map_or(egui::vec2(1.0, -1.0).normalized(), |d| d.normalized());
                    let galley = ui.painter().layout_no_wrap(format!("{v:.2}"), font.clone(), color);
                    let size = galley.size();
                    // Push the label's center out until its box clears the dot by 6px along dir.
                    let reach = 6.0 + (dir.x.abs() * size.x + dir.y.abs() * size.y) / 2.0;
                    ui.painter().galley(pos + dir * reach - size / 2.0, galley, color);
                }
            }
        }
    }

    // 3D view background: black in dark mode, white in light mode (visuals of the resolved theme).
    fn clear_color(&self, visuals: &egui::Visuals) -> [f32; 4] {
        if visuals.dark_mode { [0.0, 0.0, 0.0, 1.0] } else { [1.0, 1.0, 1.0, 1.0] }
    }
}

// Camera sits on axis i (positive or negative side) looking at the target; Z is up except for Z views, where Y is up.
fn axis_view(i: usize, plus: bool) -> View {
    let back = Vec3::AXES[i] * if plus { 1.0 } else { -1.0 };
    let up = if i == 2 { Vec3::Y } else { Vec3::Z };
    View { rot: Quat::from_mat3(&Mat3::from_cols(up.cross(back), up, back)), offset: Vec3::ZERO, ortho: true }
}

// Opaque axis direction colors (gamma-encoded sRGB) in the order +X -X +Y -Y +Z -Z: OKLCH lightness 0.6,
// chroma 0.1, with the face hues (opposite directions are 180° apart). Computed once at startup.
fn axis_colors() -> [[f32; 3]; 6] {
    [29.0, 209.0, 149.0, 329.0, 269.0, 89.0].map(|hue| {
        let c: Srgb = Oklch::new(0.6, 0.1, hue).into_color();
        [c.red, c.green, c.blue].map(|v| v.clamp(0.0, 1.0))
    })
}

// Default view (plus): tilted 45° above the XY plane and turned so the camera sits in the +X+Y quadrant
// (azimuth 45°): +X, +Y and +Z all point towards the viewer. The opposite view (!plus) looks from the mirrored
// direction, 45° below the XY plane in the -X-Y quadrant, so all positive axes point away; world Z stays up on
// screen. Perspective, centered on the model.
fn home_view(plus: bool) -> View {
    use std::f32::consts::FRAC_PI_4;
    let rot = if plus {
        Quat::from_rotation_z(3.0 * FRAC_PI_4) * Quat::from_rotation_x(FRAC_PI_4)
    } else {
        Quat::from_rotation_z(-FRAC_PI_4) * Quat::from_rotation_x(3.0 * FRAC_PI_4)
    };
    View { rot, offset: Vec3::ZERO, ortho: false }
}

// Settings panel in the "inset grouped" style: each group is a small heading above a rounded inset box whose
// rows are separated by lines. A row has the setting name on the left and its controls right-aligned. Every box
// has the same fixed width (the popup sizes to it), so there is no column measuring: controls are laid out right
// to left from the box's right edge, which is also why a row's controls must be added rightmost first.
const SETTINGS_WIDTH: f32 = 260.0; // content width of each group box
const SETTINGS_ROW_HEIGHT: f32 = 28.0;

struct Group<'a> {
    ui: &'a mut egui::Ui,
    first: bool,
}

impl Group<'_> {
    fn row(&mut self, label: &str, add_controls: impl FnOnce(&mut egui::Ui)) {
        if !std::mem::take(&mut self.first) {
            self.ui.separator();
        }
        let size = egui::vec2(SETTINGS_WIDTH, SETTINGS_ROW_HEIGHT);
        self.ui.allocate_ui_with_layout(size, egui::Layout::left_to_right(egui::Align::Center), |ui| {
            ui.set_min_size(size);
            ui.label(label);
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), add_controls);
        });
    }
}

fn group(ui: &mut egui::Ui, title: &str, add_rows: impl FnOnce(&mut Group)) {
    ui.add_space(6.0);
    ui.horizontal(|ui| {
        ui.add_space(4.0); // leading padding, insetting the heading towards the box's content
        ui.label(egui::RichText::new(title).weak());
    });
    ui.add_space(2.0);
    egui::Frame::new()
        .fill(ui.visuals().faint_bg_color)
        .corner_radius(8)
        .inner_margin(egui::Margin::symmetric(10, 2))
        .show(ui, |ui| {
            ui.set_width(SETTINGS_WIDTH);
            ui.spacing_mut().item_spacing.y = 0.0; // rows are spaced by their height and the separators' own spacing
            add_rows(&mut Group { ui, first: true });
        });
}

// Segmented control: toggle buttons 4px apart, exactly one selected; a click selects its value. Rows lay out
// controls right to left, placing the first button rightmost, so the buttons are added in reverse. Each segment is
// at least as wide as the sliders' number boxes (a DragValue's minimum width, interact_size.x).
fn segmented<T: PartialEq, const N: usize>(ui: &mut egui::Ui, value: &mut T, options: [(T, &str); N]) {
    ui.spacing_mut().item_spacing.x = 4.0; // gap between segments
    for (option, label) in options.into_iter().rev() {
        let button = egui::Button::selectable(*value == option, label).min_size(egui::vec2(ui.spacing().interact_size.x, 0.0));
        if ui.add(button).clicked() {
            *value = option;
        }
    }
}

// Slider and its number box for a right-to-left row: egui's Slider lays its value box out in the parent's
// direction (it would land left of the rail), so the box is a separate DragValue added first (rightmost) and the
// rail is a Slider without its value. Floats show 2 decimals; dragging the box sweeps the range in ~200 px.
fn slider<N: egui::emath::Numeric>(ui: &mut egui::Ui, value: &mut N, range: std::ops::RangeInclusive<N>) {
    let decimals = if N::INTEGRAL { 0 } else { 2 };
    let speed = (range.end().to_f64() - range.start().to_f64()) / 200.0;
    ui.add(egui::DragValue::new(value).range(range.clone()).speed(speed).fixed_decimals(decimals));
    ui.add(egui::Slider::new(value, range).show_value(false));
}

// Integer with comma thousands separators, e.g. 1234567 -> "1,234,567".
fn thousands(n: u64) -> String {
    let digits = n.to_string();
    let mut out = String::new();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    out
}

// A loaded model: flat-shaded vertex buffer (position, normal, color per vertex; 3 floats each) with the
// axis lines appended after the triangles, plus the framing derived from it.
struct Mesh {
    data: Vec<f32>,
    tri_count: i32,
    bounds: [Vec3; 2], // model min/max (without the origin)
    center: Vec3,
    radius: f32,
}

// Errors instead of panics: the file may be read while it is still being written.
fn load(path: &std::path::Path) -> Result<Mesh, String> {
    let mut xml = String::new();
    zip::ZipArchive::new(std::fs::File::open(path).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?
        .by_name("3D/3dmodel.model")
        .map_err(|e| e.to_string())?
        .read_to_string(&mut xml)
        .map_err(|e| e.to_string())?;
    let doc = roxmltree::Document::parse(&xml).map_err(|e| e.to_string())?;
    let mut data: Vec<f32> = Vec::new();
    let (mut lo, mut hi) = (Vec3::INFINITY, Vec3::NEG_INFINITY);
    for mesh in doc.descendants().filter(|n| n.has_tag_name("mesh")) {
        let verts = mesh
            .descendants()
            .filter(|n| n.has_tag_name("vertex"))
            .map(|n| {
                let mut v = [0.0; 3];
                for (v, a) in v.iter_mut().zip(["x", "y", "z"]) {
                    *v = n.attribute(a).and_then(|s| s.parse().ok()).ok_or("bad vertex")?;
                }
                Ok(Vec3::from_array(v))
            })
            .collect::<Result<Vec<Vec3>, String>>()?;
        for n in mesh.descendants().filter(|n| n.has_tag_name("triangle")) {
            let mut tri = [Vec3::ZERO; 3];
            for (p, a) in tri.iter_mut().zip(["v1", "v2", "v3"]) {
                *p = n.attribute(a).and_then(|s| s.parse::<usize>().ok()).and_then(|i| verts.get(i)).copied().ok_or("bad triangle")?;
            }
            let [a, b, c] = tri;
            let normal = (b - a).cross(c - a).normalize_or_zero();
            for p in [a, b, c] {
                (lo, hi) = (lo.min(p), hi.max(p));
                data.extend(p.to_array().into_iter().chain(normal.to_array()).chain([0.0; 3]));
            }
        }
    }
    let tri_count = (data.len() / 27) as i32;
    // Camera framing covers the model and the origin.
    let (center, radius) = ((lo.min(Vec3::ZERO) + hi.max(Vec3::ZERO)) / 2.0, (hi.max(Vec3::ZERO) - lo.min(Vec3::ZERO)).length() / 2.0);
    // Effectively infinite axis lines through the origin; zero normal marks them unlit.
    let axis_colors = axis_colors();
    for i in 0..3 {
        for end in [-1e4, 1e4] {
            data.extend((Vec3::AXES[i] * radius * end).to_array().into_iter().chain([0.0; 3]).chain(axis_colors[2 * i]));
        }
    }
    Ok(Mesh { data, tri_count, bounds: [lo, hi], center, radius })
}

unsafe fn upload(gl: &glow::Context, vbo: glow::Buffer, data: &[f32]) {
    unsafe {
        gl.bind_buffer(glow::ARRAY_BUFFER, Some(vbo));
        gl.buffer_data_u8_slice(glow::ARRAY_BUFFER, &data.iter().flat_map(|f| f.to_ne_bytes()).collect::<Vec<u8>>(), glow::STATIC_DRAW);
    }
}

fn main() {
    let path = std::path::PathBuf::from(std::env::args().nth(1).unwrap_or("model.3mf".into()));
    let mesh = load(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let Mesh { tri_count, bounds, center, radius, .. } = mesh;
    let axis_colors = axis_colors();
    // Watch the directory rather than the file: saving often writes a temp file and renames it over the
    // original, which would end a watch on the file itself.
    let dir = std::fs::canonicalize(path.parent().filter(|d| !d.as_os_str().is_empty()).unwrap_or(".".as_ref())).unwrap();
    let file = dir.join(path.file_name().unwrap());

    eframe::run_native(
        "3MF viewer",
        eframe::NativeOptions::default(),
        Box::new(move |cc| unsafe {
            // Monospaced text everywhere in the UI.
            cc.egui_ctx.all_styles_mut(|s| s.override_text_style = Some(egui::TextStyle::Monospace));
            let gl = cc.gl.as_ref().unwrap();
            let compile = |vertex: &str, fragment: &str| {
                let program = gl.create_program().unwrap();
                for (kind, src) in [(glow::VERTEX_SHADER, vertex), (glow::FRAGMENT_SHADER, fragment)] {
                    let shader = gl.create_shader(kind).unwrap();
                    gl.shader_source(shader, &format!("#version 330 core\n{src}"));
                    gl.compile_shader(shader);
                    assert!(gl.get_shader_compile_status(shader), "{}", gl.get_shader_info_log(shader));
                    gl.attach_shader(program, shader);
                }
                gl.link_program(program);
                assert!(gl.get_program_link_status(program), "{}", gl.get_program_info_log(program));
                program
            };
            let scene = compile(
                "layout(location=0) in vec3 p; layout(location=1) in vec3 n; layout(location=2) in vec3 c;
                    uniform mat4 u_mvp; out vec3 v_n; out vec3 v_c; out vec3 v_bary;
                    void main() {
                        gl_Position = u_mvp * vec4(p, 1.0); v_n = n; v_c = c;
                        // Barycentric coordinates for the wireframe: triangles are unindexed, so the corner is the vertex index mod 3.
                        v_bary = vec3(equal(ivec3(gl_VertexID % 3), ivec3(0, 1, 2)));
                    }",
                // Peeling: discard everything at or in front of the previous layer's depth.
                // Model faces: blend the direction colors in Oklab by the squared normal components (they sum to 1),
                // shade by scaling the Oklab color, then convert Oklab -> linear sRGB -> sRGB, premultiplied by u_alpha.
                // Zero normal = opaque unlit axis line. Mesh: fragments within u_mesh pixels of a triangle edge
                // (distance from the barycentric coordinates' screen-space gradient) blend to opaque white, antialiased.
                "in vec3 v_n; in vec3 v_c; in vec3 v_bary; uniform vec3 u_light; uniform vec3 u_lab[6]; uniform float u_shadow;
                    uniform float u_alpha; uniform float u_mesh; uniform bool u_peel; uniform sampler2D u_prev; out vec4 color;
                    void main() {
                        vec3 edge_px = v_bary / fwidth(v_bary); // before any discard/return: derivatives need uniform control flow
                        if (u_peel && gl_FragCoord.z <= texelFetch(u_prev, ivec2(gl_FragCoord.xy), 0).r) discard;
                        gl_FragDepth = gl_FragCoord.z; // store exactly the value compared above (the fixed-function depth may differ)
                        if (length(v_n) == 0.0) { color = vec4(v_c, 1.0); return; }
                        vec3 n = normalize(v_n), w = n * n;
                        vec3 lab = w.x * (n.x > 0.0 ? u_lab[0] : u_lab[3]) + w.y * (n.y > 0.0 ? u_lab[1] : u_lab[4]) + w.z * (n.z > 0.0 ? u_lab[2] : u_lab[5]);
                        lab *= mix(1.0, abs(dot(n, u_light)), u_shadow); // u_shadow = 0 shows the unshaded colors
                        vec3 lms = mat3(1.0, 1.0, 1.0, 0.3963377774, -0.1055613458, -0.0894841775, 0.2158037573, -0.0638541728, -1.2914855480) * lab;
                        vec3 rgb = mat3(4.0767416621, -1.2684380046, -0.0041960863, -3.3077115913, 2.6097574011, -0.7034186147, 0.2309699292, -0.3413193965, 1.7076147010) * (lms * lms * lms);
                        rgb = clamp(rgb, 0.0, 1.0);
                        color = vec4(mix(rgb * 12.92, 1.055 * pow(rgb, vec3(1.0 / 2.4)) - 0.055, step(0.0031308, rgb)) * u_alpha, u_alpha);
                        if (u_mesh > 0.0) color = mix(color, vec4(1.0), clamp(u_mesh + 0.5 - min(edge_px.x, min(edge_px.y, edge_px.z)), 0.0, 1.0));
                    }",
            );
            // Full-screen triangle; each output pixel averages the u_scale×u_scale texel block it covers
            // (u_scale = 1 is a 1:1 copy). u_origin is the viewport's lower-left corner in window pixels.
            let composite = compile(
                "void main() { gl_Position = vec4(vec2(gl_VertexID & 1, gl_VertexID >> 1) * 4.0 - 1.0, 0.0, 1.0); }",
                "uniform sampler2D u_tex; uniform int u_scale; uniform ivec2 u_origin; out vec4 color;
                    void main() {
                        ivec2 base = (ivec2(gl_FragCoord.xy) - u_origin) * u_scale;
                        vec4 sum = vec4(0.0);
                        for (int y = 0; y < u_scale; y++)
                            for (int x = 0; x < u_scale; x++) sum += texelFetch(u_tex, base + ivec2(x, y), 0);
                        color = sum / float(u_scale * u_scale);
                    }",
            );
            let vao = gl.create_vertex_array().unwrap();
            gl.bind_vertex_array(Some(vao));
            let vbo = gl.create_buffer().unwrap();
            upload(gl, vbo, &mesh.data);
            for i in 0..3 {
                gl.enable_vertex_attrib_array(i);
                gl.vertex_attrib_pointer_f32(i, 3, glow::FLOAT, false, 36, i as i32 * 12);
            }
            gl.bind_vertex_array(None);
            let [layer, accum, depth0, depth1] = [(); 4].map(|_| {
                let tex = gl.create_texture().unwrap();
                gl.bind_texture(glow::TEXTURE_2D, Some(tex));
                gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_MIN_FILTER, glow::NEAREST as i32); // no mipmaps
                tex
            });
            let [layer_fbo, accum_fbo] = [layer, accum].map(|tex| {
                let fbo = gl.create_framebuffer().unwrap();
                gl.bind_framebuffer(glow::FRAMEBUFFER, Some(fbo));
                gl.framebuffer_texture_2d(glow::FRAMEBUFFER, glow::COLOR_ATTACHMENT0, glow::TEXTURE_2D, Some(tex), 0);
                fbo
            });
            gl.bind_framebuffer(glow::FRAMEBUFFER, None);
            let max_tex = gl.get_parameter_i32(glow::MAX_TEXTURE_SIZE);
            let mut line_range = [1.0f32; 2];
            gl.get_parameter_f32_slice(glow::ALIASED_LINE_WIDTH_RANGE, &mut line_range);
            let gl = Gl { scene, composite, vao, layer_fbo, accum_fbo, layer, accum, depth: [depth0, depth1], vbo, max_tex, max_line: line_range[1] };
            egui_extras::install_image_loaders(&cc.egui_ctx);
            // Live reload: the debouncer coalesces bursts of events (a save is several writes) and calls back on its
            // own thread, which parses the file there and hands the result to the UI thread. eframe only paints on
            // demand, so it then requests a repaint: that wakes the event loop, and App::ui picks up the new mesh.
            let (tx, reload) = std::sync::mpsc::channel();
            let ctx = cc.egui_ctx.clone();
            let mut watcher = new_debouncer(std::time::Duration::from_millis(200), move |res: DebounceEventResult| {
                let changed = match res {
                    Ok(DebouncedEventBatch::Events(events)) => events.iter().any(|e| e.path == file),
                    Ok(_) => true, // Rescan (events were lost) or a future variant: reload to be safe
                    Err(e) => {
                        eprintln!("watch error: {e}");
                        false
                    }
                };
                if changed && tx.send(load(&file)).is_ok() {
                    ctx.request_repaint();
                }
            })
            .unwrap();
            watcher.watcher().watch(&dir, RecursiveMode::NonRecursive).unwrap();
            let dist = radius / (FOV / 2.0).tan() * 1.1; // frames the model and origin
            Ok(Box::new(App { gl, tri_count, center, radius, bounds, _watcher: watcher, reload, view: home_view(true), dist, anim: None, ortho_mix: 0.0, icons: Icons::new(), axis_colors: axis_colors.map(|c| {
                let [r, g, b] = c.map(|v| (v * 255.0).round() as u8);
                egui::Color32::from_rgb(r, g, b)
            }), plus: [true; 3], home_plus: true, lightness: 0.7, shadow: 0.7, chroma: 0.15, opacity: 0.65, show_axes: true, show_mesh: false, show_dimensions: false, peels: 4, fps: None, fps_start: 0.0, fps_worst_dt: 0.0, pointer_down: false, arrow_start: [None; 4], ssaa: 2 }))
        }),
    )
    .unwrap();
}
