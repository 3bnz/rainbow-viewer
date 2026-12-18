#[cfg(not(target_arch = "wasm32"))]
mod gestures;
mod gizmo;
#[cfg(not(target_arch = "wasm32"))]
mod native;
mod render;
mod settings;
#[cfg(target_arch = "wasm32")]
mod web;

use eframe::{egui, egui_wgpu};
use glam::{
    Quat, Vec2, Vec3,
    camera::rh::{proj::directx, view::look_at_mat4},
};
#[cfg(not(target_arch = "wasm32"))]
use native::{Platform, report};
use palette::{IntoColor, Oklab, Oklch, Srgb};
use render::Renderer;
use settings::Configuration;
use std::io::Read;
use std::sync::OnceLock;
#[cfg(target_arch = "wasm32")]
use web::{Platform, report};

const FOV: f32 = 0.5; // vertical field of view in radians; ortho uses the same visible height at the target
const ANIM_SECS: f64 = 0.4; // duration of button-triggered camera transitions
const ARROW_STEP: f32 = std::f32::consts::PI / 12.0; // 15°: orbit per arrow key tap
const HOLD_SECS: f64 = 0.25; // an arrow key held at least this long orbits continuously instead of stepping
const ORBIT_SPEED: f32 = std::f32::consts::FRAC_PI_2; // 90°/s: continuous orbit while an arrow key is held
// An axis line pointing (nearly) straight at the camera degenerates to a dot or a stub, so it fades out: hidden
// within AXIS_HIDE_DEG of the view direction, fading in up to AXIS_SHOW_DEG, fully visible beyond.
const AXIS_HIDE_DEG: f32 = 5.0;
const AXIS_SHOW_DEG: f32 = 10.0;
// Length of each half-axis from the origin to where it has faded to transparent, in model radii (half the diagonal
// of the box spanning the model and the origin, so the model's extent along any axis is at most 2).
const AXIS_LENGTH: f32 = 3.0;
const ORBIT_PER_POINT: f32 = 0.008; // radians of orbit per point of drag or trackpad scroll
// Browsers report larger trackpad scroll deltas than winit gets from the compositor for the same finger travel (they
// apply their own scroll scaling and acceleration on top), so trackpad orbit is scaled down there to feel the same.
const TRACKPAD_ORBIT_SCALE: f32 = if cfg!(target_arch = "wasm32") {
    0.5
} else {
    1.0
};
// Camera motion physics (see Motion). Everything integrates in closed form over the real elapsed time, not frame
// counts, so coasting distance and settle time are the same at any (or an uneven) frame rate.
const MOMENTUM_DECAY: f32 = 4.0; // 1/s: coasting angular velocity scales by exp(-MOMENTUM_DECAY * seconds)
const MOMENTUM_SMOOTH: f32 = 0.05; // s: time constant of the low-pass filter on the measured input velocity
const MOMENTUM_STALE: f64 = 0.08; // s: input resting this long before release means no momentum
const MOMENTUM_MIN: f32 = 0.15; // rad/s: coasting slower than this stops
const SPRING_K: f32 = 15.0; // 1/s: natural frequency of the springs to a view and to the projection
// Damping ratio of the springs to a view: below 1 they overshoot once a little and settle back. Overshoot is
// exp(-pi zeta / sqrt(1 - zeta^2)): 0.75 gives about 3%, settling in about 0.5 s.
const VIEW_DAMPING: f32 = 0.75;
// Highlight of the Reset and display-settings buttons: neutral gray at the axis colors' OKLCH lightness 0.6.
const HIGHLIGHT_GRAY: egui::Color32 = egui::Color32::from_gray(128);

// Where the camera is and what it looks at (the projection is separate: Camera::ortho). All fields are plain
// floats that add, subtract and scale component-wise, so the same struct also serves as a velocity (per second)
// and as a difference between views, and every animation (springs, coasting, catching, direct input) treats all
// of them alike.
// The orientation is a turntable: yaw around world Z, then pitch around the camera's right axis (0 = looking
// straight down, pi/2 = level, pi = straight up). There is no roll, so world Z always stays vertical on screen
// (upside down when pitched past the pole); every preset view is exactly such a pair. Both angles are kept wrapped
// to (-pi, pi].
#[derive(Clone, Copy, PartialEq, Default)]
struct View {
    yaw: f32,
    pitch: f32,
    pan: Vec2, // target offset from the model center in the camera's screen plane (right, up), world units
    zoom: f32, // ln of the distance from the target to the eye (of the perspective view)
}

impl std::ops::Add for View {
    type Output = View;
    fn add(self, o: View) -> View {
        View {
            yaw: self.yaw + o.yaw,
            pitch: self.pitch + o.pitch,
            pan: self.pan + o.pan,
            zoom: self.zoom + o.zoom,
        }
    }
}

impl std::ops::Sub for View {
    type Output = View;
    fn sub(self, o: View) -> View {
        self + o * -1.0
    }
}

impl std::ops::Mul<f32> for View {
    type Output = View;
    fn mul(self, s: f32) -> View {
        View {
            yaw: self.yaw * s,
            pitch: self.pitch * s,
            pan: self.pan * s,
            zoom: self.zoom * s,
        }
    }
}

impl View {
    // Camera space (x right, y up, z back) to world.
    fn rot(&self) -> Quat {
        Quat::from_rotation_z(self.yaw) * Quat::from_rotation_x(self.pitch)
    }

    fn dist(&self) -> f32 {
        self.zoom.exp()
    }

    // The point the camera looks at and orbits around, for a model centered at `center`.
    fn target(&self, center: Vec3) -> Vec3 {
        center + self.rot() * self.pan.extend(0.0)
    }

    // The same view with the angles wrapped to (-pi, pi]; applied after every change of the angles.
    fn wrapped(self) -> View {
        View {
            yaw: wrap_angle(self.yaw),
            pitch: wrap_angle(self.pitch),
            ..self
        }
    }

    // self - to, with the angle differences wrapped: the shortest way round.
    fn delta(self, to: View) -> View {
        (self - to).wrapped()
    }

    // One norm over all fields, for thresholds. Pan is divided by `scale` (the model size) to make it unitless.
    fn size(&self, scale: f32) -> f32 {
        let p = self.pan / scale.max(1e-6);
        (self.yaw.powi(2) + self.pitch.powi(2) + p.length_squared() + self.zoom.powi(2)).sqrt()
    }

    // One step over dt of the damped spring towards `to`, from this view moving at `vel`; returns the new view
    // and velocity. Every field springs separately, the angles the shortest way round.
    fn interpolate(self, vel: View, to: View, dt: f32) -> (View, View) {
        let (x, v) = spring_step(self.delta(to), vel, VIEW_DAMPING, dt);
        ((to + x).wrapped(), v)
    }

    // Coasting over dt at `vel` with exponential decay: the view moves by vel * (1 - e^(-c dt)) / c.
    fn coast(self, vel: View, dt: f32) -> (View, View) {
        let decay = (-MOMENTUM_DECAY * dt).exp();
        (
            (self + vel * ((1.0 - decay) / MOMENTUM_DECAY)).wrapped(),
            vel * decay,
        )
    }
}

// Angle wrapped to (-pi, pi], so springs take the shortest way round and the angles don't grow without bound.
fn wrap_angle(a: f32) -> f32 {
    use std::f32::consts::{PI, TAU};
    // Angles already in range are returned untouched: the arithmetic below rounds, and views compare exactly.
    if a > -PI && a <= PI {
        return a;
    }
    let w = (a + PI).rem_euclid(TAU) - PI;
    if w <= -PI { w + TAU } else { w }
}

// Who moves the camera. Camera::velocity is shared by all of them.
#[derive(Clone, Copy, PartialEq)]
enum Motion {
    Free,         // coasting on the velocity with exponential decay (at rest when it is zero)
    Held(Input),  // the user moves the view directly; the velocity follows the measured input rate
    Spring(View), // damped spring to a view, starting from the current velocity
}

#[derive(Clone, Copy, PartialEq)]
enum Input {
    Drag,
    Scroll,
    Keys,
    Pan,
}

// Exact step over dt of a damped spring x'' = -k^2 x - 2 zeta k x' (k = SPRING_K) towards 0, from position x and
// velocity v. Closed form, so the motion is the same at any frame rate.
fn spring_step<T>(x: T, v: T, zeta: f32, dt: f32) -> (T, T)
where
    T: Copy
        + std::ops::Add<Output = T>
        + std::ops::Sub<Output = T>
        + std::ops::Mul<f32, Output = T>,
{
    let k = SPRING_K;
    let e = (-zeta * k * dt).exp();
    if zeta >= 1.0 {
        // Critically damped: x(t) = (x0 + (v0 + k x0) t) e^(-kt). (Overdamping is not used.)
        let c = v + x * k;
        return ((x + c * dt) * e, (v - c * (k * dt)) * e);
    }
    // Underdamped: oscillates at wd = k sqrt(1 - zeta^2) inside the envelope e^(-zeta k t).
    let wd = k * (1.0 - zeta * zeta).sqrt();
    let (sin, cos) = (wd * dt).sin_cos();
    let x1 = (x * cos + (v + x * (zeta * k)) * (sin / wd)) * e;
    let v1 = (v * cos - (x * (k * k) + v * (zeta * k)) * (sin / wd)) * e;
    (x1, v1)
}

// Average frame rate: the frame loop pushes every frame's dt and once per second of accumulated frame time
// update() returns the average over that second (frames / elapsed time).
#[derive(Default)]
struct Fps {
    elapsed: f32, // frame time accumulated in the current second
    frames: u32,  // frames counted in the current second
}

impl Fps {
    fn update(&mut self, dt: f32) -> Option<f32> {
        self.elapsed += dt;
        self.frames += 1;
        (self.elapsed >= 1.0).then(|| {
            let fps = self.frames as f32 / self.elapsed;
            *self = Self::default();
            fps
        })
    }
}

fn smoothstep(t: f32) -> f32 {
    t * t * (3.0 - 2.0 * t)
}

// The live camera: eye = view.target(center) + view.rot() * z * view.dist(). `current` is what is shown now and
// `velocity` how fast each of its fields changes, shared by all motions so handing over between inputs, coasting
// and springs never makes the speed jump.
struct Camera {
    current: View,
    velocity: View,
    motion: Motion,
    // Requested projection. The drawn blend ortho_mix (0 = perspective .. 1 = orthographic, clamped to that range
    // when drawn) springs to it on its own, whatever the motion, so toggling the projection neither interrupts a
    // drag nor freezes half way when a drag starts.
    ortho: bool,
    ortho_mix: f32,
    ortho_vel: f32,   // rate of ortho_mix, per second
    last_frame: f64,  // time of the previous frame, for integrating the motion
    animating: bool, // the previous frame was part of continuous motion (it asked for the next frame)
    input_rate: View, // smoothed rate of the drag or trackpad scroll in progress
    last_input: f64, // time of the last movement by drag or trackpad
}

impl Camera {
    fn new(view: View, ortho: bool) -> Self {
        Camera {
            current: view,
            velocity: View::default(),
            motion: Motion::Free,
            ortho,
            ortho_mix: ortho as i32 as f32,
            ortho_vel: 0.0,
            last_frame: 0.0,
            animating: false,
            input_rate: View::default(),
            last_input: f64::NEG_INFINITY,
        }
    }

    // Where the camera is heading: the end of the running transition, or the current view.
    fn goal(&self) -> View {
        match self.motion {
            Motion::Spring(to) => to,
            _ => self.current,
        }
    }

    // Whether the camera is heading to `view` with projection `ortho`, e.g. to highlight a view button.
    fn heading_to(&self, view: View, ortho: bool) -> bool {
        self.goal() == view && self.ortho == ortho
    }

    // Spring to a view from the current motion; the velocity carries over, so a coasting view curves into the
    // target.
    fn animate_to(&mut self, to: View, ortho: bool, now: f64) {
        if matches!(self.motion, Motion::Held(_)) && now - self.last_input > MOMENTUM_STALE {
            self.velocity = View::default(); // the held input had come to rest
        }
        self.motion = Motion::Spring(to);
        self.ortho = ortho;
    }

    // A step made directly by the user. The velocity comes from the real time between movements, low-pass
    // filtered with a time-based factor; after a pause the old velocity is stale, so it restarts from rest.
    fn move_by(&mut self, input: Input, d: View, now: f64) {
        self.current = (self.current + d).wrapped();
        let dt = (now - self.last_input) as f32;
        if dt > MOMENTUM_STALE as f32 {
            self.input_rate = View::default();
        } else if dt > 0.0 {
            let a = 1.0 - (-dt / MOMENTUM_SMOOTH).exp();
            self.input_rate = self.input_rate + (d * (1.0 / dt) - self.input_rate) * a;
        }
        self.last_input = now;
        self.velocity = self.input_rate;
        self.motion = Motion::Held(input);
    }

    // Shift the view without changing its motion, e.g. zoom: a running spring's target moves along.
    fn nudge(&mut self, d: View) {
        self.current = (self.current + d).wrapped();
        if let Motion::Spring(to) = &mut self.motion {
            *to = (*to + d).wrapped();
        }
    }

    // Catch the moving view, like grabbing a spinning globe: instead of stopping dead it springs to rest a little
    // ahead, at the view the current velocity would reach in 1/SPRING_K seconds. With critical damping that is a
    // smooth exponential brake (x = -v/k makes the spring's linear term vanish); the underdamping adds a small
    // settle. Springs to a view are caught the same way.
    fn catch(&mut self) {
        if matches!(self.motion, Motion::Spring(_)) || self.velocity != View::default() {
            self.motion =
                Motion::Spring((self.current + self.velocity * (1.0 / SPRING_K)).wrapped());
        }
    }

    // The user lets go: coast on the current velocity, unless the input had come to rest before release.
    fn release(&mut self, input: Input, now: f64) {
        if self.motion == Motion::Held(input) {
            self.motion = Motion::Free;
            if now - self.last_input > MOMENTUM_STALE {
                self.velocity = View::default();
            }
        }
    }

    // Advance the motion to time `now`. `scale` is the model size, for the pan's tolerances.
    // Returns whether the camera is still moving and needs another frame.
    fn advance(&mut self, now: f64, scale: f32) -> bool {
        // Integrate over the real time since the previous frame. Only time spent in continuous motion counts:
        // starting from rest (frames are on demand, so the previous frame may be seconds old) the first step is
        // zero, or a spring would finish in one frame.
        let dt = if self.animating {
            (now - self.last_frame) as f32
        } else {
            0.0
        };
        self.last_frame = now;
        let rest = View::default();
        match self.motion {
            Motion::Spring(to) => {
                let (view, vel) = self.current.interpolate(self.velocity, to, dt);
                if view.delta(to).size(scale) < 1e-4 && vel.size(scale) < 1e-3 {
                    // Land exactly on the target, so view buttons compare equal.
                    (self.current, self.velocity, self.motion) = (to, rest, Motion::Free);
                } else {
                    (self.current, self.velocity) = (view, vel);
                }
            }
            Motion::Free => {
                let (view, vel) = self.current.coast(self.velocity, dt);
                self.current = view;
                self.velocity = if vel.size(scale) < MOMENTUM_MIN {
                    rest
                } else {
                    vel
                };
            }
            Motion::Held(_) => {}
        }
        // The projection springs to its goal whatever the motion.
        let goal = self.ortho as i32 as f32;
        let (x, w) = spring_step(self.ortho_mix - goal, self.ortho_vel, VIEW_DAMPING, dt);
        (self.ortho_mix, self.ortho_vel) = if x.abs() < 1e-4 && w.abs() < 1e-3 {
            (goal, 0.0)
        } else {
            (goal + x, w)
        };
        self.animating = matches!(self.motion, Motion::Spring(_) | Motion::Held(Input::Keys))
            || (self.motion == Motion::Free && self.velocity != rest)
            || self.ortho_mix != goal;
        self.animating
    }
}

struct App {
    model: Model,
    camera: Camera,
    home_plus: bool, // side the Reset button last set: true = positive axes towards the camera
    config: Configuration,
    fps_counter: Fps,
    fps: Option<f32>, // last average frame rate published by fps_counter; None until the first second has passed
    arrow_start: [Option<f64>; 4], // when each arrow key (left, right, up, down) went down; None = not held
    trackpad_scroll: bool, // the latest scroll came from a trackpad (pixel deltas): orbit instead of zoom
    touch_gesture: bool, // a two-finger touchscreen gesture began and not every finger has lifted since
}

// App state that is set up once at startup and never changes afterwards. It lives in a static OnceLock, which is set
// exactly once and then only hands out shared references, so it can be neither modified nor replaced. Being static,
// it is never dropped, so the file watcher stays alive for the whole process.
struct Fixed {
    platform: Platform, // model reloads and trackpad gestures, see native.rs / web.rs
    icons: Icons,
    axis_colors: [egui::Color32; 6], // +X -X +Y -Y +Z -Z, see axis_colors()
    msaa_supported: bool, // per-sample shading is available (not on the GL fallback), so MSAA can be offered
}

static FIXED: OnceLock<Fixed> = OnceLock::new();

fn fixed() -> &'static Fixed {
    FIXED.get().expect("FIXED not initialized")
}

// Button icons, built once; egui caches each rasterized SVG as a texture per URI and size.
struct Icons {
    home: egui::Image<'static>,
    ortho: egui::Image<'static>,
    perspective: egui::Image<'static>,
    eye: egui::Image<'static>,            // display settings
    axes: [[egui::Image<'static>; 2]; 3], // [axis][plus as usize]
}

impl Icons {
    fn new() -> Self {
        // The assets stroke with currentColor, which resvg renders black; draw them white so the button tint
        // (image_tint_follows_text_color) gives them the text color.
        fn load(name: &str, svg: &str) -> egui::Image<'static> {
            egui::Image::from_bytes(
                format!("bytes://{name}.svg"),
                svg.replace("currentColor", "white").into_bytes(),
            )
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
    ui.ctx()
        .animate_bool_with_time_and_easing(id, value, ANIM_SECS as f32, smoothstep)
}

// Icon button. The button is exactly the SVG's own size (rasterized at that size × pixels_per_point); the SVGs
// include their padding, so the button adds none. The SVGs are drawn white: unselected, the icon is tinted
// with the widget text color on the normal fill; selected, it is pure white on the highlight color. Selection
// fades between the two like a camera transition.
fn icon_button(
    ui: &mut egui::Ui,
    icon: &egui::Image<'static>,
    selected: bool,
    highlight: egui::Color32,
    hover: &str,
) -> egui::Response {
    let id = ui.next_auto_id();
    let t = animate(ui, id.with("highlight"), selected);
    // Unselected look for the button's current hover/press state (from last frame's response, as egui does).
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
        .tint(text.lerp_to_gamma(egui::Color32::WHITE, t));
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
        // Apply the newest model from the file watcher (or a file dropped on the web page). A failed load (e.g. a
        // half-written file) keeps the current model; the write that completes it triggers another load. The
        // camera stays where it is.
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
        if let Some(fps) = self.fps_counter.update(ui.input(|i| i.unstable_dt)) {
            self.fps = Some(fps);
        }
        // Keys 1, 2, 3 click the gizmo's positive X, Y, Z spheres and 4, 5 press the buttons (Reset, projection),
        // unless a text field has focus.
        use egui::Key::*;
        let typing = ui.ctx().egui_wants_keyboard_input();
        let shortcut = ui.input(|i| [Num4, Num5].map(|k| !typing && i.key_pressed(k)));
        let axis_key = ui.input(|i| [Num1, Num2, Num3].map(|k| !typing && i.key_pressed(k)));
        // Arrow keys orbit in the same directions as dragging the view: left/right yaw around world Z, up/down pitch
        // around the camera's right axis. A tap (released within HOLD_SECS) steps ARROW_STEP on key-up; steps are
        // added to the goal, so taps made during a transition accumulate instead of being lost. Holding longer
        // orbits continuously at ORBIT_SPEED until release, with no step on release. OS key repeat is ignored: the
        // press time is recorded once and repeats find it already set.
        let (mut tap, mut hold) = ([false; 4], [false; 4]);
        let mut wait: Option<f64> = None; // time until the earliest pending hold starts
        let mut hold_start = f64::INFINITY; // when the earliest current hold began orbiting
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
                    tap[j] = now - t0 < HOLD_SECS;
                    *start = None;
                } else if !i.key_down(k) {
                    *start = None; // release lost (e.g. focus change): drop it without a step
                } else if now - t0 >= HOLD_SECS {
                    hold[j] = true;
                    hold_start = hold_start.min(t0 + HOLD_SECS);
                } else {
                    wait = Some(
                        wait.map_or(HOLD_SECS - (now - t0), |w| w.min(HOLD_SECS - (now - t0))),
                    );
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
            let ortho = self.camera.ortho;
            self.camera.animate_to((goal + step).wrapped(), ortho, now);
        }
        if hold.contains(&true) {
            // Orbit for the real time since the previous frame, but not from before the hold began.
            let (yaw, pitch) = dir(hold);
            let rates = View {
                yaw: -yaw * ORBIT_SPEED,
                pitch: pitch * ORBIT_SPEED,
                ..View::default()
            };
            let cam = &mut self.camera;
            let a = (now - cam.last_frame.max(hold_start)).max(0.0) as f32;
            cam.current = (cam.current + rates * a).wrapped();
            cam.velocity = rates;
            cam.last_input = now;
            cam.motion = Motion::Held(Input::Keys);
            ui.ctx().request_repaint();
        } else {
            self.camera.release(Input::Keys, now);
            if let Some(w) = wait {
                ui.ctx()
                    .request_repaint_after(std::time::Duration::from_secs_f64(w));
            }
        }
        // Buttons float on a higher layer, so they draw and take input above the full-window 3D view.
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
                    // Highlighted while the camera is heading exactly to the current home view.
                    let fit = fit_zoom(&self.model);
                    let active = self
                        .camera
                        .heading_to(home_view(self.home_plus, fit), false);
                    if icon_button(ui, &fixed().icons.home, active, HIGHLIGHT_GRAY, hover).clicked()
                        || shortcut[0]
                    {
                        if active {
                            self.home_plus = !self.home_plus;
                        }
                        self.camera
                            .animate_to(home_view(self.home_plus, fit), false, now);
                    }

                    let (icon, hover) = if self.camera.ortho {
                        (&fixed().icons.ortho, "Orthographic (5)")
                    } else {
                        (&fixed().icons.perspective, "Perspective (5)")
                    };
                    if icon_button(ui, icon, false, HIGHLIGHT_GRAY, hover).clicked() || shortcut[1]
                    {
                        self.camera.ortho = !self.camera.ortho;
                    }

                    let settings = egui::Id::new("settings");
                    let settings_open = egui::Popup::is_id_open(ui.ctx(), settings);
                    // While the panel is open, render continuously so its FPS reading measures real rendering speed
                    // (and setting changes can be judged by it), not just on-demand frames.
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
                        .gap(8.0) // between the eye button's bottom and the panel
                        .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
                        .show(|ui| {
                            settings::show(
                                ui,
                                &mut self.config,
                                fixed().msaa_supported,
                                self.fps,
                                self.model.tri_count,
                            );
                        });
                });
            });
        // Navigation gizmo in the top-right corner: clicking a sphere springs to that axis view (pressing the
        // view that is already active switches to the opposite side); dragging it orbits like dragging the view.
        // Keys 1, 2 and 3 click the positive X, Y and Z spheres, so pressing one again toggles between the + and -
        // views.
        let gizmo = gizmo::show(
            ui.ctx(),
            ui.max_rect(),
            self.camera.current.rot(),
            &fixed().axis_colors,
            &fixed().icons.axes,
        );
        let key = axis_key.iter().position(|&k| k).map(|i| (i, true));
        if let Some((i, mut plus)) = gizmo.clicked.or(key) {
            let fit = fit_zoom(&self.model);
            if self.camera.heading_to(axis_view(i, plus, fit), true) {
                plus = !plus;
            }
            self.camera.animate_to(axis_view(i, plus, fit), true, now);
        }
        if gizmo.response.hovered() && ui.input(|i| i.pointer.any_pressed()) {
            self.camera.catch();
        }
        if gizmo.drag != egui::Vec2::ZERO {
            self.camera.move_by(Input::Drag, orbit(gizmo.drag), now);
        }
        let gizmo_dragging = gizmo.response.dragged_by(egui::PointerButton::Primary);
        {
            let rect = ui.max_rect();
            let response = ui.allocate_rect(rect, egui::Sense::drag());
            let aspect = rect.width() / rect.height();

            // Half of the visible height at the target; FOV applies to the narrower window side.
            let half_height = |view: &View| view.dist() * (FOV / 2.0).tan() / aspect.min(1.0);
            let h = half_height(&self.camera.current);
            let delta = response.drag_delta();
            // Like Blender: a trackpad's two-finger scroll orbits, a mouse wheel zooms, pinch zooms. winit reports
            // wheel notches as line deltas and trackpads as pixel (point) deltas. egui smooths both into
            // smooth_scroll_delta (and turns Ctrl+scroll into zoom_delta), so remember which kind the latest
            // event was and route the smoothed delta, which keeps egui's wheel smoothing and kinetic scrolling.
            let (scroll, mut pinch, lifted) = ui.input(|i| {
                let mut lifted = false; // a trackpad scroll ended (fingers lifted) this frame
                for e in &i.events {
                    if let egui::Event::MouseWheel { unit, phase, .. } = e {
                        self.trackpad_scroll = *unit == egui::MouseWheelUnit::Point;
                        lifted = self.trackpad_scroll && *phase == egui::TouchPhase::End;
                    }
                }
                (i.smooth_scroll_delta, i.zoom_delta(), lifted)
            });
            pinch *= fixed().platform.take_zoom();
            // Touchscreen: one finger orbits, two fingers pinch-zoom (in zoom_delta above) and pan. The browser
            // also reports the first finger as a primary-button drag, so while two fingers are down that drag is
            // ignored, and it stays ignored until every finger lifts, so the finger left behind does not orbit.
            let (multi_touch, touching) = ui.input(|i| (i.multi_touch(), i.any_touches()));
            if multi_touch.is_some() {
                if !self.touch_gesture {
                    self.camera.catch(); // the second finger stops an orbit in progress instead of flinging it
                }
                self.touch_gesture = true;
            } else if !touching {
                self.touch_gesture = false;
            }
            let hovered = response.hovered();
            let (orbit_scroll, zoom_scroll) = match hovered {
                false => (egui::Vec2::ZERO, 0.0),
                true if self.trackpad_scroll => (scroll, 0.0),
                true => (egui::Vec2::ZERO, scroll.y),
            };
            let zooming = hovered && (zoom_scroll != 0.0 || pinch != 1.0);
            // Pressing in the view catches it (coasting or a spring to a view); a drag then takes over from there.
            if hovered && ui.input(|i| i.pointer.any_pressed()) {
                self.camera.catch();
            }
            // Fingers touching down on the touchpad catch the inertia, as they stop kinetic scrolling elsewhere.
            // Springs to a view keep going: only coasting is caught.
            if fixed().platform.take_touched() && self.camera.motion == Motion::Free {
                self.camera.catch();
            }
            // A scroll delta is how far the content should move, the same sense as a drag, so the model follows
            // the fingers (with natural scrolling; the compositor's setting decides the direction, as in Blender).
            if orbit_scroll != egui::Vec2::ZERO {
                let d = orbit(orbit_scroll * TRACKPAD_ORBIT_SCALE);
                self.camera.move_by(Input::Scroll, d, now);
            }
            if lifted {
                self.camera.release(Input::Scroll, now);
            }
            if response.dragged_by(egui::PointerButton::Primary) && !self.touch_gesture {
                if delta != egui::Vec2::ZERO {
                    self.camera.move_by(Input::Drag, orbit(delta), now);
                }
            } else if !gizmo_dragging {
                self.camera.release(Input::Drag, now); // a fling: let go while moving and it coasts
            }
            // Panning moves the target with the pointer: the model follows it on screen.
            let pan_delta = match multi_touch {
                Some(touch) => Some(touch.translation_delta),
                None if response.dragged_by(egui::PointerButton::Secondary)
                    || response.dragged_by(egui::PointerButton::Middle) =>
                {
                    Some(delta)
                }
                None => None,
            };
            if let Some(delta) = pan_delta {
                if delta != egui::Vec2::ZERO {
                    let pan = View {
                        pan: Vec2::new(-delta.x, delta.y) * 2.0 * h / rect.height(),
                        ..View::default()
                    };
                    self.camera.move_by(Input::Pan, pan, now);
                }
            } else {
                self.camera.release(Input::Pan, now);
            }
            if zooming {
                self.camera.nudge(View {
                    zoom: -zoom_scroll * 0.003 - pinch.ln(),
                    ..View::default()
                });
            }

            if self.camera.advance(now, self.model.radius) {
                ui.ctx().request_repaint();
            }

            // Projection blend as a dolly zoom: the field of view shrinks towards zero while the eye backs off
            // so the visible height at the target stays h; at (nearly) zero it becomes a true orthographic view.
            let view = self.camera.current;
            let (rot, target, dist, h) = (
                view.rot(),
                view.target(self.model.center),
                view.dist(),
                half_height(&view),
            );
            let half_fov = (h / dist).atan() * (1.0 - self.camera.ortho_mix.clamp(0.0, 1.0));
            let (eye_dist, proj) = if half_fov < 1e-3 {
                let far = dist + self.model.radius * 10.0;
                (
                    dist,
                    directx::orthographic(-h * aspect, h * aspect, -h, h, -far, far),
                )
            } else {
                // Near/far planes stay at the same world positions as in the plain perspective view. During the
                // bounce past perspective the eye is closer than dist, so keep the near plane in front of it.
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
            // Direction colors share lightness and chroma and differ only in OKLCH hue, 60° apart
            // (order +X red, +Y green, +Z blue, -X cyan, -Y magenta, -Z yellow); passed to the shader as Oklab.
            let lab = [29.0, 149.0, 269.0, 209.0, 329.0, 89.0].map(|hue| {
                let lab: Oklab =
                    Oklch::new(self.config.lightness, self.config.chroma, hue).into_color();
                [lab.l, lab.a, lab.b, 0.0]
            });
            // Opacity of each axis from its angle to the view direction (lines: either end pointing at the camera).
            let forward = rot * Vec3::Z;
            let axis_fade = [0, 1, 2].map(|i| {
                let deg = forward[i].abs().min(1.0).acos().to_degrees();
                smoothstep(
                    ((deg - AXIS_HIDE_DEG) / (AXIS_SHOW_DEG - AXIS_HIDE_DEG)).clamp(0.0, 1.0),
                )
            });
            let uniforms = render::Uniforms {
                mvp: mvp.to_cols_array(),
                lab,
                light: light.to_array(),
                shadow: self.config.shadow,
                viewport: [0.0; 2],
                alpha: self.config.opacity,
                mesh: 0.0,
                axis: 0.0,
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
            // Min/max of the model along each axis: a dot on the axis line plus its coordinate, drawn over the 3D view.
            // Each label sits on the outer side of its dot along the axis on screen: the min label before the min dot
            // (towards -axis), the max label after the max dot (towards +axis).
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
            // They belong to the axis, so they fade with it, colored like the half-axis they sit on.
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
                    // Screen direction of the axis at the dot; falls back to up-right when it points at the viewer.
                    let dir = to_screen(p + Vec3::AXES[i] * self.model.radius * 0.01)
                        .map(|q| (q - pos) * sign)
                        .filter(|d| d.length() > 1e-3)
                        .map_or(egui::vec2(1.0, -1.0).normalized(), |d| d.normalized());
                    let galley =
                        ui.painter()
                            .layout_no_wrap(format!("{v:.2}"), font.clone(), color);
                    let size = galley.size();
                    // Push the label's center out until its box clears the dot by 6px along dir.
                    let reach = 6.0 + (dir.x.abs() * size.x + dir.y.abs() * size.y) / 2.0;
                    ui.painter()
                        .galley(pos + dir * reach - size / 2.0, galley, color);
                }
            }
        }
    }

    // 3D view background: black in dark mode, white in light mode (visuals of the resolved theme).
    fn clear_color(&self, visuals: &egui::Visuals) -> [f32; 4] {
        if visuals.dark_mode {
            [0.0, 0.0, 0.0, 1.0]
        } else {
            [1.0, 1.0, 1.0, 1.0]
        }
    }
}

// Zoom (ln of the distance) that frames the model and the origin; every preset view uses it.
fn fit_zoom(model: &Model) -> f32 {
    (model.radius / (FOV / 2.0).tan() * 1.1).ln()
}

// Orbit for a drag or scroll of `d` points: the content follows the pointer.
fn orbit(d: egui::Vec2) -> View {
    View {
        yaw: -d.x * ORBIT_PER_POINT,
        pitch: -d.y * ORBIT_PER_POINT,
        ..View::default()
    }
}

// Camera sits on axis i (positive or negative side) looking at the target; Z is up except for Z views, where Y is up.
// As turntable angles: the camera's back direction is (sin yaw sin pitch, -cos yaw sin pitch, cos pitch).
fn axis_view(i: usize, plus: bool, zoom: f32) -> View {
    use std::f32::consts::{FRAC_PI_2, PI};
    let (yaw, pitch) = match (i, plus) {
        (0, true) => (FRAC_PI_2, FRAC_PI_2),
        (0, false) => (-FRAC_PI_2, FRAC_PI_2),
        (1, true) => (PI, FRAC_PI_2),
        (1, false) => (0.0, FRAC_PI_2),
        (_, true) => (0.0, 0.0),
        (_, false) => (PI, PI),
    };
    View {
        yaw,
        pitch,
        pan: Vec2::ZERO,
        zoom,
    }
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
fn home_view(plus: bool, zoom: f32) -> View {
    use std::f32::consts::FRAC_PI_4;
    let (yaw, pitch) = if plus {
        (3.0 * FRAC_PI_4, FRAC_PI_4)
    } else {
        (-FRAC_PI_4, 3.0 * FRAC_PI_4)
    };
    View {
        yaw,
        pitch,
        pan: Vec2::ZERO,
        zoom,
    }
}

// A loaded model: flat-shaded vertex buffer (position and normal per vertex; 3 floats each), the axis line
// instances (both ends and the color; 3 floats each), plus the framing derived from it.
struct Mesh {
    data: Vec<f32>,
    axes: Vec<f32>,
    model: Model,
}

// Properties of the loaded model, replaced on every reload.
#[derive(Clone, Copy)]
struct Model {
    tri_count: i32,
    bounds: [Vec3; 2], // model min/max (without the origin)
    center: Vec3,      // center of the box spanning the model and the origin
    radius: f32,       // half the diagonal of that box
}

// Parses a 3MF file's bytes; errors instead of panics, as the file may be read while it is still being written.
fn parse(bytes: &[u8]) -> Result<Mesh, String> {
    let mut xml = String::new();
    zip::ZipArchive::new(std::io::Cursor::new(bytes))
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
                    *v = n
                        .attribute(a)
                        .and_then(|s| s.parse().ok())
                        .ok_or("bad vertex")?;
                }
                Ok(Vec3::from_array(v))
            })
            .collect::<Result<Vec<Vec3>, String>>()?;
        for n in mesh.descendants().filter(|n| n.has_tag_name("triangle")) {
            let mut tri = [Vec3::ZERO; 3];
            for (p, a) in tri.iter_mut().zip(["v1", "v2", "v3"]) {
                *p = n
                    .attribute(a)
                    .and_then(|s| s.parse::<usize>().ok())
                    .and_then(|i| verts.get(i))
                    .copied()
                    .ok_or("bad triangle")?;
            }
            let [a, b, c] = tri;
            let normal = (b - a).cross(c - a).normalize_or_zero();
            for p in [a, b, c] {
                (lo, hi) = (lo.min(p), hi.max(p));
                data.extend(p.to_array().into_iter().chain(normal.to_array()));
            }
        }
    }
    let tri_count = (data.len() / 18) as i32;
    // Camera framing covers the model and the origin.
    let (center, radius) = (
        (lo.min(Vec3::ZERO) + hi.max(Vec3::ZERO)) / 2.0,
        (hi.max(Vec3::ZERO) - lo.min(Vec3::ZERO)).length() / 2.0,
    );
    // Axis lines through the origin, each as two half-lines from the origin in the order +X -X +Y -Y +Z -Z, colored
    // like the direction they point in and fading to transparent at AXIS_LENGTH (see vs_axis).
    let axis_colors = axis_colors();
    let axes = (0..6)
        .flat_map(|j| {
            let sign = if j % 2 == 0 { 1.0 } else { -1.0 };
            let end = Vec3::AXES[j / 2] * radius * AXIS_LENGTH * sign;
            [Vec3::ZERO, end]
                .into_iter()
                .flat_map(|p| p.to_array())
                .chain(axis_colors[j])
        })
        .collect();
    Ok(Mesh {
        data,
        axes,
        model: Model {
            tri_count,
            bounds: [lo, hi],
            center,
            radius,
        },
    })
}

impl App {
    // Shared startup for both platforms: renderer, UI style and the Fixed state.
    fn new(cc: &eframe::CreationContext, mesh: Mesh, platform: Platform) -> Self {
        let model = mesh.model;
        // Monospaced text everywhere in the UI.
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
            axis_colors: axis_colors().map(|c| {
                let [r, g, b] = c.map(|v| (v * 255.0).round() as u8);
                egui::Color32::from_rgb(r, g, b)
            }),
            msaa_supported,
        };
        if FIXED.set(fixed).is_err() {
            panic!("FIXED initialized twice");
        }
        App {
            model,
            camera: Camera::new(home_view(true, fit_zoom(&model)), false),
            home_plus: true,
            config: Configuration {
                msaa: msaa_supported,
                ..Default::default()
            },
            fps_counter: Fps::default(),
            fps: None,
            arrow_start: [None; 4],
            trackpad_scroll: false,
            touch_gesture: false,
        }
    }
}

fn main() {
    #[cfg(not(target_arch = "wasm32"))]
    native::main();
    #[cfg(target_arch = "wasm32")]
    web::main();
}
