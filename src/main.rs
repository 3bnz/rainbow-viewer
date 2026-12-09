mod gestures;
mod render;

use eframe::{egui, egui_wgpu};
use glam::{
    Quat, Vec3,
    camera::rh::{proj::directx, view::look_at_mat4},
};
use notify_debouncer_mini::{
    DebounceEventResult, DebouncedEventBatch, Debouncer, new_debouncer,
    notify::{RecommendedWatcher, RecursiveMode},
};
use palette::{IntoColor, Oklab, Oklch, Srgb};
use raw_window_handle::HasDisplayHandle;
use render::Renderer;
use std::io::Read;
use std::sync::{Mutex, OnceLock, mpsc::Receiver};

const FOV: f32 = 0.5; // vertical field of view in radians; ortho uses the same visible height at the target
const ANIM_SECS: f64 = 0.4; // duration of button-triggered camera transitions
const ARROW_STEP: f32 = std::f32::consts::PI / 12.0; // 15°: orbit per arrow key tap
const FPS_WINDOW: f64 = 0.5; // FPS counter aggregation window in seconds: the worst frame rate is published once per window
const HOLD_SECS: f64 = 0.25; // an arrow key held at least this long orbits continuously instead of stepping
const ORBIT_SPEED: f32 = std::f32::consts::FRAC_PI_2; // 90°/s: continuous orbit while an arrow key is held
// An axis line pointing (nearly) straight at the camera degenerates to a dot or a stub, so it fades out: hidden
// within AXIS_HIDE_DEG of the view direction, fading in up to AXIS_SHOW_DEG, fully visible beyond.
const AXIS_HIDE_DEG: f32 = 5.0;
const AXIS_SHOW_DEG: f32 = 10.0;
const ORBIT_PER_POINT: f32 = 0.008; // radians of orbit per point of drag or trackpad scroll
// Camera motion physics (see Motion). Everything integrates in closed form over the real elapsed time, not frame
// counts, so coasting distance and settle time are the same at any (or an uneven) frame rate.
const MOMENTUM_DECAY: f32 = 4.0; // 1/s: coasting angular velocity scales by exp(-MOMENTUM_DECAY * seconds)
const MOMENTUM_SMOOTH: f32 = 0.05; // s: time constant of the low-pass filter on the measured input velocity
const MOMENTUM_STALE: f64 = 0.08; // s: input resting this long before release means no momentum
const MOMENTUM_MIN: f32 = 0.15; // rad/s: coasting slower than this stops
const SPRING_K: f32 = 15.0; // 1/s: natural frequency of the springs to a view and to the projection
// Damping ratio of the springs to a view: below 1 they overshoot once a little and settle back. Overshoot is
// exp(-pi zeta / sqrt(1 - zeta^2)): 0.69 gives 5%, settling in about 0.5 s.
const VIEW_DAMPING: f32 = 0.69;
// Highlight of the Reset and display-settings buttons: neutral gray at the axis colors' OKLCH lightness 0.6.
const HIGHLIGHT_GRAY: egui::Color32 = egui::Color32::from_gray(128);

// What the view buttons set and compare: orientation, target relative to the model center, and projection. Zoom
// is separate (App::dist) and never part of a view. The orientation is a turntable: yaw around world Z, then pitch
// around the camera's right axis (0 = looking straight down, pi/2 = level, pi = straight up). There is no roll, so
// world Z always stays vertical on screen (upside down when pitched past the pole); every preset view is exactly
// such a pair. Both angles are kept wrapped to (-pi, pi].
#[derive(Clone, Copy, PartialEq)]
struct View {
    yaw: f32,
    pitch: f32,
    offset: Vec3,
    ortho: bool,
}

impl View {
    // Camera space (x right, y up, z back) to world.
    fn rot(&self) -> Quat {
        Quat::from_rotation_z(self.yaw) * Quat::from_rotation_x(self.pitch)
    }

    fn angles(&self) -> egui::Vec2 {
        egui::vec2(self.yaw, self.pitch)
    }

    fn with_angles(self, a: egui::Vec2) -> View {
        View {
            yaw: wrap_angle(a.x),
            pitch: wrap_angle(a.y),
            ..self
        }
    }
}

// Angle wrapped to (-pi, pi], so springs take the shortest way round and the angles don't grow without bound.
fn wrap_angle(a: f32) -> f32 {
    use std::f32::consts::{PI, TAU};
    let w = (a + PI).rem_euclid(TAU) - PI;
    if w <= -PI { w + TAU } else { w }
}

// Who moves the camera. The angular velocity App::omega (yaw and pitch rates) is shared by all of them, so
// handing over between inputs, coasting and springs never makes the rotation speed jump.
#[derive(Clone, Copy, PartialEq)]
enum Motion {
    Free,         // coasting on omega with exponential decay (at rest when omega is zero)
    Held(Input),  // the user rotates directly; omega follows the measured input velocity
    Spring(View), // critically damped spring to a view, starting from the current omega
}

#[derive(Clone, Copy, PartialEq)]
enum Input {
    Drag,
    Scroll,
    Keys,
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

fn smoothstep(t: f32) -> f32 {
    t * t * (3.0 - 2.0 * t)
}

// User-adjustable display settings, edited in the settings panel.
struct Configuration {
    show_axes: bool,
    show_mesh: bool,       // white triangle edges over the faces
    show_dimensions: bool, // min/max dots and coordinates on the axes
    shadow: f32, // shading strength: 0 = flat colors .. 1 = faces turned away from the light go fully black
    lightness: f32,
    chroma: f32,
    opacity: f32,
    peels: i32,
    msaa: bool, // 4× multisampling of the 3D view (peeled per sample)
}

impl Default for Configuration {
    fn default() -> Self {
        Self {
            show_axes: true,
            show_mesh: false,
            show_dimensions: false,
            shadow: 0.7,
            lightness: 0.7,
            chroma: 0.15,
            opacity: 0.65,
            peels: 4,
            msaa: true,
        }
    }
}

// The live camera: eye = center + view.offset + view.rot() * z * dist. view.ortho is the requested projection.
struct Camera {
    view: View,
    dist: f32,
    motion: Motion,
    omega: egui::Vec2,      // angular velocity: (yaw, pitch) rates in rad/s
    offset_vel: Vec3,       // velocity of view.offset while a spring moves it
    last_frame: f64,        // time of the previous frame, for integrating the motion
    animating: bool, // the previous frame was part of continuous motion (it asked for the next frame)
    ortho_mix: f32, // current projection, 0 = perspective .. 1 = orthographic; springs to view.ortho
    ortho_vel: f32, // rate of ortho_mix, per second
    input_rate: egui::Vec2, // smoothed (yaw, pitch) rate in rad/s of the drag or trackpad scroll in progress
    last_input: f64,        // time of the last orbit movement by drag or trackpad
}

impl Camera {
    fn new(dist: f32) -> Self {
        Camera {
            view: home_view(true),
            dist,
            motion: Motion::Free,
            omega: egui::Vec2::ZERO,
            offset_vel: Vec3::ZERO,
            last_frame: 0.0,
            animating: false,
            ortho_mix: 0.0,
            ortho_vel: 0.0,
            input_rate: egui::Vec2::ZERO,
            last_input: f64::NEG_INFINITY,
        }
    }

    // Where the camera is heading: the end of the running transition (or the current view), with the
    // requested projection.
    fn goal(&self) -> View {
        match self.motion {
            Motion::Spring(to) => View {
                ortho: self.view.ortho,
                ..to
            },
            _ => self.view,
        }
    }

    // Spring to a view from the current motion; omega carries over, so a coasting view curves into the target.
    fn animate_to(&mut self, to: View, now: f64) {
        if matches!(self.motion, Motion::Held(_)) && now - self.last_input > MOMENTUM_STALE {
            self.omega = egui::Vec2::ZERO; // the held input had come to rest
        }
        if !matches!(self.motion, Motion::Spring(_)) {
            self.offset_vel = Vec3::ZERO;
        }
        self.motion = Motion::Spring(to);
        self.view.ortho = to.ortho;
    }

    // An orbit step made directly by the user. The velocity comes from the real time between movements, low-pass
    // filtered with a time-based factor; after a pause the old velocity is stale, so it restarts from rest.
    fn orbit_by(&mut self, input: Input, yaw: f32, pitch: f32, now: f64) {
        self.view = self
            .view
            .with_angles(self.view.angles() + egui::vec2(yaw, pitch));
        let dt = (now - self.last_input) as f32;
        if dt > MOMENTUM_STALE as f32 {
            self.input_rate = egui::Vec2::ZERO;
        } else if dt > 0.0 {
            let a = 1.0 - (-dt / MOMENTUM_SMOOTH).exp();
            self.input_rate += (egui::vec2(yaw, pitch) / dt - self.input_rate) * a;
        }
        self.last_input = now;
        self.omega = self.input_rate;
        self.motion = Motion::Held(input);
    }

    // Catch the moving view, like grabbing a spinning globe: instead of stopping dead it springs to rest a little
    // ahead, at the pose the current velocity would reach in 1/SPRING_K seconds. With critical damping that is a
    // smooth exponential brake (x = -v/k makes the spring's linear term vanish); the underdamping adds a small
    // settle. Springs to a view are caught the same way.
    fn catch(&mut self) {
        if !matches!(self.motion, Motion::Spring(_)) {
            self.offset_vel = Vec3::ZERO;
            if self.omega == egui::Vec2::ZERO {
                return; // at rest (or held still): nothing to catch
            }
        }
        let offset = self.view.offset + self.offset_vel / SPRING_K;
        self.motion = Motion::Spring(View {
            offset,
            ..self
                .view
                .with_angles(self.view.angles() + self.omega / SPRING_K)
        });
    }

    // The user lets go: coast on the current velocity, unless the input had come to rest before release.
    fn release(&mut self, input: Input, now: f64) {
        if self.motion == Motion::Held(input) {
            self.motion = Motion::Free;
            if now - self.last_input > MOMENTUM_STALE {
                self.omega = egui::Vec2::ZERO;
            }
        }
    }

    // Advance the motion to time `now`. `scale` is the model size, for the offset's landing tolerance.
    // Returns whether the camera is still moving and needs another frame.
    fn advance(&mut self, now: f64, scale: f32) -> bool {
        let mut repaint = false;
        // Integrate the free and spring motion over the real time since the previous frame.
        // Only time spent in continuous motion counts: starting from rest (frames are on demand, so the previous
        // frame may be seconds old) the first step is zero, or a spring would finish in one frame.
        let dt = if self.animating {
            (now - self.last_frame) as f32
        } else {
            0.0
        };
        self.last_frame = now;
        match self.motion {
            Motion::Free if self.omega != egui::Vec2::ZERO => {
                // Exponential decay: over dt the angles move by rate * (1 - e^(-c dt)) / c.
                let decay = (-MOMENTUM_DECAY * dt).exp();
                self.view = self.view.with_angles(
                    self.view.angles() + self.omega * ((1.0 - decay) / MOMENTUM_DECAY),
                );
                self.omega *= decay;
                if self.omega.length() < MOMENTUM_MIN {
                    self.omega = egui::Vec2::ZERO;
                }
                repaint = true;
            }
            Motion::Spring(to) => {
                // Each angle springs separately, the shortest way round; their rates are omega.
                let err = self.view.angles() - to.angles();
                let (x, w) = spring_step(
                    egui::vec2(wrap_angle(err.x), wrap_angle(err.y)),
                    self.omega,
                    VIEW_DAMPING,
                    dt,
                );
                let (o, v) = spring_step(
                    self.view.offset - to.offset,
                    self.offset_vel,
                    VIEW_DAMPING,
                    dt,
                );
                let eps = scale.max(1e-6);
                if x.length() < 1e-4
                    && w.length() < 1e-3
                    && o.length() < 1e-4 * eps
                    && v.length() < 1e-3 * eps
                {
                    // Land exactly on the target, so view buttons compare equal.
                    self.view = View {
                        ortho: self.view.ortho,
                        ..to
                    };
                    (self.motion, self.omega, self.offset_vel) =
                        (Motion::Free, egui::Vec2::ZERO, Vec3::ZERO);
                } else {
                    self.view = self.view.with_angles(to.angles() + x);
                    self.view.offset = to.offset + o;
                    (self.omega, self.offset_vel) = (w, v);
                }
                repaint = true;
            }
            _ => {}
        }
        // The projection blend is a critically damped spring, so it stays smooth when toggled mid-transition. A
        // quick double toggle can still carry it past the goal; it then stops there rather than swinging back.
        let goal_mix = self.view.ortho as i32 as f32;
        if self.ortho_mix != goal_mix || self.ortho_vel != 0.0 {
            let (m, v) = spring_step(self.ortho_mix - goal_mix, self.ortho_vel, 1.0, dt);
            if (m.abs() < 1e-4 && v.abs() < 1e-3) || !(0.0..=1.0).contains(&(goal_mix + m)) {
                (self.ortho_mix, self.ortho_vel) = (goal_mix, 0.0);
            } else {
                (self.ortho_mix, self.ortho_vel) = (goal_mix + m, v);
                repaint = true;
            }
        }
        self.animating = matches!(self.motion, Motion::Spring(_) | Motion::Held(Input::Keys))
            || (self.motion == Motion::Free && self.omega != egui::Vec2::ZERO)
            || self.ortho_mix != goal_mix;
        repaint
    }
}

struct App {
    model: Model,
    camera: Camera,
    plus: [bool; 3],
    home_plus: bool, // side the Reset button last set: true = positive axes towards the camera
    config: Configuration,
    fps: Option<f32>, // worst frame rate of the last completed FPS_WINDOW; None = no continuous frames in it
    fps_start: f64,   // start of the current window
    fps_worst_dt: f32, // longest continuous frame interval in the current window (0 = none yet)
    pointer_down: bool, // a pointer button was held last frame (drags produce frames continuously)
    arrow_start: [Option<f64>; 4], // when each arrow key (left, right, up, down) went down; None = not held
    trackpad_scroll: bool, // the latest scroll came from a trackpad (pixel deltas): orbit instead of zoom
}

// App state that is set up once at startup and never changes afterwards. It lives in a static OnceLock, which is set
// exactly once and then only hands out shared references, so it can be neither modified nor replaced. Being static,
// it is never dropped, so the file watcher stays alive for the whole process.
struct Fixed {
    _watcher: Debouncer<RecommendedWatcher>, // kept alive: dropping it stops watching
    // Models loaded by the watcher thread; read only through latest_reload(). Receiver is not Sync, which a static
    // requires; only the UI thread locks it, so the Mutex is never contended.
    reload: Mutex<Receiver<Result<Mesh, String>>>,
    icons: Icons,
    axis_colors: [egui::Color32; 6], // +X -X +Y -Y +Z -Z, see axis_colors()
    msaa_supported: bool, // per-sample shading is available (not on the GL fallback), so MSAA can be offered
    gestures: Option<gestures::Gestures>, // Wayland trackpad pinch and hold (winit reports neither there)
}

static FIXED: OnceLock<Fixed> = OnceLock::new();

fn fixed() -> &'static Fixed {
    FIXED.get().expect("FIXED not initialized")
}

impl Fixed {
    // The newest model loaded by the watcher since the last call, if any.
    fn latest_reload(&self) -> Option<Result<Mesh, String>> {
        self.reload.lock().unwrap().try_iter().last()
    }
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

impl App {
    // A button that moves the camera to `target`; highlighted while the goal is exactly that view.
    // Returns (active before the press, pressed by click or shortcut); a press animates to `target`.
    fn view_button(
        &mut self,
        ui: &mut egui::Ui,
        icon: &egui::Image<'static>,
        highlight: egui::Color32,
        hover: &str,
        target: View,
        shortcut: bool,
    ) -> (bool, bool) {
        let active = self.camera.goal() == target;
        let pressed = icon_button(ui, icon, active, highlight, hover).clicked() || shortcut;
        (active, pressed)
    }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        // Apply the newest model from the file watcher. A failed load (e.g. a half-written file) keeps the current
        // model; the write that completes it triggers another load. The camera stays where it is.
        if let Some(result) = fixed().latest_reload() {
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
            ui.ctx()
                .request_repaint_after(std::time::Duration::from_secs_f64(
                    self.fps_start + FPS_WINDOW - now,
                ));
        }
        self.pointer_down = ui.input(|i| i.pointer.any_down());
        // Keys 1-5 press the buttons in order (Reset, X, Y, Z, projection), unless a text field has focus.
        use egui::Key::*;
        let typing = ui.ctx().egui_wants_keyboard_input();
        let shortcut =
            ui.input(|i| [Num1, Num2, Num3, Num4, Num5].map(|k| !typing && i.key_pressed(k)));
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
            let goal = self.camera.goal();
            self.camera.animate_to(
                goal.with_angles(goal.angles() + egui::vec2(-yaw, pitch) * ARROW_STEP),
                now,
            );
        }
        if hold.contains(&true) {
            // Orbit for the real time since the previous frame, but not from before the hold began.
            let (yaw, pitch) = dir(hold);
            let rates = egui::vec2(-yaw, pitch) * ORBIT_SPEED;
            let cam = &mut self.camera;
            let a = (now - cam.last_frame.max(hold_start)).max(0.0) as f32;
            cam.view = cam.view.with_angles(cam.view.angles() + rates * a);
            cam.omega = rates;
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
                    // Like the axis buttons: pressing Reset while its view is active switches to the opposite side.
                    let hover = if self.home_plus {
                        "Reset view, positive axes towards camera (1)"
                    } else {
                        "Reset view, positive axes away from camera (1)"
                    };
                    let (active, pressed) = self.view_button(
                        ui,
                        &fixed().icons.home.clone(),
                        HIGHLIGHT_GRAY,
                        hover,
                        home_view(self.home_plus),
                        shortcut[0],
                    );
                    if pressed {
                        if active {
                            self.home_plus = !self.home_plus;
                        }
                        self.camera.animate_to(home_view(self.home_plus), now);
                    }

                    // Each axis button shows the side it last set (+ first); pressing it while that view is active
                    // switches to the opposite side.
                    for i in 0..3 {
                        let icon = fixed().icons.axes[i][self.plus[i] as usize].clone();
                        let hover = format!(
                            "View from {}{} ({})",
                            if self.plus[i] { "+" } else { "-" },
                            ["X", "Y", "Z"][i],
                            i + 2
                        );
                        // Switching sides fades the highlight between the + and - colors along with the camera.
                        let minus = animate(ui, egui::Id::new(("axis side", i)), !self.plus[i]);
                        let highlight = fixed().axis_colors[2 * i]
                            .lerp_to_gamma(fixed().axis_colors[2 * i + 1], minus);
                        let (active, pressed) = self.view_button(
                            ui,
                            &icon,
                            highlight,
                            &hover,
                            axis_view(i, self.plus[i]),
                            shortcut[i + 1],
                        );
                        if pressed {
                            if active {
                                self.plus[i] = !self.plus[i];
                            }
                            self.camera.animate_to(axis_view(i, self.plus[i]), now);
                        }
                    }

                    let (icon, hover) = if self.camera.view.ortho {
                        (&fixed().icons.ortho, "Orthographic (5)")
                    } else {
                        (&fixed().icons.perspective, "Perspective (5)")
                    };
                    if icon_button(ui, icon, false, HIGHLIGHT_GRAY, hover).clicked() || shortcut[4]
                    {
                        self.camera.view.ortho = !self.camera.view.ortho;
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
                            let config = &mut self.config;
                            group(ui, "Objects", |g| {
                                for (label, value) in [
                                    ("Axes", &mut config.show_axes),
                                    ("Mesh", &mut config.show_mesh),
                                    ("Dimensions", &mut config.show_dimensions),
                                ] {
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
                                    segmented(
                                        ui,
                                        &mut theme,
                                        [(System, "System"), (Dark, "Dark"), (Light, "Light")],
                                    );
                                    if theme != current {
                                        ui.ctx().set_theme(theme);
                                    }
                                });
                                g.row("Shadow", |ui| slider(ui, &mut config.shadow, 0.0..=1.0));
                                g.row("Lightness", |ui| {
                                    slider(ui, &mut config.lightness, 0.0..=1.0)
                                });
                                g.row("Chroma", |ui| slider(ui, &mut config.chroma, 0.0..=0.37));
                            });
                            group(ui, "X-ray", |g| {
                                g.row("Opacity", |ui| slider(ui, &mut config.opacity, 0.0..=1.0));
                                g.row("Depth", |ui| slider(ui, &mut config.peels, 1..=64));
                            });
                            group(ui, "Rendering", |g| {
                                if fixed().msaa_supported {
                                    g.row("MSAA", |ui| {
                                        ui.add(egui::Checkbox::without_text(&mut config.msaa));
                                    });
                                }
                                g.row("FPS", |ui| {
                                    ui.label(
                                        self.fps.map_or("idle".to_owned(), |f| format!("{f:.0}")),
                                    );
                                });
                                g.row("Triangles", |ui| {
                                    ui.label(thousands(self.model.tri_count as u64));
                                });
                            });
                        });
                });
            });
        {
            let rect = ui.max_rect();
            let response = ui.allocate_rect(rect, egui::Sense::drag());
            let aspect = rect.width() / rect.height();

            // Half of the visible height at the target; FOV applies to the narrower window side.
            let h = self.camera.dist * (FOV / 2.0).tan() / aspect.min(1.0);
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
            pinch *= fixed().gestures.as_ref().map_or(1.0, |g| g.take_zoom());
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
            if fixed().gestures.as_ref().is_some_and(|g| g.take_touched())
                && self.camera.motion == Motion::Free
            {
                self.camera.catch();
            }
            // A scroll delta is how far the content should move, the same sense as a drag, so the model follows
            // the fingers (with natural scrolling; the compositor's setting decides the direction, as in Blender).
            if orbit_scroll != egui::Vec2::ZERO {
                let d = -orbit_scroll * ORBIT_PER_POINT;
                self.camera.orbit_by(Input::Scroll, d.x, d.y, now);
            }
            if lifted {
                self.camera.release(Input::Scroll, now);
            }
            if response.dragged_by(egui::PointerButton::Primary) {
                if delta != egui::Vec2::ZERO {
                    let d = -delta * ORBIT_PER_POINT;
                    self.camera.orbit_by(Input::Drag, d.x, d.y, now);
                }
            } else {
                self.camera.release(Input::Drag, now); // a fling: let go while moving and it coasts
            }
            if response.dragged_by(egui::PointerButton::Secondary)
                || response.dragged_by(egui::PointerButton::Middle)
            {
                let pan = self.camera.view.rot() * Vec3::new(delta.x, -delta.y, 0.0) * 2.0 * h
                    / rect.height();
                self.camera.view.offset -= pan;
                // A running spring (e.g. from the catch on press) keeps turning; its target moves with the pan.
                if let Motion::Spring(to) = &mut self.camera.motion {
                    to.offset -= pan;
                }
            }

            if self.camera.advance(now, self.model.radius) {
                ui.ctx().request_repaint();
            }
            if zooming {
                self.camera.dist *= (-zoom_scroll * 0.003).exp() / pinch;
            }

            // Projection blend as a dolly zoom: the field of view shrinks towards zero while the eye backs off
            // so the visible height at the target stays h; at (nearly) zero it becomes a true orthographic view.
            let (rot, target, dist) = (
                self.camera.view.rot(),
                self.model.center + self.camera.view.offset,
                self.camera.dist,
            );
            let half_fov = (h / dist).atan() * (1.0 - self.camera.ortho_mix);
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
            // They belong to the axis, so they fade with it.
            for i in (0..3).filter(|&i| self.config.show_dimensions && axis_fade[i] > 0.0) {
                let color = fixed().axis_colors[2 * i].gamma_multiply(axis_fade[i]);
                for (v, sign) in [
                    (self.model.bounds[0][i], -1.0),
                    (self.model.bounds[1][i], 1.0),
                ] {
                    let p = Vec3::AXES[i] * v;
                    let Some(pos) = to_screen(p) else { continue };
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

// Camera sits on axis i (positive or negative side) looking at the target; Z is up except for Z views, where Y is up.
// As turntable angles: the camera's back direction is (sin yaw sin pitch, -cos yaw sin pitch, cos pitch).
fn axis_view(i: usize, plus: bool) -> View {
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
        offset: Vec3::ZERO,
        ortho: true,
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
fn home_view(plus: bool) -> View {
    use std::f32::consts::FRAC_PI_4;
    let (yaw, pitch) = if plus {
        (3.0 * FRAC_PI_4, FRAC_PI_4)
    } else {
        (-FRAC_PI_4, 3.0 * FRAC_PI_4)
    };
    View {
        yaw,
        pitch,
        offset: Vec3::ZERO,
        ortho: false,
    }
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
        self.ui.allocate_ui_with_layout(
            size,
            egui::Layout::left_to_right(egui::Align::Center),
            |ui| {
                ui.set_min_size(size);
                ui.label(label);
                ui.with_layout(
                    egui::Layout::right_to_left(egui::Align::Center),
                    add_controls,
                );
            },
        );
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
fn segmented<T: PartialEq, const N: usize>(
    ui: &mut egui::Ui,
    value: &mut T,
    options: [(T, &str); N],
) {
    ui.spacing_mut().item_spacing.x = 4.0; // gap between segments
    for (option, label) in options.into_iter().rev() {
        let button = egui::Button::selectable(*value == option, label)
            .min_size(egui::vec2(ui.spacing().interact_size.x, 0.0));
        if ui.add(button).clicked() {
            *value = option;
        }
    }
}

// Slider and its number box for a right-to-left row: egui's Slider lays its value box out in the parent's
// direction (it would land left of the rail), so the box is a separate DragValue added first (rightmost) and the
// rail is a Slider without its value. Floats show 2 decimals; dragging the box sweeps the range in ~200 px.
fn slider<N: egui::emath::Numeric>(
    ui: &mut egui::Ui,
    value: &mut N,
    range: std::ops::RangeInclusive<N>,
) {
    let decimals = if N::INTEGRAL { 0 } else { 2 };
    let speed = (range.end().to_f64() - range.start().to_f64()) / 200.0;
    ui.add(
        egui::DragValue::new(value)
            .range(range.clone())
            .speed(speed)
            .fixed_decimals(decimals),
    );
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
    // Effectively infinite axis lines through the origin.
    let axis_colors = axis_colors();
    let axes = (0..3)
        .flat_map(|i| {
            [-1e4, 1e4]
                .map(|end| Vec3::AXES[i] * radius * end)
                .into_iter()
                .flat_map(|p| p.to_array())
                .chain(axis_colors[2 * i])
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

fn main() {
    let path = std::path::PathBuf::from(std::env::args().nth(1).unwrap_or("model.3mf".into()));
    let mesh = load(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let model = mesh.model;
    let axis_colors = axis_colors();
    // Watch the directory rather than the file: saving often writes a temp file and renames it over the
    // original, which would end a watch on the file itself.
    let dir = std::fs::canonicalize(
        path.parent()
            .filter(|d| !d.as_os_str().is_empty())
            .unwrap_or(".".as_ref()),
    )
    .unwrap();
    let file = dir.join(path.file_name().unwrap());

    eframe::run_native(
        "3MF viewer",
        eframe::NativeOptions {
            wgpu_options: render::wgpu_options(),
            ..Default::default()
        },
        Box::new(move |cc| {
            // Monospaced text everywhere in the UI.
            cc.egui_ctx
                .all_styles_mut(|s| s.override_text_style = Some(egui::TextStyle::Monospace));
            let rs = cc.wgpu_render_state.as_ref().unwrap();
            let renderer = Renderer::new(rs, &mesh.data, &mesh.axes);
            let msaa_supported = renderer.msaa_supported;
            rs.renderer.write().callback_resources.insert(renderer);
            egui_extras::install_image_loaders(&cc.egui_ctx);
            // Live reload: the debouncer coalesces bursts of events (a save is several writes) and calls back on its
            // own thread, which parses the file there and hands the result to the UI thread. eframe only paints on
            // demand, so it then requests a repaint: that wakes the event loop, and App::ui picks up the new mesh.
            let (tx, reload) = std::sync::mpsc::channel();
            let ctx = cc.egui_ctx.clone();
            let mut watcher = new_debouncer(
                std::time::Duration::from_millis(200),
                move |res: DebounceEventResult| {
                    let changed = match res {
                        Ok(DebouncedEventBatch::Events(events)) => {
                            events.iter().any(|e| e.path == file)
                        }
                        Ok(_) => true, // Rescan (events were lost) or a future variant: reload to be safe
                        Err(e) => {
                            eprintln!("watch error: {e}");
                            false
                        }
                    };
                    if changed && tx.send(load(&file)).is_ok() {
                        ctx.request_repaint();
                    }
                },
            )
            .unwrap();
            watcher
                .watcher()
                .watch(&dir, RecursiveMode::NonRecursive)
                .unwrap();
            let dist = model.radius / (FOV / 2.0).tan() * 1.1; // frames the model and origin
            let gestures = cc
                .display_handle()
                .ok()
                .and_then(|h| gestures::start(h.as_raw(), cc.egui_ctx.clone()));
            let fixed = Fixed {
                _watcher: watcher,
                reload: Mutex::new(reload),
                icons: Icons::new(),
                axis_colors: axis_colors.map(|c| {
                    let [r, g, b] = c.map(|v| (v * 255.0).round() as u8);
                    egui::Color32::from_rgb(r, g, b)
                }),
                msaa_supported,
                gestures,
            };
            if FIXED.set(fixed).is_err() {
                panic!("FIXED initialized twice");
            }
            Ok(Box::new(App {
                model,
                camera: Camera::new(dist),
                plus: [true; 3],
                home_plus: true,
                config: Configuration {
                    msaa: msaa_supported,
                    ..Default::default()
                },
                fps: None,
                fps_start: 0.0,
                fps_worst_dt: 0.0,
                pointer_down: false,
                arrow_start: [None; 4],
                trackpad_scroll: false,
            }))
        }),
    )
    .unwrap();
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Mat3;

    // The turntable angles of the axis views give the same camera as the original look-from-axis construction.
    #[test]
    fn axis_views_match_look_from_axis() {
        for i in 0..3 {
            for plus in [true, false] {
                let back = Vec3::AXES[i] * if plus { 1.0 } else { -1.0 };
                let up = if i == 2 { Vec3::Y } else { Vec3::Z };
                let expected = Mat3::from_cols(up.cross(back), up, back);
                let got = Mat3::from_quat(axis_view(i, plus).rot());
                assert!(
                    (got - expected)
                        .to_cols_array()
                        .iter()
                        .all(|d| d.abs() < 1e-6),
                    "axis {i} plus {plus}"
                );
            }
        }
    }

    #[test]
    fn wrap_angle_range() {
        use std::f32::consts::PI;
        for a in [-7.0, -PI, -1.0, 0.0, 1.0, PI, 4.0, 10.0] {
            let w = wrap_angle(a);
            assert!(w > -PI && w <= PI, "{a} -> {w}");
            let turns = (w - a) / std::f32::consts::TAU;
            assert!(
                (turns - turns.round()).abs() < 1e-5,
                "{a} -> {w} is not a whole number of turns away"
            );
        }
    }
}
