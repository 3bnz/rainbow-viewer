use glam::{Quat, Vec2, Vec3};
use std::ops::{Add, Mul, Sub};

const MOMENTUM_DECAY: f32 = 4.0;
const MOMENTUM_STALE: f64 = 0.08;
const SPRING_K: f32 = 15.0;
// Below 1 overshoots once: 0.75 gives about 3%, settling in about 0.5 s.
const VIEW_DAMPING: f32 = 0.75;

// Turntable: yaw around world Z, then pitch (0 = looking straight down, pi = straight up), no roll. Also
// serves as a velocity and as a difference between views.
#[derive(Clone, Copy, PartialEq, Default)]
pub struct View {
    pub yaw: f32,
    pub pitch: f32,
    pub pan: Vec2,
    pub log_dist: f32,
}

impl Add for View {
    type Output = View;
    fn add(self, o: View) -> View {
        View {
            yaw: self.yaw + o.yaw,
            pitch: self.pitch + o.pitch,
            pan: self.pan + o.pan,
            log_dist: self.log_dist + o.log_dist,
        }
    }
}

impl Sub for View {
    type Output = View;
    fn sub(self, o: View) -> View {
        self + o * -1.0
    }
}

impl Mul<f32> for View {
    type Output = View;
    fn mul(self, s: f32) -> View {
        View {
            yaw: self.yaw * s,
            pitch: self.pitch * s,
            pan: self.pan * s,
            log_dist: self.log_dist * s,
        }
    }
}

impl View {
    pub fn rot(&self) -> Quat {
        Quat::from_rotation_z(self.yaw) * Quat::from_rotation_x(self.pitch)
    }

    pub fn dist(&self) -> f32 {
        self.log_dist.exp()
    }

    pub fn target(&self, center: Vec3) -> Vec3 {
        center + self.rot() * self.pan.extend(0.0)
    }

    pub fn wrapped(self) -> View {
        View {
            yaw: wrap_angle(self.yaw),
            pitch: wrap_angle(self.pitch),
            ..self
        }
    }

    fn delta(self, to: View) -> View {
        (self - to).wrapped()
    }

    fn size(&self, model_radius: f32) -> f32 {
        let p = self.pan / model_radius.max(1e-6);
        (self.yaw.powi(2) + self.pitch.powi(2) + p.length_squared() + self.log_dist.powi(2)).sqrt()
    }

    fn interpolate(self, vel: View, to: View, dt: f32) -> (View, View) {
        let (x, v) = spring_step(self.delta(to), vel, VIEW_DAMPING, dt);
        ((to + x).wrapped(), v)
    }

    fn coast(self, vel: View, dt: f32) -> (View, View) {
        let decay = (-MOMENTUM_DECAY * dt).exp();
        (
            (self + vel * ((1.0 - decay) / MOMENTUM_DECAY)).wrapped(),
            vel * decay,
        )
    }

    // Camera back direction: (sin yaw sin pitch, -cos yaw sin pitch, cos pitch).
    pub fn axis(i: usize, plus: bool, log_dist: f32) -> View {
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
            log_dist,
        }
    }

    // plus: positive axes towards the camera.
    pub fn home(plus: bool, log_dist: f32) -> View {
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
            log_dist,
        }
    }
}

fn wrap_angle(a: f32) -> f32 {
    use std::f32::consts::{PI, TAU};
    // Untouched when in range: the arithmetic below rounds, and views compare exactly.
    if a > -PI && a <= PI {
        return a;
    }
    let w = (a + PI).rem_euclid(TAU) - PI;
    if w <= -PI { w + TAU } else { w }
}

// Closed-form step of the damped spring x'' = -k^2 x - 2 zeta k x' towards 0, so the motion is the same at any
// frame rate.
fn spring_step<T>(x: T, v: T, zeta: f32, dt: f32) -> (T, T)
where
    T: Copy + Add<Output = T> + Sub<Output = T> + Mul<f32, Output = T>,
{
    let k = SPRING_K;
    let e = (-zeta * k * dt).exp();
    if zeta >= 1.0 {
        let c = v + x * k;
        return ((x + c * dt) * e, (v - c * (k * dt)) * e);
    }
    let wd = k * (1.0 - zeta * zeta).sqrt();
    let (sin, cos) = (wd * dt).sin_cos();
    let x1 = (x * cos + (v + x * (zeta * k)) * (sin / wd)) * e;
    let v1 = (v * cos - (x * (k * k) + v * (zeta * k)) * (sin / wd)) * e;
    (x1, v1)
}

#[derive(Clone, Copy, PartialEq)]
pub enum Projection {
    Perspective,
    Orthographic,
}

impl Projection {
    pub fn toggled(self) -> Projection {
        match self {
            Projection::Perspective => Projection::Orthographic,
            Projection::Orthographic => Projection::Perspective,
        }
    }

    fn mix(self) -> f32 {
        match self {
            Projection::Perspective => 0.0,
            Projection::Orthographic => 1.0,
        }
    }
}

// Springs between projections: mix 0 is perspective, 1 orthographic, and it may overshoot either.
pub struct ProjectionBlend {
    pub goal: Projection,
    pub mix: f32,
    velocity: f32,
}

impl ProjectionBlend {
    fn new(projection: Projection) -> Self {
        ProjectionBlend {
            goal: projection,
            mix: projection.mix(),
            velocity: 0.0,
        }
    }

    // Returns whether it is still moving.
    fn advance(&mut self, dt: f32) -> bool {
        let goal = self.goal.mix();
        let (x, v) = spring_step(self.mix - goal, self.velocity, VIEW_DAMPING, dt);
        (self.mix, self.velocity) = if x.abs() < 1e-4 && v.abs() < 1e-3 {
            (goal, 0.0)
        } else {
            (goal + x, v)
        };
        self.mix != goal
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Motion {
    Free,
    Held(Input),
    Spring(View),
}

#[derive(Clone, Copy, PartialEq)]
pub enum Input {
    Pointer,
    Keys,
}

pub struct Camera {
    pub current: View,
    pub projection: ProjectionBlend,
    velocity: View,
    motion: Motion,
    last_frame: f64,
    was_animating: bool,
    input_rate: View,
    last_input: f64,
}

impl Camera {
    pub fn new(view: View, projection: Projection) -> Self {
        Camera {
            current: view,
            projection: ProjectionBlend::new(projection),
            velocity: View::default(),
            motion: Motion::Free,
            last_frame: 0.0,
            was_animating: false,
            input_rate: View::default(),
            last_input: f64::NEG_INFINITY,
        }
    }

    pub fn goal(&self) -> View {
        match self.motion {
            Motion::Spring(to) => to,
            _ => self.current,
        }
    }

    pub fn heading_to(&self, view: View, projection: Projection) -> bool {
        self.goal() == view && self.projection.goal == projection
    }

    pub fn animate_to(&mut self, to: View, projection: Projection, now: f64) {
        if matches!(self.motion, Motion::Held(_)) && now - self.last_input > MOMENTUM_STALE {
            self.velocity = View::default();
        }
        self.motion = Motion::Spring(to);
        self.projection.goal = projection;
    }

    pub fn move_by(&mut self, input: Input, d: View, now: f64) {
        self.current = (self.current + d).wrapped();
        let dt = (now - self.last_input) as f32;
        if dt > MOMENTUM_STALE as f32 {
            self.input_rate = View::default();
        } else if dt > 0.0 {
            let a = 1.0 - (-dt / 0.05).exp();
            self.input_rate = self.input_rate + (d * (1.0 / dt) - self.input_rate) * a;
        }
        self.last_input = now;
        self.velocity = self.input_rate;
        self.motion = Motion::Held(input);
    }

    // Orbits at a steady rate while keys are held, counted from `since` or the last frame, whichever is later.
    pub fn hold_keys(&mut self, rate: View, since: f64, now: f64) {
        let dt = (now - self.last_frame.max(since)).max(0.0) as f32;
        self.current = (self.current + rate * dt).wrapped();
        self.velocity = rate;
        self.last_input = now;
        self.motion = Motion::Held(Input::Keys);
    }

    pub fn nudge(&mut self, d: View) {
        self.current = (self.current + d).wrapped();
        if let Motion::Spring(to) = &mut self.motion {
            *to = (*to + d).wrapped();
        }
    }

    // Like grabbing a spinning globe: spring to rest a little ahead instead of stopping dead.
    pub fn catch(&mut self) {
        if matches!(self.motion, Motion::Spring(_)) || self.velocity != View::default() {
            self.motion =
                Motion::Spring((self.current + self.velocity * (1.0 / SPRING_K)).wrapped());
        }
    }

    pub fn release(&mut self, input: Input, now: f64) {
        if self.motion == Motion::Held(input) {
            self.motion = Motion::Free;
            if now - self.last_input > MOMENTUM_STALE {
                self.velocity = View::default();
            }
        }
    }

    // Returns whether another frame is needed.
    pub fn advance(&mut self, now: f64, model_radius: f32) -> bool {
        // Frames are on demand, so the previous one may be seconds old: starting from rest the first step is zero.
        let dt = if self.was_animating {
            (now - self.last_frame) as f32
        } else {
            0.0
        };
        self.last_frame = now;
        let rest = View::default();
        match self.motion {
            Motion::Spring(to) => {
                let (view, vel) = self.current.interpolate(self.velocity, to, dt);
                if view.delta(to).size(model_radius) < 1e-4 && vel.size(model_radius) < 1e-3 {
                    // Land exactly, so view buttons compare equal.
                    (self.current, self.velocity, self.motion) = (to, rest, Motion::Free);
                } else {
                    (self.current, self.velocity) = (view, vel);
                }
            }
            Motion::Free => {
                let (view, vel) = self.current.coast(self.velocity, dt);
                self.current = view;
                self.velocity = if vel.size(model_radius) < 0.15 {
                    rest
                } else {
                    vel
                };
            }
            Motion::Held(_) => {}
        }
        let blending = self.projection.advance(dt);
        self.was_animating = matches!(self.motion, Motion::Spring(_) | Motion::Held(Input::Keys))
            || (self.motion == Motion::Free && self.velocity != rest)
            || blending;
        self.was_animating
    }
}
