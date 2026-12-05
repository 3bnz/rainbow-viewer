use eframe::{egui, egui_glow, glow, glow::HasContext};
use palette::{IntoColor, Oklab, Oklch, Srgb};
use glam::{Mat3, Quat, Vec3, camera::rh::{proj::opengl, view::look_at_mat4}};
use std::io::Read;

const FOV: f32 = 0.5; // vertical field of view in radians; ortho uses the same visible height at the target
const ANIM_SECS: f64 = 0.4; // duration of button-triggered camera transitions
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
}

struct App {
    gl: Gl,
    tri_count: i32,
    center: Vec3,
    radius: f32,
    bounds: [Vec3; 2], // model min/max (without the origin)
    // Camera: eye = center + view.offset + view.rot * z * dist. view.ortho is the requested projection.
    view: View,
    dist: f32,
    anim: Option<Anim>, // view transition in progress; cancelled by mouse interaction
    ortho_mix: f32,     // current projection, 0 = perspective .. 1 = orthographic; follows view.ortho over ANIM_SECS
    icons: Icons,
    axis_colors: [egui::Color32; 6], // +X -X +Y -Y +Z -Z, see axis_colors()
    plus: [bool; 3],
    lightness: f32,
    lit: bool,
    chroma: f32,
    transparency: f32,
    peels: i32,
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

// Icon button. The button is exactly the SVG's own size (rasterized at that size × pixels_per_point); the SVGs
// include their padding, so the button adds none. The SVGs are drawn white: unselected, the icon is tinted
// with the widget text color; selected, it stays pure white, on the highlight color if one is given.
fn icon_button(ui: &mut egui::Ui, icon: &egui::Image<'static>, selected: bool, highlight: Option<egui::Color32>, hover: &str) -> egui::Response {
    let image = icon.clone().fit_to_original_size(1.0);
    let mut button = egui::Button::image(image).image_tint_follows_text_color(!selected).selected(selected);
    if let (true, Some(fill)) = (selected, highlight) {
        button = button.fill(fill);
    }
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
    fn view_button(&mut self, ui: &mut egui::Ui, icon: &egui::Image<'static>, highlight: Option<egui::Color32>, hover: &str, target: View, shortcut: bool) -> (bool, bool) {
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
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let now = ui.input(|i| i.time);
        // Keys 1-5 press the buttons in order (Reset, X, Y, Z, projection), unless a text field has focus.
        use egui::Key::*;
        let typing = ui.ctx().egui_wants_keyboard_input();
        let shortcut = ui.input(|i| [Num1, Num2, Num3, Num4, Num5].map(|k| !typing && i.key_pressed(k)));
        // Buttons float on a higher layer, so they draw and take input above the full-window 3D view.
        egui::Area::new("buttons".into()).fixed_pos(egui::pos2(8.0, 8.0)).show(ui.ctx(), |ui| {
            ui.horizontal(|ui| {
                let home = home_view();
                if self.view_button(ui, &self.icons.home.clone(), Some(HIGHLIGHT_GRAY), "Reset view (1)", home, shortcut[0]).1 {
                    self.animate_to(home, now);
                }

                // Each axis button shows the side it last set (+ first); pressing it while that view is active
                // switches to the opposite side.
                for i in 0..3 {
                    let icon = self.icons.axes[i][self.plus[i] as usize].clone();
                    let hover = format!("View from {}{} ({})", if self.plus[i] { "+" } else { "-" }, ["X", "Y", "Z"][i], i + 2);
                    let highlight = self.axis_colors[2 * i + !self.plus[i] as usize];
                    let (active, pressed) = self.view_button(ui, &icon, Some(highlight), &hover, axis_view(i, self.plus[i]), shortcut[i + 1]);
                    if pressed {
                        if active {
                            self.plus[i] = !self.plus[i];
                        }
                        self.animate_to(axis_view(i, self.plus[i]), now);
                    }
                }

                let (icon, hover) = if self.view.ortho { (&self.icons.ortho, "Orthographic (5)") } else { (&self.icons.perspective, "Perspective (5)") };
                if icon_button(ui, icon, false, None, hover).clicked() || shortcut[4] {
                    self.view.ortho = !self.view.ortho;
                }

                let settings = egui::Id::new("settings");
                let response = icon_button(ui, &self.icons.eye, egui::Popup::is_id_open(ui.ctx(), settings), Some(HIGHLIGHT_GRAY), "Display settings");
                egui::Popup::from_toggle_button_response(&response)
                    .id(settings)
                    .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
                    .show(|ui| {
                        ui.checkbox(&mut self.lit, "Light");
                        ui.add(egui::Slider::new(&mut self.lightness, 0.0..=1.0).text("Lightness"));
                        ui.add(egui::Slider::new(&mut self.chroma, 0.0..=0.37).text("Chroma"));
                        ui.add(egui::Slider::new(&mut self.transparency, 0.0..=1.0).text("Transparency"));
                        ui.add(egui::Slider::new(&mut self.peels, 1..=64).text("Peels"));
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
            let (lit, alpha) = (self.lit as i32 as f32, 1.0 - self.transparency);
            ui.painter().add(egui::PaintCallback {
                rect,
                callback: std::sync::Arc::new(egui_glow::CallbackFn::new(move |info, painter| unsafe {
                    let gl = painter.gl();
                    let vp = info.viewport_in_pixels();
                    // (Re)size offscreen targets to the canvas every frame (frames only happen on input).
                    for (tex, internal, format, ty) in [
                        (g.layer, glow::RGBA8, glow::RGBA, glow::UNSIGNED_BYTE),
                        (g.accum, glow::RGBA8, glow::RGBA, glow::UNSIGNED_BYTE),
                        (g.depth[0], glow::DEPTH_COMPONENT32F, glow::DEPTH_COMPONENT, glow::FLOAT),
                        (g.depth[1], glow::DEPTH_COMPONENT32F, glow::DEPTH_COMPONENT, glow::FLOAT),
                    ] {
                        gl.bind_texture(glow::TEXTURE_2D, Some(tex));
                        gl.tex_image_2d(glow::TEXTURE_2D, 0, internal as i32, vp.width_px, vp.height_px, 0, format, ty, glow::PixelUnpackData::Slice(None));
                    }
                    gl.disable(glow::SCISSOR_TEST);
                    gl.enable(glow::DEPTH_CLAMP); // don't clip the "infinite" axes at the near/far planes
                    gl.viewport(0, 0, vp.width_px, vp.height_px);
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
                        gl.uniform_1_f32(gl.get_uniform_location(g.scene, "u_lit").as_ref(), lit);
                        gl.uniform_1_f32(gl.get_uniform_location(g.scene, "u_alpha").as_ref(), alpha);
                        gl.uniform_1_i32(gl.get_uniform_location(g.scene, "u_peel").as_ref(), (i > 0) as i32);
                        gl.bind_texture(glow::TEXTURE_2D, Some(g.depth[(i as usize + 1) % 2]));
                        gl.draw_arrays(glow::TRIANGLES, 0, tri_count * 3);
                        gl.draw_arrays(glow::LINES, tri_count * 3, 6);

                        gl.bind_framebuffer(glow::FRAMEBUFFER, Some(g.accum_fbo));
                        gl.disable(glow::DEPTH_TEST);
                        gl.enable(glow::BLEND);
                        gl.blend_func(glow::ONE_MINUS_DST_ALPHA, glow::ONE); // "under": acc += (1 - acc.a) * layer
                        gl.use_program(Some(g.composite));
                        gl.bind_texture(glow::TEXTURE_2D, Some(g.layer));
                        gl.draw_arrays(glow::TRIANGLES, 0, 3);
                    }
                    // Premultiplied "over" onto egui's framebuffer (black background). The canvas covers the
                    // whole window, so texel coordinates equal window pixel coordinates.
                    gl.bind_framebuffer(glow::FRAMEBUFFER, painter.intermediate_fbo());
                    gl.viewport(vp.left_px, vp.from_bottom_px, vp.width_px, vp.height_px);
                    gl.blend_func(glow::ONE, glow::ONE_MINUS_SRC_ALPHA);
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
            for i in 0..3 {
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

    fn clear_color(&self, _visuals: &egui::Visuals) -> [f32; 4] {
        [0.0, 0.0, 0.0, 1.0]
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

// Default view: tilted 45° above the XY plane and turned so the camera sits in the +X+Y quadrant
// (azimuth 45°): +X, +Y and +Z all point towards the viewer. Perspective, centered on the model.
fn home_view() -> View {
    let rot = Quat::from_rotation_z(3.0 * std::f32::consts::FRAC_PI_4) * Quat::from_rotation_x(std::f32::consts::FRAC_PI_4);
    View { rot, offset: Vec3::ZERO, ortho: false }
}

fn main() {
    let mut xml = String::new();
    zip::ZipArchive::new(std::fs::File::open(std::env::args().nth(1).unwrap_or("model.3mf".into())).unwrap())
        .unwrap()
        .by_name("3D/3dmodel.model")
        .unwrap()
        .read_to_string(&mut xml)
        .unwrap();
    let doc = roxmltree::Document::parse(&xml).unwrap();
    // Flat-shaded vertex buffer: position, normal, color per vertex (3 floats each).
    let mut data: Vec<f32> = Vec::new();
    let (mut lo, mut hi) = (Vec3::INFINITY, Vec3::NEG_INFINITY);
    for mesh in doc.descendants().filter(|n| n.has_tag_name("mesh")) {
        let verts: Vec<Vec3> = mesh
            .descendants()
            .filter(|n| n.has_tag_name("vertex"))
            .map(|n| Vec3::from_array(["x", "y", "z"].map(|a| n.attribute(a).unwrap().parse().unwrap())))
            .collect();
        for n in mesh.descendants().filter(|n| n.has_tag_name("triangle")) {
            let [a, b, c] = ["v1", "v2", "v3"].map(|a| verts[n.attribute(a).unwrap().parse::<usize>().unwrap()]);
            let normal = (b - a).cross(c - a).normalize_or_zero();
            for p in [a, b, c] {
                (lo, hi) = (lo.min(p), hi.max(p));
                data.extend(p.to_array().into_iter().chain(normal.to_array()).chain([0.0; 3]));
            }
        }
    }
    let tri_count = (data.len() / 27) as i32;
    let axis_colors = axis_colors();
    // Camera framing covers the model and the origin.
    let (center, radius) = ((lo.min(Vec3::ZERO) + hi.max(Vec3::ZERO)) / 2.0, (hi.max(Vec3::ZERO) - lo.min(Vec3::ZERO)).length() / 2.0);
    // Effectively infinite axis lines through the origin; zero normal marks them unlit.
    for i in 0..3 {
        for end in [-1e4, 1e4] {
            data.extend((Vec3::AXES[i] * radius * end).to_array().into_iter().chain([0.0; 3]).chain(axis_colors[2 * i]));
        }
    }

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
                    uniform mat4 u_mvp; out vec3 v_n; out vec3 v_c;
                    void main() { gl_Position = u_mvp * vec4(p, 1.0); v_n = n; v_c = c; }",
                // Peeling: discard everything at or in front of the previous layer's depth.
                // Model faces: blend the direction colors in Oklab by the squared normal components (they sum to 1),
                // shade by scaling the Oklab color, then convert Oklab -> linear sRGB -> sRGB, premultiplied by u_alpha.
                // Zero normal = opaque unlit axis line.
                "in vec3 v_n; in vec3 v_c; uniform vec3 u_light; uniform vec3 u_lab[6]; uniform float u_lit; uniform float u_alpha;
                    uniform bool u_peel; uniform sampler2D u_prev; out vec4 color;
                    void main() {
                        if (u_peel && gl_FragCoord.z <= texelFetch(u_prev, ivec2(gl_FragCoord.xy), 0).r) discard;
                        gl_FragDepth = gl_FragCoord.z; // store exactly the value compared above (the fixed-function depth may differ)
                        if (length(v_n) == 0.0) { color = vec4(v_c, 1.0); return; }
                        vec3 n = normalize(v_n), w = n * n;
                        vec3 lab = w.x * (n.x > 0.0 ? u_lab[0] : u_lab[3]) + w.y * (n.y > 0.0 ? u_lab[1] : u_lab[4]) + w.z * (n.z > 0.0 ? u_lab[2] : u_lab[5]);
                        lab *= mix(1.0, 0.3 + 0.7 * abs(dot(n, u_light)), u_lit); // u_lit = 0 shows the unshaded colors
                        vec3 lms = mat3(1.0, 1.0, 1.0, 0.3963377774, -0.1055613458, -0.0894841775, 0.2158037573, -0.0638541728, -1.2914855480) * lab;
                        vec3 rgb = mat3(4.0767416621, -1.2684380046, -0.0041960863, -3.3077115913, 2.6097574011, -0.7034186147, 0.2309699292, -0.3413193965, 1.7076147010) * (lms * lms * lms);
                        rgb = clamp(rgb, 0.0, 1.0);
                        color = vec4(mix(rgb * 12.92, 1.055 * pow(rgb, vec3(1.0 / 2.4)) - 0.055, step(0.0031308, rgb)) * u_alpha, u_alpha);
                    }",
            );
            // Full-screen triangle copying a texture 1:1 by pixel.
            let composite = compile(
                "void main() { gl_Position = vec4(vec2(gl_VertexID & 1, gl_VertexID >> 1) * 4.0 - 1.0, 0.0, 1.0); }",
                "uniform sampler2D u_tex; out vec4 color; void main() { color = texelFetch(u_tex, ivec2(gl_FragCoord.xy), 0); }",
            );
            let vao = gl.create_vertex_array().unwrap();
            gl.bind_vertex_array(Some(vao));
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(gl.create_buffer().unwrap()));
            gl.buffer_data_u8_slice(glow::ARRAY_BUFFER, &data.iter().flat_map(|f| f.to_ne_bytes()).collect::<Vec<u8>>(), glow::STATIC_DRAW);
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
            let gl = Gl { scene, composite, vao, layer_fbo, accum_fbo, layer, accum, depth: [depth0, depth1] };
            egui_extras::install_image_loaders(&cc.egui_ctx);
            let dist = radius / (FOV / 2.0).tan() * 1.1; // frames the model and origin
            Ok(Box::new(App { gl, tri_count, center, radius, bounds: [lo, hi], view: home_view(), dist, anim: None, ortho_mix: 0.0, icons: Icons::new(), axis_colors: axis_colors.map(|c| {
                let [r, g, b] = c.map(|v| (v * 255.0).round() as u8);
                egui::Color32::from_rgb(r, g, b)
            }), plus: [true; 3], lightness: 0.7, lit: true, chroma: 0.15, transparency: 0.35, peels: 8 }))
        }),
    )
    .unwrap();
}
