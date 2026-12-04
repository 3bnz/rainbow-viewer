use eframe::{egui, egui_glow, glow, glow::HasContext};
use palette::{IntoColor, Oklab, Oklch};
use glam::{Mat3, Quat, Vec3, camera::rh::{proj::opengl, view::look_at_mat4}};
use std::io::Read;

const FOV: f32 = 0.5; // vertical field of view in radians; ortho uses the same visible height at the target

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
    // Camera: orientation maps camera space (x right, y up, z back) to world; eye = target + rot * z * dist.
    rot: Quat,
    target: Vec3,
    dist: f32,
    ortho: bool,
    plus: [bool; 3],
    lightness: f32,
    lit: bool,
    chroma: f32,
    transparency: f32,
    peels: i32,
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        // Buttons float on a higher layer, so they draw and take input above the full-window 3D view.
        egui::Area::new("buttons".into()).fixed_pos(egui::pos2(8.0, 8.0)).show(ui.ctx(), |ui| {
            ui.horizontal(|ui| {
                let size = egui::Vec2::splat(ui.spacing().interact_size.y);
                // Reset: three lines through the center, 60° apart.
                let response = ui.add(egui::Button::new("").min_size(size)).on_hover_text("Reset view");
                let (c, len) = (response.rect.center(), response.rect.shrink(5.0).height() / 2.0);
                let stroke = ui.style().interact(&response).fg_stroke;
                for k in 0..3 {
                    let d = egui::Vec2::angled(std::f32::consts::FRAC_PI_2 + k as f32 * std::f32::consts::FRAC_PI_3) * len;
                    ui.painter().line_segment([c - d, c + d], stroke);
                }
                if response.clicked() {
                    (self.rot, self.target, self.dist) = default_camera(self.center, self.radius);
                    self.ortho = false;
                }

                // Each axis button shows the view it last set (+ first) and is highlighted while the camera
                // still has exactly that orientation; clicking it again switches to the opposite side.
                for i in 0..3 {
                    let matches = self.rot.dot(axis_view(i, self.plus[i])).abs() > 0.99999;
                    let label = format!("{}{}", if self.plus[i] { "+" } else { "-" }, ["X", "Y", "Z"][i]);
                    if ui.add(egui::Button::new(label).selected(matches)).clicked() {
                        if matches {
                            self.plus[i] = !self.plus[i];
                        }
                        self.rot = axis_view(i, self.plus[i]);
                        self.ortho = true;
                    }
                }

                // Projection toggle shows the current mode as a hash symbol: flat for orthographic, and for
                // perspective narrowed towards the top like a grid on the floor seen at an angle.
                let response = ui.add(egui::Button::new("").min_size(size)).on_hover_text(if self.ortho { "Orthographic" } else { "Perspective" });
                if response.clicked() {
                    self.ortho = !self.ortho;
                }
                let r = response.rect.shrink(5.0);
                let stroke = ui.style().interact(&response).fg_stroke;
                let top_scale = if self.ortho { 1.0 } else { 0.5 };
                // u, v in 0..=1 across the hash; v = 0 is the top. Rows narrow linearly from bottom to top.
                let at = |u: f32, v: f32| {
                    let scale = top_scale + (1.0 - top_scale) * v;
                    egui::pos2(r.center().x + (u - 0.5) * r.width() * scale, r.top() + v * r.height())
                };
                for t in [1.0 / 3.0, 2.0 / 3.0] {
                    ui.painter().line_segment([at(t, 0.0), at(t, 1.0)], stroke);
                    ui.painter().line_segment([at(0.0, t), at(1.0, t)], stroke);
                }

                let settings = egui::Id::new("settings");
                let response = ui.add(egui::Button::new("⚙").selected(egui::Popup::is_id_open(ui.ctx(), settings)));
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
            // Half of the visible height at the target; FOV applies to the narrower window side.
            let h = self.dist * (FOV / 2.0).tan() / aspect.min(1.0);
            let delta = response.drag_delta();
            if response.dragged_by(egui::PointerButton::Primary) {
                // Turntable orbit: yaw around world Z, pitch around the camera's right axis.
                self.rot = Quat::from_rotation_z(-delta.x * 0.008) * self.rot * Quat::from_rotation_x(-delta.y * 0.008);
            } else if response.dragged_by(egui::PointerButton::Secondary) || response.dragged_by(egui::PointerButton::Middle) {
                self.target -= self.rot * Vec3::new(delta.x, -delta.y, 0.0) * 2.0 * h / rect.height();
            }
            if response.hovered() {
                let (scroll, pinch) = ui.input(|i| (i.smooth_scroll_delta.y, i.zoom_delta()));
                self.dist *= (-scroll * 0.003).exp() / pinch;
            }

            let view = look_at_mat4(self.target + self.rot * Vec3::Z * self.dist, self.target, self.rot * Vec3::Y);
            let far = self.dist + self.radius * 10.0;
            let proj = if self.ortho {
                opengl::orthographic(-h * aspect, h * aspect, -h, h, -far, far)
            } else {
                opengl::perspective(2.0 * (h / self.dist).atan(), aspect, self.dist * 0.01, far)
            };
            let mvp = proj * view;
            let light = self.rot * Vec3::new(0.3, 0.5, 1.0).normalize();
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
            for i in 0..3 {
                let color = [egui::Color32::from_rgb(255, 51, 51), egui::Color32::from_rgb(51, 255, 51), egui::Color32::from_rgb(77, 128, 255)][i];
                for v in [self.bounds[0][i], self.bounds[1][i]] {
                    let clip = mvp * (Vec3::AXES[i] * v).extend(1.0);
                    if clip.w > 0.0 {
                        let pos = rect.center() + egui::vec2(clip.x / clip.w * rect.width(), -clip.y / clip.w * rect.height()) / 2.0;
                        ui.painter().circle_filled(pos, 4.0, color);
                        ui.painter().text(pos + egui::vec2(6.0, -4.0), egui::Align2::LEFT_BOTTOM, format!("{v:.2}"), egui::FontId::monospace(14.0), color);
                    }
                }
            }
        }
    }

    fn clear_color(&self, _visuals: &egui::Visuals) -> [f32; 4] {
        [0.0, 0.0, 0.0, 1.0]
    }
}

// Camera sits on axis i (positive or negative side) looking at the target; Z is up except for Z views, where Y is up.
fn axis_view(i: usize, plus: bool) -> Quat {
    let back = Vec3::AXES[i] * if plus { 1.0 } else { -1.0 };
    let up = if i == 2 { Vec3::Y } else { Vec3::Z };
    Quat::from_mat3(&Mat3::from_cols(up.cross(back), up, back))
}

fn default_camera(center: Vec3, radius: f32) -> (Quat, Vec3, f32) {
    // Tilt 45° above the XY plane, then turn so the camera sits in the +X+Y quadrant (azimuth 45°):
    // +X, +Y and +Z all point towards the viewer.
    let rot = Quat::from_rotation_z(3.0 * std::f32::consts::FRAC_PI_4) * Quat::from_rotation_x(std::f32::consts::FRAC_PI_4);
    (rot, center, radius / (FOV / 2.0).tan() * 1.1)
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
    // Camera framing covers the model and the origin.
    let (center, radius) = ((lo.min(Vec3::ZERO) + hi.max(Vec3::ZERO)) / 2.0, (hi.max(Vec3::ZERO) - lo.min(Vec3::ZERO)).length() / 2.0);
    // Effectively infinite axis lines through the origin; zero normal marks them unlit.
    for i in 0..3 {
        for end in [-1e4, 1e4] {
            data.extend((Vec3::AXES[i] * radius * end).to_array().into_iter().chain([0.0; 3]).chain([[1.0, 0.2, 0.2], [0.2, 1.0, 0.2], [0.3, 0.5, 1.0]][i]));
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
            let (rot, target, dist) = default_camera(center, radius);
            Ok(Box::new(App { gl, tri_count, center, radius, bounds: [lo, hi], rot, target, dist, ortho: false, plus: [true; 3], lightness: 0.7, lit: true, chroma: 0.15, transparency: 0.6, peels: 8 }))
        }),
    )
    .unwrap();
}
