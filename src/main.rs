use eframe::{egui, egui_glow, glow, glow::HasContext};
use palette::{IntoColor, Oklab, Oklch};
use glam::{Mat3, Quat, Vec3, camera::rh::{proj::opengl, view::look_at_mat4}};
use std::io::Read;

const FOV: f32 = 0.5; // vertical field of view in radians; ortho uses the same visible height at the target

struct App {
    program: glow::Program,
    vao: glow::VertexArray,
    tri_count: i32,
    center: Vec3,
    radius: f32,
    // Camera: orientation maps camera space (x right, y up, z back) to world; eye = target + rot * z * dist.
    rot: Quat,
    target: Vec3,
    dist: f32,
    ortho: bool,
    plus: [bool; 3],
    lightness: f32,
    lit: bool,
    chroma: f32,
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        // Buttons float on a higher layer, so they draw and take input above the full-window 3D view.
        egui::Area::new("buttons".into()).fixed_pos(egui::pos2(8.0, 8.0)).show(ui.ctx(), |ui| {
            ui.horizontal(|ui| {
                if ui.button(if self.ortho { "Orthographic" } else { "Perspective" }).clicked() {
                    self.ortho = !self.ortho;
                }
                for i in 0..3 {
                    let sign = if self.plus[i] { 1.0 } else { -1.0 };
                    if ui.button(format!("{}{}", if self.plus[i] { "+" } else { "-" }, ["X", "Y", "Z"][i])).clicked() {
                        // Camera sits on the chosen axis looking at the target; Z is up except for Z views, where Y is up.
                        let back = Vec3::AXES[i] * sign;
                        let up = if i == 2 { Vec3::Y } else { Vec3::Z };
                        self.rot = Quat::from_mat3(&Mat3::from_cols(up.cross(back), up, back));
                        self.ortho = true;
                        self.plus[i] = !self.plus[i];
                    }
                }
                ui.checkbox(&mut self.lit, "Light");
                ui.add(egui::Slider::new(&mut self.lightness, 0.0..=1.0).text("Lightness"));
                ui.add(egui::Slider::new(&mut self.chroma, 0.0..=0.37).text("Chroma"));
                if ui.button("Reset").clicked() {
                    (self.rot, self.target, self.dist) = default_camera(self.center, self.radius);
                }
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
            let (program, vao, tri_count, lit) = (self.program, self.vao, self.tri_count, self.lit as i32 as f32);
            ui.painter().add(egui::PaintCallback {
                rect,
                callback: std::sync::Arc::new(egui_glow::CallbackFn::new(move |_info, painter| unsafe {
                    let gl = painter.gl();
                    gl.enable(glow::DEPTH_TEST);
                    gl.enable(glow::DEPTH_CLAMP); // don't clip the "infinite" axes at the near/far planes
                    gl.clear(glow::DEPTH_BUFFER_BIT); // scissored to this rect by egui_glow
                    gl.use_program(Some(program));
                    gl.uniform_matrix_4_f32_slice(gl.get_uniform_location(program, "u_mvp").as_ref(), false, &mvp.to_cols_array());
                    gl.uniform_3_f32_slice(gl.get_uniform_location(program, "u_light").as_ref(), &light.to_array());
                    gl.uniform_3_f32_slice(gl.get_uniform_location(program, "u_lab").as_ref(), &labs);
                    gl.uniform_1_f32(gl.get_uniform_location(program, "u_lit").as_ref(), lit);
                    gl.bind_vertex_array(Some(vao));
                    gl.draw_arrays(glow::TRIANGLES, 0, tri_count * 3);
                    gl.draw_arrays(glow::LINES, tri_count * 3, 6);
                    gl.disable(glow::DEPTH_CLAMP);
                    gl.disable(glow::DEPTH_TEST);
                })),
            });
        }
    }

    fn clear_color(&self, _visuals: &egui::Visuals) -> [f32; 4] {
        [0.0, 0.0, 0.0, 1.0]
    }
}

fn default_camera(center: Vec3, radius: f32) -> (Quat, Vec3, f32) {
    (Quat::from_rotation_z(-0.6) * Quat::from_rotation_x(1.1), center, radius / (FOV / 2.0).tan() * 1.1)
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
    let (mut lo, mut hi) = (Vec3::ZERO, Vec3::ZERO); // bounds include the origin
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
    let (center, radius) = ((lo + hi) / 2.0, (hi - lo).length() / 2.0);
    // Effectively infinite axis lines through the origin; zero normal marks them unlit.
    for i in 0..3 {
        for end in [-1e4, 1e4] {
            data.extend((Vec3::AXES[i] * radius * end).to_array().into_iter().chain([0.0; 3]).chain([[1.0, 0.2, 0.2], [0.2, 1.0, 0.2], [0.3, 0.5, 1.0]][i]));
        }
    }

    let options = eframe::NativeOptions { depth_buffer: 24, ..Default::default() };
    eframe::run_native(
        "3MF viewer",
        options,
        Box::new(move |cc| unsafe {
            let gl = cc.gl.as_ref().unwrap();
            let program = gl.create_program().unwrap();
            for (kind, src) in [
                (glow::VERTEX_SHADER, "layout(location=0) in vec3 p; layout(location=1) in vec3 n; layout(location=2) in vec3 c;
                    uniform mat4 u_mvp; out vec3 v_n; out vec3 v_c;
                    void main() { gl_Position = u_mvp * vec4(p, 1.0); v_n = n; v_c = c; }"),
                // Model faces: blend the direction colors in Oklab by the squared normal components (they sum to 1),
                // shade by scaling the Oklab color, then convert Oklab -> linear sRGB -> sRGB. Zero normal = unlit axis line.
                (glow::FRAGMENT_SHADER, "in vec3 v_n; in vec3 v_c; uniform vec3 u_light; uniform vec3 u_lab[6]; uniform float u_lit; out vec4 color;
                    void main() {
                        if (length(v_n) == 0.0) { color = vec4(v_c, 1.0); return; }
                        vec3 n = normalize(v_n), w = n * n;
                        vec3 lab = w.x * (n.x > 0.0 ? u_lab[0] : u_lab[3]) + w.y * (n.y > 0.0 ? u_lab[1] : u_lab[4]) + w.z * (n.z > 0.0 ? u_lab[2] : u_lab[5]);
                        lab *= mix(1.0, 0.3 + 0.7 * abs(dot(n, u_light)), u_lit); // u_lit = 0 shows the unshaded colors
                        vec3 lms = mat3(1.0, 1.0, 1.0, 0.3963377774, -0.1055613458, -0.0894841775, 0.2158037573, -0.0638541728, -1.2914855480) * lab;
                        vec3 rgb = mat3(4.0767416621, -1.2684380046, -0.0041960863, -3.3077115913, 2.6097574011, -0.7034186147, 0.2309699292, -0.3413193965, 1.7076147010) * (lms * lms * lms);
                        rgb = clamp(rgb, 0.0, 1.0);
                        color = vec4(mix(rgb * 12.92, 1.055 * pow(rgb, vec3(1.0 / 2.4)) - 0.055, step(0.0031308, rgb)), 1.0);
                    }"),
            ] {
                let shader = gl.create_shader(kind).unwrap();
                gl.shader_source(shader, &format!("#version 330 core\n{src}"));
                gl.compile_shader(shader);
                assert!(gl.get_shader_compile_status(shader), "{}", gl.get_shader_info_log(shader));
                gl.attach_shader(program, shader);
            }
            gl.link_program(program);
            assert!(gl.get_program_link_status(program), "{}", gl.get_program_info_log(program));
            let vao = gl.create_vertex_array().unwrap();
            gl.bind_vertex_array(Some(vao));
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(gl.create_buffer().unwrap()));
            gl.buffer_data_u8_slice(glow::ARRAY_BUFFER, &data.iter().flat_map(|f| f.to_ne_bytes()).collect::<Vec<u8>>(), glow::STATIC_DRAW);
            for i in 0..3 {
                gl.enable_vertex_attrib_array(i);
                gl.vertex_attrib_pointer_f32(i, 3, glow::FLOAT, false, 36, i as i32 * 12);
            }
            gl.bind_vertex_array(None);
            let (rot, target, dist) = default_camera(center, radius);
            Ok(Box::new(App { program, vao, tri_count, center, radius, rot, target, dist, ortho: false, plus: [true; 3], lightness: 0.7, lit: true, chroma: 0.15 }))
        }),
    )
    .unwrap();
}
