use eframe::egui;

pub struct Configuration {
    pub show_axes: bool,
    pub show_mesh: bool,
    pub show_dimensions: bool,
    pub shadow: f32,
    pub lightness: f32,
    pub chroma: f32,
    pub opacity: f32,
    pub peels: i32,
    pub msaa: bool,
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

pub fn show(
    ui: &mut egui::Ui,
    config: &mut Configuration,
    msaa_supported: bool,
    fps: Option<f32>,
    tri_count: i32,
) {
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
        if msaa_supported {
            g.row("MSAA", |ui| {
                ui.add(egui::Checkbox::without_text(&mut config.msaa));
            });
        }
        g.row("FPS", |ui| {
            ui.label(fps.map_or("–".to_owned(), |f| format!("{f:.0}")));
        });
        g.row("Triangles", |ui| {
            ui.label(thousands(tri_count as u64));
        });
    });
}

// Rows lay out their controls right to left, so add them rightmost first.
const SETTINGS_WIDTH: f32 = 260.0;

struct Group<'a> {
    ui: &'a mut egui::Ui,
    first: bool,
}

impl Group<'_> {
    fn row(&mut self, label: &str, add_controls: impl FnOnce(&mut egui::Ui)) {
        if !std::mem::take(&mut self.first) {
            self.ui.separator();
        }
        let size = egui::vec2(SETTINGS_WIDTH, 28.0);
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
        ui.add_space(4.0);
        ui.label(egui::RichText::new(title).weak());
    });
    ui.add_space(2.0);
    egui::Frame::new()
        .fill(ui.visuals().faint_bg_color)
        .corner_radius(8)
        .inner_margin(egui::Margin::symmetric(10, 2))
        .show(ui, |ui| {
            ui.set_width(SETTINGS_WIDTH);
            ui.spacing_mut().item_spacing.y = 0.0;
            add_rows(&mut Group { ui, first: true });
        });
}

fn segmented<T: PartialEq, const N: usize>(
    ui: &mut egui::Ui,
    value: &mut T,
    options: [(T, &str); N],
) {
    ui.spacing_mut().item_spacing.x = 4.0;
    for (option, label) in options.into_iter().rev() {
        let button = egui::Button::selectable(*value == option, label)
            .min_size(egui::vec2(ui.spacing().interact_size.x, 0.0));
        if ui.add(button).clicked() {
            *value = option;
        }
    }
}

// egui's Slider would put its value box left of the rail here, so the box is a separate DragValue.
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

fn thousands(n: u64) -> String {
    let digits = n.to_string();
    let mut out = String::new();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}
