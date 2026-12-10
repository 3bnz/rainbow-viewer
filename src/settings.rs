// Display settings: the user-adjustable Configuration and the panel that edits it (shown in the eye button's popup).

use eframe::egui;

// User-adjustable display settings, edited in the settings panel.
pub struct Configuration {
    pub show_axes: bool,
    pub show_mesh: bool,       // white triangle edges over the faces
    pub show_dimensions: bool, // min/max dots and coordinates on the axes
    pub shadow: f32, // shading strength: 0 = flat colors .. 1 = faces turned away from the light go fully black
    pub lightness: f32,
    pub chroma: f32,
    pub opacity: f32,
    pub peels: i32,
    pub msaa: bool, // 4× multisampling of the 3D view (peeled per sample)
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

// Contents of the settings popup. The statistics (frame rate, triangle count) are read-only.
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
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}
