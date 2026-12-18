use palette::{IntoColor, Oklch, Srgb};
use std::fmt::Write;

// Axis direction colors: gamma-encoded sRGB, order +X -X +Y -Y +Z -Z.
fn main() {
    let mut src = String::from("pub const AXIS_COLORS: [[f32; 3]; 6] = [\n");
    for hue in [29.0, 209.0, 149.0, 329.0, 269.0, 89.0] {
        let c: Srgb = Oklch::new(0.6, 0.1, hue).into_color();
        let [r, g, b] = [c.red, c.green, c.blue].map(|v| v.clamp(0.0, 1.0));
        writeln!(src, "    [{r:?}, {g:?}, {b:?}],").unwrap();
    }
    src.push_str("];\n");
    let out = std::path::Path::new(&std::env::var("OUT_DIR").unwrap()).join("axis_colors.rs");
    std::fs::write(out, src).unwrap();
    println!("cargo::rerun-if-changed=build.rs");
}
