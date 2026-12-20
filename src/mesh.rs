use crate::colors::{Direction, axis_color};
use glam::Vec3;
use palette::Srgb;
use std::io::Read;

// data: position and normal per vertex; axes: both ends and the color per half-axis.
pub struct Mesh {
    pub data: Vec<f32>,
    pub axes: Vec<f32>,
    pub model: Model,
}

#[derive(Clone, Copy)]
pub struct Model {
    pub tri_count: i32,
    pub bounds: [Vec3; 2],
    pub center: Vec3, // of the box spanning the model and the origin
    pub radius: f32,
}

// From the bytes of a 3MF file.
impl TryFrom<&[u8]> for Mesh {
    type Error = String;

    fn try_from(bytes: &[u8]) -> Result<Mesh, String> {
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
        let (center, radius) = (
            (lo.min(Vec3::ZERO) + hi.max(Vec3::ZERO)) / 2.0,
            (hi.max(Vec3::ZERO) - lo.min(Vec3::ZERO)).length() / 2.0,
        );
        let axes = Direction::ALL
            .into_iter()
            .enumerate()
            .flat_map(|(j, direction)| {
                let sign = if direction.positive { 1.0 } else { -1.0 };
                let end = Vec3::AXES[j / 2] * radius * 3.0 * sign;
                let color: Srgb = axis_color(direction);
                [Vec3::ZERO, end]
                    .into_iter()
                    .flat_map(|p| p.to_array())
                    .chain([color.red, color.green, color.blue])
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
}
