use palette::{Clamp, IntoColor, Oklch};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Axis {
    X,
    Y,
    Z,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Direction {
    pub axis: Axis,
    pub positive: bool,
}

impl Direction {
    pub const ALL: [Direction; 6] = {
        const fn d(axis: Axis, positive: bool) -> Direction {
            Direction { axis, positive }
        }
        [
            d(Axis::X, true),
            d(Axis::X, false),
            d(Axis::Y, true),
            d(Axis::Y, false),
            d(Axis::Z, true),
            d(Axis::Z, false),
        ]
    };
}

pub fn color<C>(direction: Direction, lightness: f32, chroma: f32) -> C
where
    Oklch: IntoColor<C>,
    C: Clamp,
{
    let hue = match (direction.axis, direction.positive) {
        (Axis::X, true) => 29.0,
        (Axis::X, false) => 209.0,
        (Axis::Y, true) => 149.0,
        (Axis::Y, false) => 329.0,
        (Axis::Z, true) => 269.0,
        (Axis::Z, false) => 89.0,
    };
    Oklch::new(lightness, chroma, hue).into_color().clamp()
}

pub fn axis_color<C>(direction: Direction) -> C
where
    Oklch: IntoColor<C>,
    C: Clamp,
{
    color(direction, 0.6, 0.1)
}
