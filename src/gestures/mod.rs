// One gesture wins each frame; the losing input of that frame is dropped, not kept for later.

use eframe::egui;

#[cfg(not(target_arch = "wasm32"))]
mod wayland;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Gesture {
    None,
    Catch,
    Orbit { delta: egui::Vec2 },
    // zoom: > 1 = closer
    PanZoom { pan: egui::Vec2, zoom: f32 },
    Release,
}

#[derive(Clone, Copy, PartialEq)]
enum Held {
    Drag,
    Scroll, // ends on phase End, which browsers never report
    Pan,
}

pub struct Gestures {
    trackpad_scroll: bool,
    multi_touch_active: bool,
    held: Option<Held>,
    #[cfg(not(target_arch = "wasm32"))]
    wayland: Option<wayland::Listener>,
}

impl Gestures {
    pub fn new(cc: &eframe::CreationContext) -> Self {
        #[cfg(not(target_arch = "wasm32"))]
        let wayland = {
            use raw_window_handle::HasDisplayHandle;
            cc.display_handle()
                .ok()
                .and_then(|h| wayland::start(h.as_raw(), cc.egui_ctx.clone()))
        };
        #[cfg(target_arch = "wasm32")]
        let _ = cc;
        Gestures {
            trackpad_scroll: false,
            multi_touch_active: false,
            held: None,
            #[cfg(not(target_arch = "wasm32"))]
            wayland,
        }
    }

    pub fn update(&mut self, view: &egui::Response) -> Gesture {
        let hovered = view.hovered();
        let (scroll, mut zoom, lifted, pressed, multi_touch, touching) = view.ctx.input(|i| {
            // smooth_scroll_delta goes on for a few frames after the events stop, so remember the latest kind.
            let mut lifted = false;
            for e in &i.events {
                if let egui::Event::MouseWheel { unit, phase, .. } = e {
                    self.trackpad_scroll = *unit == egui::MouseWheelUnit::Point;
                    lifted = self.trackpad_scroll && *phase == egui::TouchPhase::End;
                }
            }
            (
                i.smooth_scroll_delta,
                i.zoom_delta(),
                lifted,
                i.pointer.any_pressed(),
                i.multi_touch(),
                i.any_touches(),
            )
        });
        #[cfg(not(target_arch = "wasm32"))]
        let touched = match &self.wayland {
            Some(w) => {
                zoom *= w.take_zoom();
                w.take_touched()
            }
            None => false,
        };
        #[cfg(target_arch = "wasm32")]
        let touched = false;

        // egui also reports the first finger as a primary drag: ignore it until every finger lifts.
        let second_finger = multi_touch.is_some() && !self.multi_touch_active;
        if multi_touch.is_some() {
            self.multi_touch_active = true;
        } else if !touching {
            self.multi_touch_active = false;
        }
        let primary = view.dragged_by(egui::PointerButton::Primary) && !self.multi_touch_active;
        let secondary = view.dragged_by(egui::PointerButton::Secondary)
            || view.dragged_by(egui::PointerButton::Middle);

        // Like Blender: a trackpad's scroll orbits, a mouse wheel zooms.
        // Browsers apply their own scroll scaling and acceleration on top of the compositor's.
        let trackpad_scale = if cfg!(target_arch = "wasm32") {
            0.5
        } else {
            1.0
        };
        let (orbit_scroll, wheel) = match hovered {
            false => (egui::Vec2::ZERO, 0.0),
            true if self.trackpad_scroll => (scroll * trackpad_scale, 0.0),
            true => (egui::Vec2::ZERO, scroll.y),
        };
        zoom = if hovered {
            zoom * (0.003 * wheel).exp()
        } else {
            1.0
        };

        if second_finger || touched || (hovered && pressed) {
            self.held = None;
            return Gesture::Catch;
        }
        let ended = match self.held {
            Some(Held::Drag) => !primary,
            Some(Held::Scroll) => lifted,
            Some(Held::Pan) => multi_touch.is_none() && !secondary,
            None => false,
        };
        if ended {
            self.held = None;
            return Gesture::Release;
        }
        let (held, gesture) = if let Some(touch) = multi_touch {
            (
                Some(Held::Pan),
                Gesture::PanZoom {
                    pan: touch.translation_delta,
                    zoom,
                },
            )
        } else if primary {
            (
                Some(Held::Drag),
                Gesture::Orbit {
                    delta: view.drag_delta(),
                },
            )
        } else if orbit_scroll != egui::Vec2::ZERO {
            (
                Some(Held::Scroll),
                Gesture::Orbit {
                    delta: orbit_scroll,
                },
            )
        } else if secondary {
            (
                Some(Held::Pan),
                Gesture::PanZoom {
                    pan: view.drag_delta(),
                    zoom,
                },
            )
        } else {
            (
                self.held,
                Gesture::PanZoom {
                    pan: egui::Vec2::ZERO,
                    zoom,
                },
            )
        };
        self.held = held;
        match gesture {
            Gesture::Orbit { delta } if delta == egui::Vec2::ZERO => Gesture::None,
            Gesture::PanZoom { pan, zoom } if pan == egui::Vec2::ZERO && zoom == 1.0 => {
                Gesture::None
            }
            g => g,
        }
    }
}
