// Pointer gestures: turns egui's input, and on Wayland the trackpad gestures winit does not report, into one camera
// gesture per frame. It knows nothing of the app (no camera, model or speeds) and uses nothing from this crate, only
// the input: what the user did, in screen points and zoom factors.
//
// Only one gesture wins each frame, in this order: Catch, Release, two-finger touch, orbit (primary drag, trackpad
// scroll), pan or zoom (secondary or middle drag, mouse wheel, pinch). The losing input of that frame is dropped, not
// kept for later; it is only that frame's small increment.

use eframe::egui;

#[cfg(not(target_arch = "wasm32"))]
mod wayland;

// ln of the zoom factor per point of mouse wheel scroll.
const WHEEL_ZOOM: f32 = 0.003;
// Browsers report larger trackpad scroll deltas than winit gets from the compositor for the same finger travel (they
// apply their own scroll scaling and acceleration on top), so trackpad scroll is scaled down there to feel the same.
const TRACKPAD_SCALE: f32 = if cfg!(target_arch = "wasm32") {
    0.5
} else {
    1.0
};

// What the pointer input did to the view this frame. Exactly one per frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Gesture {
    // Nothing to do.
    None,
    // Stop the motion: a press in the view, a second finger landing on a touchscreen, or fingers touching down on the
    // touchpad (Wayland).
    Catch,
    // Rotate by `delta` points: a primary drag, one finger on a touchscreen, or a two-finger trackpad scroll.
    Orbit { delta: egui::Vec2 },
    // Pan by `pan` points and zoom by the factor `zoom` (> 1 = closer, 1 = none): a secondary or middle drag, two
    // fingers on a touchscreen, a mouse wheel, or a trackpad pinch.
    PanZoom { pan: egui::Vec2, zoom: f32 },
    // The orbit or pan in progress ended: a button or finger lifted, or a trackpad scroll ended.
    Release,
}

// The kind of orbit or pan in progress; each ends in its own way.
#[derive(Clone, Copy, PartialEq)]
enum Held {
    Drag,   // primary drag or one finger: ends when the drag does
    Scroll, // trackpad scroll: ends when the fingers lift (phase End; browsers never report it)
    Pan,    // secondary or middle drag, or two fingers: ends when neither is left
}

pub struct Gestures {
    trackpad_scroll: bool, // the latest scroll came from a trackpad (point deltas): orbit instead of zoom
    touch_gesture: bool,   // a second finger landed and not every finger has lifted since
    held: Option<Held>,    // the orbit or pan in progress, which a Release ends
    #[cfg(not(target_arch = "wasm32"))]
    wayland: Option<wayland::Listener>, // None on X11 and macOS, or if the compositor lacks the protocol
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
            touch_gesture: false,
            held: None,
            #[cfg(not(target_arch = "wasm32"))]
            wayland,
        }
    }

    // The gesture of this frame on `view`, the response of the full-window 3D view (sensing drags).
    pub fn update(&mut self, view: &egui::Response) -> Gesture {
        let hovered = view.hovered();
        let (scroll, mut zoom, lifted, pressed, multi_touch, touching) = view.ctx.input(|i| {
            // winit reports wheel notches as line deltas and trackpads as point deltas. egui smooths both into
            // smooth_scroll_delta, which goes on for a few frames after the events stop, so remember which kind the
            // latest event was.
            let mut lifted = false; // a trackpad scroll ended (fingers lifted) this frame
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

        // Touchscreen: one finger orbits, two pan and pinch. egui also reports the first finger as a primary drag, so
        // once a second finger lands that drag is ignored until every finger lifts: the finger left behind after a
        // pinch does not orbit.
        let second_finger = multi_touch.is_some() && !self.touch_gesture;
        if multi_touch.is_some() {
            self.touch_gesture = true;
        } else if !touching {
            self.touch_gesture = false;
        }
        let primary = view.dragged_by(egui::PointerButton::Primary) && !self.touch_gesture;
        let secondary = view.dragged_by(egui::PointerButton::Secondary)
            || view.dragged_by(egui::PointerButton::Middle);

        // Scroll and pinch act only over the view. Like Blender: a trackpad's scroll orbits, a mouse wheel zooms.
        let (orbit_scroll, wheel) = match hovered {
            false => (egui::Vec2::ZERO, 0.0),
            true if self.trackpad_scroll => (scroll * TRACKPAD_SCALE, 0.0),
            true => (egui::Vec2::ZERO, scroll.y),
        };
        zoom = if hovered {
            zoom * (WHEEL_ZOOM * wheel).exp()
        } else {
            1.0
        };

        // Pressing in the view catches it, as does a second finger, or fingers touching down on the touchpad (as
        // they stop kinetic scrolling elsewhere).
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
