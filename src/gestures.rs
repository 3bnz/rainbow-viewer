// Trackpad gestures on Wayland. winit 0.30 reports no touchpad gestures there, so we bind zwp_pointer_gestures_v1
// ourselves on winit's own display connection, with a separate event queue that a background thread dispatches
// (libwayland lets several threads read one connection). The thread records into shared state that the UI thread
// takes each frame:
// - pinch: updates multiply into a zoom factor, the same way egui's zoom_delta() works;
// - hold: fingers coming to rest on the touchpad (libinput's hold gesture), which catches a coasting view.

use std::sync::{Arc, Mutex};

use eframe::egui;
use raw_window_handle::RawDisplayHandle;
use wayland_backend::client::Backend;
use wayland_client::{
    Connection, Dispatch, Proxy, QueueHandle, delegate_noop,
    globals::{GlobalListContents, registry_queue_init},
    protocol::{wl_pointer::WlPointer, wl_registry::WlRegistry, wl_seat},
};
use wayland_protocols::wp::pointer_gestures::zv1::client::{
    zwp_pointer_gesture_hold_v1::{self, ZwpPointerGestureHoldV1},
    zwp_pointer_gesture_pinch_v1::{self, ZwpPointerGesturePinchV1},
    zwp_pointer_gestures_v1::ZwpPointerGesturesV1,
};

struct Shared {
    zoom: f32,     // pinch zoom factor since the last take; 1.0 = no pinch
    touched: bool, // a hold gesture began (fingers touched down) since the last take
}

#[derive(Clone)]
pub struct Gestures(Arc<Mutex<Shared>>);

impl Gestures {
    // Pinch zoom factor since the last call; 1.0 = no pinch.
    pub fn take_zoom(&self) -> f32 {
        std::mem::replace(&mut self.0.lock().unwrap().zoom, 1.0)
    }

    // Whether fingers touched down on the touchpad since the last call.
    pub fn take_touched(&self) -> bool {
        std::mem::take(&mut self.0.lock().unwrap().touched)
    }
}

struct State {
    gestures: ZwpPointerGesturesV1,
    shared: Gestures,
    last_scale: f64, // the protocol's scale is relative to the start of the gesture
    ctx: egui::Context,
}

// Starts listening on a Wayland display; None elsewhere (X11) or if the compositor lacks the protocol.
pub fn start(display: RawDisplayHandle, ctx: egui::Context) -> Option<Gestures> {
    let RawDisplayHandle::Wayland(handle) = display else {
        return None;
    };
    // SAFETY: the display belongs to winit and lives until the process exits; the thread never outlives it.
    let backend = unsafe { Backend::from_foreign_display(handle.display.as_ptr().cast()) };
    let conn = Connection::from_backend(backend);
    let (globals, mut queue) = registry_queue_init::<State>(&conn).ok()?;
    let qh = queue.handle();
    let gestures: ZwpPointerGesturesV1 = globals.bind(&qh, 1..=3, ()).ok()?;
    // Each seat announces its capabilities on bind; gesture objects are created per pointer (see Dispatch below).
    for global in globals
        .contents()
        .clone_list()
        .into_iter()
        .filter(|g| g.interface == "wl_seat")
    {
        globals.registry().bind::<wl_seat::WlSeat, _, _>(
            global.name,
            global.version.min(5),
            &qh,
            (),
        );
    }
    let shared = Gestures(Arc::new(Mutex::new(Shared {
        zoom: 1.0,
        touched: false,
    })));
    let mut state = State {
        gestures,
        shared: shared.clone(),
        last_scale: 1.0,
        ctx,
    };
    std::thread::Builder::new()
        .name("wayland-gestures".into())
        .spawn(move || while queue.blocking_dispatch(&mut state).is_ok() {})
        .ok()?;
    Some(shared)
}

impl Dispatch<wl_seat::WlSeat, ()> for State {
    fn event(
        state: &mut Self,
        seat: &wl_seat::WlSeat,
        event: wl_seat::Event,
        _: &(),
        _: &Connection,
        qh: &QueueHandle<Self>,
    ) {
        // Our own wl_pointer next to winit's; it is only needed to create the gesture objects. Hold gestures
        // need version 3 of the protocol.
        if let wl_seat::Event::Capabilities {
            capabilities: wayland_client::WEnum::Value(caps),
        } = event
            && caps.contains(wl_seat::Capability::Pointer)
        {
            let pointer = seat.get_pointer(qh, ());
            state.gestures.get_pinch_gesture(&pointer, qh, ());
            if state.gestures.version() >= 3 {
                state.gestures.get_hold_gesture(&pointer, qh, ());
            }
        }
    }
}

impl Dispatch<ZwpPointerGesturePinchV1, ()> for State {
    fn event(
        state: &mut Self,
        _: &ZwpPointerGesturePinchV1,
        event: zwp_pointer_gesture_pinch_v1::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match event {
            zwp_pointer_gesture_pinch_v1::Event::Begin { .. } => state.last_scale = 1.0,
            zwp_pointer_gesture_pinch_v1::Event::Update { scale, .. } if scale > 0.0 => {
                state.shared.0.lock().unwrap().zoom *= (scale / state.last_scale) as f32;
                state.last_scale = scale;
                state.ctx.request_repaint();
            }
            _ => {}
        }
    }
}

impl Dispatch<ZwpPointerGestureHoldV1, ()> for State {
    fn event(
        state: &mut Self,
        _: &ZwpPointerGestureHoldV1,
        event: zwp_pointer_gesture_hold_v1::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        // Only the touch-down matters: the end (fingers lifted or started moving) changes nothing.
        if let zwp_pointer_gesture_hold_v1::Event::Begin { .. } = event {
            state.shared.0.lock().unwrap().touched = true;
            state.ctx.request_repaint();
        }
    }
}

impl Dispatch<WlRegistry, GlobalListContents> for State {
    fn event(
        _: &mut Self,
        _: &WlRegistry,
        _: wayland_client::protocol::wl_registry::Event,
        _: &GlobalListContents,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

delegate_noop!(State: ignore WlPointer);
delegate_noop!(State: ZwpPointerGesturesV1);
