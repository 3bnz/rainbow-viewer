# Gestures

This module turns pointer, trackpad and touch input into **one camera gesture per frame**. It knows nothing about the
app: no camera, model or speeds. It doesn't use anything from this crate. Its inputs are egui's public input API and,
on Wayland, the trackpad gestures that winit doesn't report. Its output is what the user did, in screen points and
zoom factors.

| File | Contents |
|---|---|
| `mod.rs` | `Gesture`, `Gestures::new` and `Gestures::update` |
| `wayland.rs` | Wayland pinch and hold listener (native only) |

## API

```rust
let mut gestures = Gestures::new(cc);          // in App::new, from the eframe CreationContext
match gestures.update(&view_response) { ... }   // once per frame; the view senses drags
```

```rust
pub enum Gesture {
    None,
    Catch,                                  // stop the motion
    Orbit { delta: egui::Vec2 },            // rotate by delta points
    PanZoom { pan: egui::Vec2, zoom: f32 }, // pan by points; zoom factor, > 1 = closer, 1 = none
    Release,                                // the orbit or pan in progress ended
}
```

All values are **per-frame increments**: the movement since the previous frame, never the total since the gesture
began.

The app decides what a gesture means for the camera. In `App::ui` (`src/main.rs`):

| Gesture | Camera |
|---|---|
| `Catch` | `catch()`: brake to rest, stopping coasting or a spring to a preset view |
| `Orbit` | `move_by(Input::Pointer, orbit(delta))`, at `ORBIT_PER_POINT` per point |
| `PanZoom` | `move_by` with the pan scaled to the visible height, then `nudge` the zoom by `-ln(zoom)` |
| `Release` | `release(Input::Pointer)`: coast, unless the input rested for 80 ms first |

## Mapping

```mermaid
flowchart LR
    subgraph egui["egui public input API"]
        e_press["pointer.any_pressed()<br/>over the view"]
        e_multi["multi_touch()<br/>two or more fingers"]
        e_prim["dragged_by(Primary)<br/>mouse or first finger"]
        e_sec["dragged_by(Secondary / Middle)"]
        e_scroll["smooth_scroll_delta<br/>+ MouseWheel unit and phase"]
        e_zoom["zoom_delta()<br/>browser and macOS pinch, touch pinch"]
    end
    subgraph wl["Wayland protocol, wayland.rs"]
        l_pinch["zwp_pointer_gesture_pinch_v1"]
        l_hold["zwp_pointer_gesture_hold_v1"]
    end

    subgraph module["Gestures::update"]
        u_tp{"trackpad_scroll?<br/>unit = Point"}
        u_wheel["wheel → exp(0.003 · y)"]
        u_zoom["zoom factor<br/>(only over the view)"]
    end

    catch(["Catch"])
    release(["Release"])
    orbit(["Orbit"])
    panzoom(["PanZoom"])

    e_press --> catch
    e_multi -->|"second finger lands"| catch
    l_hold -->|"fingers touch down"| catch
    e_multi -->|"translation_delta"| panzoom
    e_prim -->|"drag_delta, unless multi_touch_active"| orbit
    e_sec -->|"drag_delta"| panzoom
    e_scroll --> u_tp
    u_tp -->|"yes, × 0.5 on web"| orbit
    u_tp -->|"no"| u_wheel
    u_wheel --> u_zoom
    e_zoom --> u_zoom
    l_pinch -->|"take_zoom()"| u_zoom
    u_zoom --> panzoom
    e_prim -.->|"drag ends"| release
    e_sec -.->|"drag ends"| release
    e_multi -.->|"fingers lift"| release
    e_scroll -.->|"phase = End"| release

    style module fill:#e8f1ff,stroke:#2f6fd6,stroke-width:3px
```

## One gesture per frame

When several things happen in one frame, the first in this list wins. The rest of that frame's input is dropped,
not saved for later. Since all values are per-frame increments, only that frame's small slice is lost.

1. **Catch**: a press over the view, a second finger landing on a touchscreen, or fingers touching down on the
   touchpad (Wayland).
2. **Release**: the orbit or pan in progress ended.
3. **Two-finger touch**: `PanZoom`, with the pinch in `zoom`.
4. **Orbit**: a primary drag, or a trackpad scroll over the view.
5. **Pan and zoom**: a secondary or middle drag, plus the mouse wheel and pinch over the view.

So orbit and pan never happen together, and zooming while orbiting is ignored.

## State

| Field | Purpose |
|---|---|
| `trackpad_scroll` | Whether the latest scroll came from a trackpad (`MouseWheelUnit::Point`) or a wheel. Only the events carry the unit, but egui's smoothed scroll goes on for a few frames after them. |
| `multi_touch_active` | A second finger landed and not every finger has lifted since. The frame it is set is a `Catch`. While it's set, the primary drag that egui reports for the first finger is ignored, so the finger left behind after a pinch doesn't orbit. |
| `held` | Whether a drag, trackpad scroll or pan is in progress, and which. It is set by the gesture that moves the view and cleared by `Catch` or `Release`. Each kind ends its own way: a drag when the primary drag stops, a scroll when the wheel phase is `End`, a pan when there's neither a two-finger touch nor a secondary or middle drag. A `Release` that loses to a `Catch` is never needed, as the `Catch` clears `held` too. |
| `wayland` | The listener, native only. `None` on X11 and macOS, or when the compositor lacks the protocol. |

## Platforms

**Web.**
- egui provides the trackpad pinch through `zoom_delta()`.
- Trackpad orbit is scaled by 0.5, because browsers report larger scroll deltas than winit does.
- Browsers never report the scroll phase `End`, so a trackpad orbit is never released and the app adds no coasting.
  Where the OS has its own scroll momentum, the browser keeps sending wheel events after the fingers lift instead.
- `index.html` adds a touch workaround. Chrome sends `pointerdown`/`pointerup` for each finger as well as touch
  events, and eframe turns them into extra primary presses. A second finger then makes the pointer jump, which
  orbits the view. A capture-phase listener on `window` stops touch `pointerdown`/`pointerup` before eframe sees
  them.

**macOS.** egui provides pinch through `zoom_delta()`, and scroll with a phase. There's no touch-down catch.

**Wayland.** winit 0.30, which eframe 0.36 uses, doesn't report the pointer-gestures protocol, so a trackpad pinch
or touch-down never reaches egui. `wayland::start` listens for them itself:

1. It shares winit's Wayland connection (`Backend::from_foreign_display`, `unsafe`: the display must outlive the
   listener) on its own event queue.
2. It binds `zwp_pointer_gestures_v1` (version 1–3) and each `wl_seat`. For each seat with a pointer, it creates its
   own `wl_pointer`, used only to create a pinch gesture and, from version 3, a hold gesture.
3. A thread named `wayland-gestures` dispatches the queue.
4. **Pinch**: `scale` counts from the gesture's start, so each update's ratio to the previous scale is multiplied
   into a shared zoom factor.
5. **Hold**: `Begin` (fingers resting on the touchpad) sets a shared `touched` flag.
6. Both call `request_repaint()`, because eframe paints only on demand. `update` reads and resets the shared values
   each frame with `take_zoom()` and `take_touched()`.

**Removal**: once egui moves to winit 0.31, delete `wayland.rs`, the `wayland` field and its `cfg` branches in
`mod.rs`, and the `wayland-client`, `wayland-backend` and `wayland-protocols` dependencies. If winit 0.31 doesn't
report hold gestures, the touchpad touch-down catch is lost with it.

## The gizmo

The navigation gizmo (`src/gizmo.rs`) takes only clicks on its spheres. A drag that starts on it should orbit like
anywhere else in the view, but egui doesn't send a drag to a widget below one on a higher layer. So the gizmo is a
click-only widget in the view's own layer, registered after the view's drag widget. egui then gives the click to
the gizmo and the drag to the view, and this module sees the drag like any other.
