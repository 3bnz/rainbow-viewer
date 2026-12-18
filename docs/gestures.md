# Gesture handling

How input turns into camera motion. The camera can **orbit** (yaw/pitch around the target), **pan** (move the
target) and **zoom** (log of the distance). It can also **catch**, which brakes motion that is coasting, and
**release**, which lets go and coasts on the measured input velocity.

All targets share one code path, `App::ui` in `src/main.rs`. It reads egui's public input API. Platform code adds
only what egui does not provide:

| | Web | Wayland | macOS |
|---|---|---|---|
| Glue | `src/web.rs`, `index.html` | `src/native.rs`, `src/gestures.rs` | `src/native.rs` |
| Trackpad pinch | egui `zoom_delta()` | `take_zoom()` from `gestures.rs` | egui `zoom_delta()` |
| Trackpad touch-down | — | `take_touched()` from `gestures.rs` | — |

## Mapping

```mermaid
flowchart LR
    subgraph egui["egui public input API"]
        e_pt["Event::MouseWheel<br/>unit = Point"]
        e_ln["Event::MouseWheel<br/>unit = Line"]
        e_end["Event::MouseWheel<br/>unit = Point, phase = End"]
        e_smooth["smooth_scroll_delta"]
        e_zoom["zoom_delta()"]
        e_multi["multi_touch()"]
        e_touch["any_touches()"]
        e_prim["Response::dragged_by(Primary)<br/>drag_delta()"]
        e_sec["Response::dragged_by(Secondary / Middle)<br/>drag_delta()"]
        e_press["pointer.any_pressed()"]
    end
    subgraph wl["Wayland protocol (used directly)"]
        l_pinch["zwp_pointer_gesture_pinch_v1"]
        l_hold["zwp_pointer_gesture_hold_v1"]
    end
    subgraph dom["DOM (index.html)"]
        d_ptr["pointerdown / pointerup<br/>pointerType = touch"]
    end

    subgraph crate["This crate"]
        c_filter["stopPropagation<br/>event never reaches eframe"]
        e_take["take_zoom()"]
        e_held["take_touched()"]
        c_tp{"trackpad_scroll?"}
        c_tg{"touch_gesture?"}
        orbit(["ORBIT"])
        pan(["PAN"])
        zoom(["ZOOM"])
        catch(["CATCH"])
        release(["RELEASE, coast"])
    end

    d_ptr --> c_filter
    l_pinch --> e_take
    l_hold --> e_held

    e_pt -->|"set"| c_tp
    e_ln -->|"clear"| c_tp
    e_smooth --> c_tp
    c_tp -->|"yes"| orbit
    c_tp -->|"no: y"| zoom
    e_end --> release
    e_zoom -->|"pinch factor"| zoom
    e_take -->|"pinch factor"| zoom
    e_held -->|"only while coasting"| catch
    e_multi -->|"translation_delta"| pan
    e_multi -->|"first frame: set"| c_tg
    e_multi -->|"first frame"| catch
    e_touch -->|"none left: clear"| c_tg
    e_prim --> c_tg
    c_tg -->|"no"| orbit
    e_prim -->|"drag ends"| release
    e_sec --> pan
    e_press --> catch

    style crate fill:#e8f1ff,stroke:#2f6fd6,stroke-width:3px
```

Two-finger pinch on a touchscreen also arrives through `zoom_delta()`.

## Camera logic (`src/main.rs`)

- **Scroll.** Each `MouseWheel` event sets `trackpad_scroll` from its unit (`Point` = trackpad, `Line` = wheel).
  `smooth_scroll_delta` then orbits for a trackpad or zooms (its `y`) for a wheel, like in Blender. Scroll acts
  only while the pointer is over the view.
- **Orbit**: `ORBIT_PER_POINT` (0.008 rad) per point; the model follows the fingers. Trackpad orbit is scaled by
  `TRACKPAD_ORBIT_SCALE`, which is 0.5 on web because browsers report larger deltas than native.
- **Zoom**: `camera.nudge` by `-wheel_y * 0.003 - ln(zoom_delta() * take_zoom())`. Zoom has no momentum.
- **Pan**: secondary or middle drag, or `multi_touch().translation_delta`. Scaled so the model follows the pointer.
- **Momentum**: `move_by` tracks a smoothed input rate. `release` coasts on it, unless the input rested for
  `MOMENTUM_STALE` (80 ms) before letting go.
- **Catch**: a press in the view, a second finger landing, or a trackpad touch-down (only while coasting).
- **Touchscreen**: one finger orbits, as egui reports it as a primary drag. Two fingers pan and pinch. Once a second
  finger lands, `touch_gesture` stays set until every finger lifts, and the primary drag is ignored meanwhile, so
  the finger left behind after a pinch does not orbit.

## Web

- `src/web.rs` returns `take_zoom() = 1.0` and `take_touched() = false`.
- **The wheel phase is never `End`**, so a trackpad orbit is never released and the app adds no coasting. Where
  the OS has its own scroll momentum, the browser keeps sending wheel events after the fingers lift instead.
- **Touch pointer-event filter (`index.html`).** Chrome sends `pointerdown`/`pointerup` for each finger as well as
  touch events, and eframe turns them into extra primary presses. A second finger then makes the pointer jump and
  orbits the view. A capture-phase listener on `window` stops touch `pointerdown`/`pointerup` before eframe sees
  them.

## Wayland workaround (`src/gestures.rs`)

winit 0.30, which eframe 0.36 uses, doesn't report the Wayland pointer-gestures protocol, so a trackpad pinch or a
touch-down never reaches egui. `gestures::start` listens for them itself. It returns `None` on X11 or macOS, or
if the compositor lacks the protocol.

1. It shares winit's Wayland connection (`Backend::from_foreign_display`, `unsafe`: the display must outlive the
   listener) on its own event queue.
2. It binds `zwp_pointer_gestures_v1` (version 1–3) and each `wl_seat`. For each seat with a pointer it creates its
   own `wl_pointer`, used only to create a pinch gesture and, from version 3, a hold gesture.
3. A thread, `wayland-gestures`, dispatches the queue.
4. **Pinch**: `scale` counts from the gesture's start, so each update's ratio to the previous scale is multiplied
   into a shared `zoom`.
5. **Hold**: `Begin` (fingers resting on the touchpad) sets a shared `touched` flag.
6. Both handlers call `request_repaint()`, because eframe paints only on demand. The UI thread reads and resets the
   shared values each frame with `take_zoom()` and `take_touched()`.

**Removal**: once egui moves to winit 0.31, delete `gestures.rs`, the `wayland-client`, `wayland-backend` and
`wayland-protocols` dependencies, and the `gestures` field in `native.rs`. If winit 0.31 doesn't report hold
gestures, the trackpad touch-down catch is lost with it.

## macOS

No platform code: egui provides trackpad pinch (`zoom_delta()`) and scroll with a phase, and `take_touched()` is
always false.
