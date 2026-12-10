// Desktop: the model comes from a file given on the command line and reloads live when it changes; Wayland
// trackpad gestures come from our own protocol listener (see gestures.rs).

use crate::{App, Mesh, gestures, parse, render};
use eframe::egui;
use notify_debouncer_mini::{
    DebounceEventResult, DebouncedEventBatch, Debouncer, new_debouncer,
    notify::{RecommendedWatcher, RecursiveMode},
};
use raw_window_handle::HasDisplayHandle;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, mpsc::Receiver};

pub struct Platform {
    _watcher: Debouncer<RecommendedWatcher>, // kept alive: dropping it stops watching
    // Models loaded by the watcher thread; read only through latest_reload(). Receiver is not Sync, which a static
    // requires; only the UI thread locks it, so the Mutex is never contended.
    reload: Mutex<Receiver<Result<Mesh, String>>>,
    gestures: Option<gestures::Gestures>, // Wayland trackpad pinch and hold (winit reports neither there)
}

impl Platform {
    // Watches `file` in `dir` and starts the gesture listener.
    fn new(cc: &eframe::CreationContext, dir: PathBuf, file: PathBuf) -> Self {
        // Live reload: the debouncer coalesces bursts of events (a save is several writes) and calls back on its
        // own thread, which parses the file there and hands the result to the UI thread. eframe only paints on
        // demand, so it then requests a repaint: that wakes the event loop, and App::ui picks up the new mesh.
        let (tx, reload) = std::sync::mpsc::channel();
        let ctx = cc.egui_ctx.clone();
        let mut watcher = new_debouncer(
            std::time::Duration::from_millis(200),
            move |res: DebounceEventResult| {
                let changed = match res {
                    Ok(DebouncedEventBatch::Events(events)) => {
                        events.iter().any(|e| e.path == file)
                    }
                    Ok(_) => true, // Rescan (events were lost) or a future variant: reload to be safe
                    Err(e) => {
                        eprintln!("watch error: {e}");
                        false
                    }
                };
                if changed && tx.send(load(&file)).is_ok() {
                    ctx.request_repaint();
                }
            },
        )
        .unwrap();
        watcher
            .watcher()
            .watch(&dir, RecursiveMode::NonRecursive)
            .unwrap();
        let gestures = cc
            .display_handle()
            .ok()
            .and_then(|h| gestures::start(h.as_raw(), cc.egui_ctx.clone()));
        Platform {
            _watcher: watcher,
            reload: Mutex::new(reload),
            gestures,
        }
    }

    // The newest model loaded by the watcher since the last call, if any.
    pub fn latest_reload(&self, _ctx: &egui::Context) -> Option<Result<Mesh, String>> {
        self.reload.lock().unwrap().try_iter().last()
    }

    // Trackpad pinch zoom factor since the last call; 1.0 = no pinch.
    pub fn take_zoom(&self) -> f32 {
        self.gestures.as_ref().map_or(1.0, |g| g.take_zoom())
    }

    // Whether fingers touched down on the trackpad since the last call.
    pub fn take_touched(&self) -> bool {
        self.gestures.as_ref().is_some_and(|g| g.take_touched())
    }
}

pub fn report(msg: &str) {
    eprintln!("{msg}");
}

// Errors instead of panics: the file may be read while it is still being written.
fn load(path: &Path) -> Result<Mesh, String> {
    parse(&std::fs::read(path).map_err(|e| e.to_string())?)
}

pub fn main() {
    let path = PathBuf::from(std::env::args().nth(1).unwrap_or("model.3mf".into()));
    let mesh = load(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    // Watch the directory rather than the file: saving often writes a temp file and renames it over the
    // original, which would end a watch on the file itself.
    let dir = std::fs::canonicalize(
        path.parent()
            .filter(|d| !d.as_os_str().is_empty())
            .unwrap_or(".".as_ref()),
    )
    .unwrap();
    let file = dir.join(path.file_name().unwrap());

    eframe::run_native(
        "3MF viewer",
        eframe::NativeOptions {
            wgpu_options: render::wgpu_options(),
            ..Default::default()
        },
        Box::new(move |cc| {
            let platform = Platform::new(cc, dir, file);
            Ok(Box::new(App::new(cc, mesh, platform)))
        }),
    )
    .unwrap();
}
