use crate::{App, Mesh, render};
use eframe::egui;
use notify_debouncer_mini::{
    DebounceEventResult, DebouncedEventBatch, Debouncer, new_debouncer,
    notify::{RecommendedWatcher, RecursiveMode},
};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, mpsc::Receiver};

pub struct Platform {
    _watcher: Debouncer<RecommendedWatcher>, // kept alive: dropping it stops watching
    // Mutex only because a static must be Sync.
    reload: Mutex<Receiver<Result<Mesh, String>>>,
}

impl Platform {
    fn new(cc: &eframe::CreationContext, dir: PathBuf, file: PathBuf) -> Self {
        let (tx, reload) = std::sync::mpsc::channel();
        let ctx = cc.egui_ctx.clone();
        let mut watcher = new_debouncer(
            std::time::Duration::from_millis(200),
            move |res: DebounceEventResult| {
                let changed = match res {
                    Ok(DebouncedEventBatch::Events(events)) => {
                        events.iter().any(|e| e.path == file)
                    }
                    Ok(_) => true, // Rescan: events were lost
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
        Platform {
            _watcher: watcher,
            reload: Mutex::new(reload),
        }
    }

    pub fn latest_reload(&self, _ctx: &egui::Context) -> Option<Result<Mesh, String>> {
        self.reload.lock().unwrap().try_iter().last()
    }
}

pub fn report(msg: &str) {
    eprintln!("{msg}");
}

fn load(path: &Path) -> Result<Mesh, String> {
    Mesh::try_from(&std::fs::read(path).map_err(|e| e.to_string())?[..])
}

pub fn main() {
    let path = PathBuf::from(std::env::args().nth(1).unwrap_or("model.3mf".into()));
    let mesh = load(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    // Watch the directory: saving often renames a temp file over the original, ending a watch on the file.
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
