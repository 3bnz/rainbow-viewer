// Browser: there is no file to watch. The page starts with the bundled example model, and a .3mf file dropped
// onto the page replaces it. Trackpad pinch arrives as ctrl+wheel, which egui already turns into zoom.

use crate::{App, Mesh, parse, render};
use eframe::egui;
use eframe::wasm_bindgen::JsCast;
use std::sync::Mutex;

// Browsers read a dropped file asynchronously: a task reads and parses it, then leaves the result here for the next
// frame. Only one thread exists, so the Mutex is never contended.
#[derive(Default)]
pub struct Platform(Mutex<Option<Result<Mesh, String>>>);

impl Platform {
    // Starts reading the last file dropped onto the page this frame, if any; returns the newest finished read.
    pub fn latest_reload(&self, ctx: &egui::Context) -> Option<Result<Mesh, String>> {
        if let Some(file) = ctx.input(|i| i.raw.dropped_files.last().cloned()) {
            let ctx = ctx.clone();
            wasm_bindgen_futures::spawn_local(async move {
                let mesh = file.bytes_async().await.and_then(|b| parse(&b));
                *crate::fixed().platform.0.lock().unwrap() = Some(mesh);
                ctx.request_repaint();
            });
        }
        self.0.lock().unwrap().take()
    }

    pub fn take_zoom(&self) -> f32 {
        1.0
    }

    pub fn take_touched(&self) -> bool {
        false
    }
}

pub fn report(msg: &str) {
    web_sys::console::error_1(&msg.into());
}

pub fn main() {
    let mesh = parse(include_bytes!("../models/model.3mf")).expect("bundled model");
    wasm_bindgen_futures::spawn_local(async move {
        let canvas = web_sys::window()
            .and_then(|w| w.document())
            .and_then(|d| d.get_element_by_id("canvas"))
            .and_then(|c| c.dyn_into::<web_sys::HtmlCanvasElement>().ok())
            .expect("no <canvas id=\"canvas\"> in the page");
        eframe::WebRunner::new()
            .start(
                canvas,
                eframe::WebOptions {
                    wgpu_options: render::wgpu_options(),
                    ..Default::default()
                },
                Box::new(move |cc| Ok(Box::new(App::new(cc, mesh, Platform::default())))),
            )
            .await
            .expect("failed to start eframe");
    });
}
