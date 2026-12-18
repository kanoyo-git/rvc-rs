pub mod api;
pub mod audio;
pub mod i18n;
pub mod idb;
pub mod jobs;
pub mod session;
pub mod state;
pub mod transfers;
pub mod ui;

use leptos::prelude::*;
use wasm_bindgen::JsCast;
use wasm_bindgen::prelude::*;

#[wasm_bindgen(start)]
pub fn start() {
    console_error_panic_hook::set_once();
    let Some(doc) = web_sys::window().and_then(|w| w.document()) else {
        return;
    };
    let Some(host) = doc
        .get_element_by_id("studio-root")
        .and_then(|el| el.dyn_into::<web_sys::HtmlElement>().ok())
    else {
        return;
    };
    host.set_inner_html("");
    std::mem::forget(mount_to(host, ui::StudioApp));
}
