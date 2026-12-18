pub mod controls;
pub mod cover;
pub mod faq;
pub mod infer;
pub mod library;
pub mod separate;
pub mod train;

use gloo_timers::future::TimeoutFuture;
use leptos::prelude::*;
use leptos::task::spawn_local;
use wasm_bindgen::JsCast;
use wasm_bindgen::closure::Closure;
use web_sys::{HtmlElement, KeyboardEvent, ResizeObserver};

use crate::audio::pause_all_audio_except;
use crate::i18n::{Lang, Msg};
use crate::state::{StudioState, Tab, use_studio};

use controls::{Icon, IconKind};
use cover::CoverPanel;
use faq::FaqPanel;
use infer::InferPanel;
use library::LibraryPanel;
use separate::SeparatePanel;
use train::TrainPanel;

#[component]
fn BrandMark() -> impl IntoView {
    view! {
        <div class="brand-mark">
            <img
                src="/studio/wordmark.svg"
                alt="NVC Studio"
                class="wordmark"
                width="139"
                height="24"
            />
        </div>
    }
}

#[component]
fn TopStudioBus() -> AnyView {
    let st = use_studio();
    let nav_ref = NodeRef::<leptos::html::Nav>::new();
    let indicator_style = RwSignal::new(String::new());
    let indicator_ready = RwSignal::new(false);

    let transport_is_live = move || st.transport.get().is_live();
    let transport_label = move || st.transport.get().status_text(st.lang.get());
    let transport_time = move || st.transport.get().readout_text();

    let jump_to_job = move |_| {
        if let Some(slot) = st.transport.get_untracked().slot {
            let tab = Tab::parse(slot.tab_name()).unwrap_or(Tab::Infer);
            st.show_tab(tab, true);
        }
    };

    let sync_indicator = move |tab: Tab| {
        let Some(nav) = nav_ref.get_untracked() else {
            return;
        };
        let nav_el: &web_sys::Element = nav.as_ref();
        let selector = format!(".bus-tab[data-tab='{}']", tab.slug());
        let Ok(Some(active)) = nav_el.query_selector(&selector) else {
            return;
        };
        let Ok(tab_el) = active.dyn_into::<HtmlElement>() else {
            return;
        };
        let w = tab_el.offset_width();
        if w <= 0 {
            return;
        }
        let left = tab_el.offset_left() + 8;
        let top = tab_el.offset_top() + tab_el.offset_height() - 2;
        let width = (w - 16).max(0);
        indicator_style.set(format!(
            "transform: translate3d({left}px, {top}px, 0); width: {width}px; opacity: 1;"
        ));
    };

    Effect::new(move |_| {
        let tab = st.active_tab.get();
        let _lang = st.lang.get();
        let _nav = nav_ref.get();
        sync_indicator(tab);
        spawn_local(async move {
            TimeoutFuture::new(0).await;
            sync_indicator(st.active_tab.get_untracked());
            if !indicator_ready.get_untracked() {
                indicator_ready.set(true);
            }
        });
    });

    struct NavResizeGuard(ResizeObserver, Closure<dyn FnMut(js_sys::Array)>);
    impl Drop for NavResizeGuard {
        fn drop(&mut self) {
            self.0.disconnect();
            let _ = &self.1;
        }
    }
    let nav_resize_guard = StoredValue::new_local(Option::<NavResizeGuard>::None);
    Effect::new(move |_| {
        let Some(nav) = nav_ref.get() else {
            return;
        };
        let cb = Closure::<dyn FnMut(js_sys::Array)>::new(move |_| {
            sync_indicator(st.active_tab.get_untracked());
        });
        if let Ok(observer) = ResizeObserver::new(cb.as_ref().unchecked_ref()) {
            let elem: &web_sys::Element = nav.as_ref();
            observer.observe(elem);
            nav_resize_guard.set_value(Some(NavResizeGuard(observer, cb)));
        }
        sync_indicator(st.active_tab.get_untracked());
    });

    view! {
        <header class="studio-bus">
            <div class="bus-inner">
                <div class="bus-left">
                    <BrandMark />
                    <nav node_ref=nav_ref class="bus-nav" aria-label="Studio">
                        {Tab::ALL
                            .into_iter()
                            .map(|tab| {
                                let is_active = move || st.active_tab.get() == tab;
                                view! {
                                    <button
                                        type="button"
                                        data-tab=tab.slug()
                                        class=move || if is_active() { "bus-tab is-active" } else { "bus-tab" }
                                        aria-current=move || is_active().then_some("page")
                                        on:click=move |_| st.show_tab(tab, true)
                                    >
                                        {move || st.t(tab.label_msg())}
                                    </button>
                                }
                            })
                            .collect_view()}
                        <span
                            class=move || if indicator_ready.get() { "bus-indicator is-ready" } else { "bus-indicator" }
                            style=move || indicator_style.get()
                            aria-hidden="true"
                        ></span>
                    </nav>
                </div>

                <div class="bus-right">
                    <div
                        class=move || if transport_is_live() { "transport is-live" } else { "transport" }
                        role="status"
                    >
                        <span class="transport-lamp" aria-hidden="true"></span>
                        <button
                            type="button"
                            class="transport-status"
                            disabled=move || st.transport.get().slot.is_none()
                            title=move || {
                                if st.transport.get().slot.is_some() {
                                    st.t(Msg::ActiveJob)
                                } else {
                                    ""
                                }
                            }
                            on:click=jump_to_job
                        >
                            <span class="transport-text">{transport_label}</span>
                            <span class="transport-time mono" hidden=move || !transport_is_live()>
                                {transport_time}
                            </span>
                        </button>
                        {move || {
                            transport_is_live().then(|| view! {
                                <button
                                    type="button"
                                    class="icon-btn transport-stop"
                                    disabled=move || st.transport.get().stopping
                                    aria-label=move || st.t(Msg::Stop)
                                    title=move || st.t(Msg::Stop)
                                    on:click=move |_| st.cancel_active_transport()
                                >
                                    <Icon kind=IconKind::Stop />
                                </button>
                            })
                        }}
                    </div>

                    <span class="bus-sep" aria-hidden="true"></span>

                    <span
                        class=move || {
                            let dev = st.options.get().device;
                            if dev.starts_with("cuda") || dev.starts_with("mps") {
                                "device-chip mono is-gpu"
                            } else {
                                "device-chip mono"
                            }
                        }
                        hidden=move || st.options.get().device.is_empty()
                    >
                        <span class="device-dot" aria-hidden="true"></span>
                        <span>{move || st.options.get().device}</span>
                    </span>

                    <div
                        id="langSelect"
                        class="lang-switch"
                        role="group"
                        aria-label=move || st.t(Msg::Language)
                    >
                        <button
                            type="button"
                            class=move || if st.lang.get() == Lang::En { "lang-btn mono is-active" } else { "lang-btn mono" }
                            data-lang="en"
                            aria-pressed=move || if st.lang.get() == Lang::En { "true" } else { "false" }
                            on:click=move |_| st.set_lang(Lang::En)
                        >
                            "EN"
                        </button>
                        <button
                            type="button"
                            class=move || if st.lang.get() == Lang::Ru { "lang-btn mono is-active" } else { "lang-btn mono" }
                            data-lang="ru"
                            aria-pressed=move || if st.lang.get() == Lang::Ru { "true" } else { "false" }
                            on:click=move |_| st.set_lang(Lang::Ru)
                        >
                            "RU"
                        </button>
                    </div>
                </div>
            </div>
        </header>
    }.into_any()
}

#[component]
fn ToastRack() -> AnyView {
    let st = use_studio();
    view! {
        <div
            id="toasts"
            class="toasts"
            role="region"
            aria-label=move || st.t(Msg::Notifications)
        >
            {move || {
                st.toasts
                    .get()
                    .into_iter()
                    .map(|item| {
                        let id = item.id;
                        let is_err = item.is_error;
                        view! {
                            <div
                                class=if is_err { "toast is-error" } else { "toast" }
                                role=if is_err { "alert" } else { "status" }
                            >
                                <Icon kind=if is_err { IconKind::Alert } else { IconKind::Check } />
                                <p>{item.message}</p>
                                <button
                                    type="button"
                                    class="icon-btn"
                                    aria-label=move || st.t(Msg::Close)
                                    on:click=move |_| st.dismiss_toast(id)
                                >
                                    <Icon kind=IconKind::Close />
                                </button>
                            </div>
                        }
                    })
                    .collect_view()
            }}
        </div>
    }
    .into_any()
}

fn install_ab_shortcuts(st: StudioState) {
    let Some(doc) = web_sys::window().and_then(|w| w.document()) else {
        return;
    };
    let on_key = Closure::<dyn FnMut(KeyboardEvent)>::new(move |ev: KeyboardEvent| {
        if ev.ctrl_key() || ev.meta_key() || ev.alt_key() {
            return;
        }
        if st.active_tab.get_untracked() != Tab::Infer || st.i_mode.get_untracked() != "single" {
            return;
        }
        if let Some(target) = ev.target()
            && let Ok(el) = target.dyn_into::<web_sys::Element>()
            && el
                .closest("input, select, textarea, button, summary, a, [contenteditable], [role='slider'], .drop")
                .ok()
                .flatten()
                .is_some()
        {
            return;
        }

        let code = ev.code();
        match code.as_str() {
            "Space" => {
                let active = st.s_ab_active.get_untracked();
                let audio = if active == 'B' {
                    st.ab_result_audio.get_untracked()
                } else {
                    st.ab_source_audio.get_untracked()
                };
                if let Some(el) = audio
                    && el.get_attribute("src").is_some_and(|s| !s.is_empty())
                {
                    ev.prevent_default();
                    if el.paused() {
                        pause_all_audio_except(Some(&el));
                        let _ = el.play();
                    } else {
                        let _ = el.pause();
                    }
                }
            }
            "KeyA" | "KeyB" => {
                let target_ch = if code == "KeyB" { 'B' } else { 'A' };
                if st.s_ab_active.get_untracked() == target_ch {
                    return;
                }
                let src_el = st.ab_source_audio.get_untracked();
                let res_el = st.ab_result_audio.get_untracked();
                let (from_el, to_el) = if target_ch == 'B' {
                    (src_el, res_el)
                } else {
                    (res_el, src_el)
                };
                if let Some(to) = to_el
                    && to.get_attribute("src").is_some_and(|s| !s.is_empty())
                {
                    ev.prevent_default();
                    st.s_ab_active.set(target_ch);
                    if let Some(from) = from_el {
                        let was_playing = !from.paused();
                        let t = from.current_time();
                        let _ = from.pause();
                        let dur = to.duration();
                        to.set_current_time(if dur.is_finite() && dur > 0.0 {
                            t.min(dur)
                        } else {
                            t
                        });
                        if was_playing {
                            pause_all_audio_except(Some(&to));
                            let _ = to.play();
                        }
                    }
                }
            }
            _ => {}
        }
    });
    let _ = doc.add_event_listener_with_callback("keydown", on_key.as_ref().unchecked_ref());
    on_key.forget();
}

#[component]
pub fn StudioApp() -> AnyView {
    let st = StudioState::init();
    provide_context(st);
    st.boot();
    install_ab_shortcuts(st);

    view! {
        <a class="skip" href="#workspace">
            {move || st.t(Msg::SkipToWorkspace)}
        </a>
        <div class="desk-shell">
            <TopStudioBus />
            <main id="workspace">
                {move || {
                    st.startup_error.get().map(|err| {
                        view! {
                            <p id="startup" class="notice is-error" role="alert">
                                {err}
                            </p>
                        }
                    })
                }}
                <InferPanel />
                <CoverPanel />
                <SeparatePanel />
                <TrainPanel />
                <LibraryPanel />
                <FaqPanel />
            </main>
        </div>
        <ToastRack />
    }
    .into_any()
}
