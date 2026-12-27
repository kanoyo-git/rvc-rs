use leptos::prelude::*;
use leptos::task::spawn_local;
use wasm_bindgen::JsCast;
use wasm_bindgen::closure::Closure;
use web_sys::{
    DragEvent, HtmlAudioElement, HtmlInputElement, KeyboardEvent, PointerEvent, ResizeObserver,
};

use crate::api::{self, TrackGroup, embedder_label};
use crate::audio::{
    AudioAnalysis, cached_analysis, decode_audio_analysis, draw_waveform, format_dbfs,
    format_timecode, pause_all_audio_except,
};
use crate::i18n::{Msg, format_one, stem_label};
use crate::jobs::JobSlot;
use crate::state::{StudioState, VoiceState, remember_bool, remember_str, use_studio};

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum IconKind {
    Upload,
    Download,
    Trash,
    Close,
    Refresh,
    Check,
    Alert,
    Play,
    Pause,
    Eject,
    Stop,
    Volume,
    VolumeMute,
    MoreVertical,
}

#[component]
pub fn Icon(kind: IconKind, #[prop(optional)] class: &'static str) -> impl IntoView {
    let classes = if class.is_empty() {
        "icon".to_owned()
    } else {
        format!("icon {class}")
    };
    match kind {
        IconKind::Upload => view! {
            <svg class=classes viewBox="0 0 16 16" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">
                <path d="M2.5 10.5v2a1 1 0 0 0 1 1h9a1 1 0 0 0 1-1v-2" />
                <path d="M5 5.5 8 2.5l3 3" />
                <path d="M8 2.5v7.5" />
            </svg>
        }.into_any(),
        IconKind::Download => view! {
            <svg class=classes viewBox="0 0 16 16" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">
                <path d="M2.5 10.5v2a1 1 0 0 0 1 1h9a1 1 0 0 0 1-1v-2" />
                <path d="M5 7 8 10l3-3" />
                <path d="M8 2.5v7.5" />
            </svg>
        }.into_any(),
        IconKind::Trash => view! {
            <svg class=classes viewBox="0 0 16 16" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">
                <path d="M3 4.5h10" />
                <path d="M11.5 4.5v8a1 1 0 0 1-1 1h-5a1 1 0 0 1-1-1v-8" />
                <path d="M6 4.5v-1a1 1 0 0 1 1-1h2a1 1 0 0 1 1 1v1" />
            </svg>
        }.into_any(),
        IconKind::Close => view! {
            <svg class=classes viewBox="0 0 16 16" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">
                <path d="m4 4 8 8" />
                <path d="m12 4-8 8" />
            </svg>
        }.into_any(),
        IconKind::Refresh => view! {
            <svg class=classes viewBox="0 0 16 16" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">
                <path d="M13 8a5 5 0 1 1-1.46-3.54L13 6" />
                <path d="M13 2.5V6H9.5" />
            </svg>
        }.into_any(),
        IconKind::Check => view! {
            <svg class=classes viewBox="0 0 16 16" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">
                <path d="M3.5 8.5 6.5 11.5 12.5 4.5" />
            </svg>
        }.into_any(),
        IconKind::Alert => view! {
            <svg class=classes viewBox="0 0 16 16" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">
                <circle cx="8" cy="8" r="5.5" />
                <path d="M8 5.25v3.25" />
                <path d="M8 10.75h.01" />
            </svg>
        }.into_any(),
        IconKind::Play => view! {
            <svg class=classes viewBox="0 0 16 16" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">
                <path d="M5.25 3.5 12.25 8l-7 4.5Z" />
            </svg>
        }.into_any(),
        IconKind::Pause => view! {
            <svg class=classes viewBox="0 0 16 16" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">
                <path d="M5.5 3.5v9" />
                <path d="M10.5 3.5v9" />
            </svg>
        }.into_any(),
        IconKind::Eject => view! {
            <svg class=classes viewBox="0 0 16 16" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">
                <path d="M3.5 12.5h9" />
                <path d="M8 3.5 12.25 9.5h-8.5Z" />
            </svg>
        }.into_any(),
        IconKind::Stop => view! {
            <svg class=classes viewBox="0 0 16 16" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">
                <rect x="4" y="4" width="8" height="8" rx="1" />
            </svg>
        }.into_any(),
        IconKind::Volume => view! {
            <svg class=classes viewBox="0 0 16 16" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">
                <path d="M2.75 6.25h2.5L8.5 3.5v9L5.25 9.75h-2.5a.75.75 0 0 1-.75-.75V7a.75.75 0 0 1 .75-.75Z" />
                <path d="M11 5.75a3.25 3.25 0 0 1 0 4.5" />
                <path d="M12.75 4a5.75 5.75 0 0 1 0 8" />
            </svg>
        }.into_any(),
        IconKind::VolumeMute => view! {
            <svg class=classes viewBox="0 0 16 16" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">
                <path d="M2.75 6.25h2.5L8.5 3.5v9L5.25 9.75h-2.5a.75.75 0 0 1-.75-.75V7a.75.75 0 0 1 .75-.75Z" />
                <path d="m11 6 3 4" />
                <path d="m14 6-3 4" />
            </svg>
        }.into_any(),
        IconKind::MoreVertical => view! {
            <svg class=classes viewBox="0 0 16 16" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">
                <circle cx="8" cy="3.5" r="0.85" />
                <circle cx="8" cy="8" r="0.85" />
                <circle cx="8" cy="12.5" r="0.85" />
            </svg>
        }.into_any(),
    }
}

pub fn parse_required_number(
    raw: &str,
    label: &str,
    min: f64,
    max: f64,
    lang_msg: &str,
) -> Result<f64, String> {
    let normalized = raw.trim().replace(',', ".");
    let Ok(val) = normalized.parse::<f64>() else {
        return Err(format!("{label} · {lang_msg}"));
    };
    if !val.is_finite() || val < min || val > max {
        return Err(format!("{label} · {min}..{max}"));
    }
    Ok(val)
}

pub fn parse_optional_number(
    raw: &str,
    label: &str,
    min: f64,
    max: f64,
    lang_msg: &str,
) -> Result<Option<f64>, String> {
    if raw.trim().is_empty() {
        return Ok(None);
    }
    parse_required_number(raw, label, min, max, lang_msg).map(Some)
}

#[component]
pub fn RangeNumber(
    id: &'static str,
    draft_key: &'static str,
    label: Msg,
    value: RwSignal<String>,
    min: &'static str,
    max: &'static str,
    step: &'static str,
    #[prop(optional)] hint: Option<Msg>,
    #[prop(optional)] disabled: Option<Signal<bool>>,
) -> AnyView {
    let st = use_studio();
    let label_id = format!("{id}-label");
    let min_f: f64 = min.parse().unwrap_or(0.0);
    let max_f: f64 = max.parse().unwrap_or(1.0);
    let span = (max_f - min_f).max(1e-9);

    let pct_style = move || {
        let cur = value
            .get()
            .trim()
            .replace(',', ".")
            .parse::<f64>()
            .unwrap_or(min_f)
            .clamp(min_f, max_f);
        let pct = ((cur - min_f) / span) * 100.0;
        format!("--val: {pct:.2}%")
    };

    let is_disabled = move || disabled.map(|d| d.get()).unwrap_or(false);

    view! {
        <div class="field">
            <label class="label" id=label_id.clone() for=id>
                {move || st.t(label)}
            </label>
            <div class="range-row">
                <input
                    type="range"
                    min=min
                    max=max
                    step=step
                    aria-labelledby=label_id
                    disabled=is_disabled
                    prop:value=move || value.get()
                    style=pct_style
                    on:input=move |ev| {
                        let next = event_target_value(&ev);
                        value.set(next.clone());
                        remember_str(st, draft_key, next);
                    }
                />
                <input
                    id=id
                    type="number"
                    min=min
                    max=max
                    step=step
                    required
                    disabled=is_disabled
                    prop:value=move || value.get()
                    on:input=move |ev| {
                        let next = event_target_value(&ev);
                        value.set(next.clone());
                        remember_str(st, draft_key, next);
                    }
                    on:keydown=move |ev: KeyboardEvent| {
                        if ev.key() == "Enter" {
                            ev.prevent_default();
                            if let Some(target) = ev.target()
                                && let Ok(input) = target.dyn_into::<HtmlInputElement>()
                                && input.report_validity()
                            {
                                let _ = input.blur();
                            }
                        }
                    }
                />
            </div>
            {hint.map(|h| view! { <small class="hint">{move || st.t(h)}</small> })}
        </div>
    }
    .into_any()
}

#[component]
pub fn SwitchRow(
    id: &'static str,
    draft_key: &'static str,
    label: Msg,
    checked: RwSignal<bool>,
    #[prop(optional)] hint: Option<Msg>,
) -> AnyView {
    let st = use_studio();
    view! {
        <label class="switch" for=id>
            <input
                id=id
                type="checkbox"
                role="switch"
                prop:checked=move || checked.get()
                on:change=move |ev| {
                    let next = event_target_checked(&ev);
                    checked.set(next);
                    remember_bool(st, draft_key, next);
                }
            />
            <span class="switch-track" aria-hidden="true"></span>
            <span class="switch-text">
                <span>{move || st.t(label)}</span>
                {hint.map(|h| view! { <small class="hint">{move || st.t(h)}</small> })}
            </span>
        </label>
    }
    .into_any()
}

#[derive(Clone, Copy)]
pub enum SegLabel {
    Text(&'static str),
    I18n(Msg),
}

#[derive(Clone, Copy)]
pub struct SegOption {
    pub value: &'static str,
    pub label: SegLabel,
}

#[component]
pub fn SegmentedGroup(
    name: &'static str,
    draft_key: &'static str,
    selected: RwSignal<String>,
    options: Vec<SegOption>,
    #[prop(optional)] compact: bool,
    #[prop(optional)] disabled_fn: Option<fn(&StudioState, &str) -> bool>,
) -> AnyView {
    let st = use_studio();
    let cls = if compact { "seg compact" } else { "seg" };
    view! {
        <div class=cls role="radiogroup">
            {options
                .into_iter()
                .map(|opt| {
                    let val = opt.value;
                    let is_disabled = move || disabled_fn.is_some_and(|f| f(&st, val));
                    view! {
                        <label>
                            <input
                                type="radio"
                                name=name
                                value=val
                                prop:checked=move || selected.get() == val
                                disabled=is_disabled
                                on:change=move |_| {
                                    selected.set(val.to_owned());
                                    remember_str(st, draft_key, val.to_owned());
                                }
                            />
                            <span>
                                {move || match opt.label {
                                    SegLabel::Text(txt) => txt.to_owned(),
                                    SegLabel::I18n(msg) => st.t(msg).to_owned(),
                                }}
                            </span>
                        </label>
                    }
                })
                .collect_view()}
        </div>
    }
    .into_any()
}

#[component]
pub fn DropZone(
    id: &'static str,
    accept: &'static str,
    multiple: bool,
    title: RwSignal<Msg>,
    #[prop(optional)] hint: Option<Msg>,
) -> AnyView {
    let st = use_studio();
    let input_ref = NodeRef::<leptos::html::Input>::new();
    let drag_over = RwSignal::new(false);

    let files = move || st.selected_files.get().get(id).cloned().unwrap_or_default();

    let pick_files = move || {
        if let Some(input) = input_ref.get_untracked() {
            input.click();
        }
    };

    let apply_file_list = move |list: Option<web_sys::FileList>| {
        let Some(list) = list else {
            return;
        };
        let mut collected = Vec::new();
        for i in 0..list.length() {
            if let Some(file) = list.item(i) {
                collected.push(file);
                if !multiple {
                    break;
                }
            }
        }
        if !collected.is_empty() {
            st.set_files(id, collected);
        }
    };

    view! {
        <div
            class=move || if drag_over.get() { "drop is-over" } else { "drop" }
            tabindex="0"
            role="button"
            on:click=move |ev: web_sys::MouseEvent| {
                if let Some(target) = ev.target()
                    && let Ok(el) = target.dyn_into::<web_sys::Element>()
                    && el.closest("button, input").ok().flatten().is_some()
                {
                    return;
                }
                ev.prevent_default();
                pick_files();
            }
            on:keydown=move |ev: KeyboardEvent| {
                let is_self = ev
                    .target()
                    .and_then(|t| t.dyn_into::<web_sys::Element>().ok())
                    .is_some_and(|el| el.class_list().contains("drop"));
                if is_self && (ev.key() == "Enter" || ev.key() == " ") {
                    ev.prevent_default();
                    pick_files();
                }
            }
            on:dragover=move |ev: DragEvent| {
                ev.prevent_default();
                drag_over.set(true);
            }
            on:dragleave=move |_| drag_over.set(false)
            on:drop=move |ev: DragEvent| {
                ev.prevent_default();
                drag_over.set(false);
                if let Some(dt) = ev.data_transfer() {
                    apply_file_list(dt.files());
                }
            }
        >
            <input
                node_ref=input_ref
                id=id
                type="file"
                accept=accept
                multiple=multiple
                hidden
                on:change=move |_| {
                    if let Some(input) = input_ref.get_untracked() {
                        apply_file_list(input.files());
                    }
                }
            />
            <div class="drop-lead">
                <Icon kind=IconKind::Upload class="drop-icon" />
                <span class="drop-text">
                    <span class="drop-title">{move || st.t(title.get())}</span>
                    {hint.map(|h| view! { <span class="drop-hint">{move || st.t(h)}</span> })}
                </span>
            </div>
            <div
                class="drop-file"
                data-empty=move || if files().is_empty() { "true" } else { "false" }
            >
                <span
                    class="drop-name mono"
                    data-empty=move || if files().is_empty() { "true" } else { "false" }
                    title=move || {
                        let list = files();
                        (list.len() == 1).then(|| list[0].name())
                    }
                >
                    {move || {
                        let list = files();
                        if list.is_empty() {
                            st.t(Msg::NoFile).to_owned()
                        } else if list.len() > 1 {
                            format_one(st.t(Msg::FilesSelected), &list.len().to_string())
                        } else {
                            list[0].name()
                        }
                    }}
                </span>
                <button
                    type="button"
                    class="drop-clear icon-btn"
                    hidden=move || files().is_empty()
                    aria-label=move || {
                        if files().len() > 1 {
                            st.t(Msg::ClearFiles)
                        } else {
                            st.t(Msg::ClearFile)
                        }
                    }
                    on:click=move |ev: web_sys::MouseEvent| {
                        ev.prevent_default();
                        ev.stop_propagation();
                        if let Some(input) = input_ref.get_untracked() {
                            input.set_value("");
                        }
                        st.set_files(id, Vec::new());
                    }
                >
                    <Icon kind=IconKind::Close />
                </button>
            </div>
        </div>
    }
    .into_any()
}

#[component]
pub fn VoiceSection(prefix: &'static str, voice: VoiceState, show_unload: bool) -> AnyView {
    let st = use_studio();
    let model_id: &'static str = if prefix == "i" { "iModel" } else { "cModel" };
    let speaker_id: &'static str = if prefix == "i" {
        "iSpeaker"
    } else {
        "cSpeaker"
    };
    let model_draft: &'static str = if prefix == "i" {
        "field:iModel"
    } else {
        "field:cModel"
    };
    let speaker_draft: &'static str = if prefix == "i" {
        "field:iSpeaker"
    } else {
        "field:cSpeaker"
    };

    let meta_line = move || {
        let Some(data) = voice.loaded.get() else {
            return String::new();
        };
        let mut parts = vec![api::model_version_label(&data.info).to_owned()];
        if let Some(sr) = data.info.sample_rate {
            parts.push(format!("{} kHz", sr / 1000));
        }
        parts.push(embedder_label(&data.info.embedder).to_owned());
        parts.push(
            st.t(if data.embedded_index {
                Msg::EmbeddedIndexShort
            } else {
                Msg::NoIndex
            })
            .to_owned(),
        );
        parts.join(" · ")
    };

    let speaker_choices = move || -> Vec<(String, String)> {
        let Some(data) = voice.loaded.get() else {
            return Vec::new();
        };
        if data.info.speakers.is_empty() {
            vec![(data.speaker.to_string(), data.speaker.to_string())]
        } else {
            data.info
                .speakers
                .iter()
                .map(|(id, name)| (id.clone(), format!("{name} · {id}")))
                .collect()
        }
    };

    let hide_speakers = move || {
        voice
            .loaded
            .get()
            .is_none_or(|d| d.info.speakers.len() <= 1)
    };

    view! {
        <section class="desk-section">
            <header class="section-head voice-head">
                <h2>{move || st.t(Msg::Voice)}</h2>
                <div class="actions tight">
                    <button
                        type="button"
                        class="icon-btn"
                        aria-label=move || st.t(Msg::RefreshVoices)
                        title=move || st.t(Msg::RefreshVoices)
                        on:click=move |_| {
                            spawn_local(async move {
                                st.refresh_options().await;
                            });
                        }
                    >
                        <Icon kind=IconKind::Refresh />
                    </button>
                    {show_unload.then(|| view! {
                        <button
                            type="button"
                            class="icon-btn"
                            aria-label=move || st.t(Msg::UnloadVoice)
                            title=move || st.t(Msg::UnloadVoice)
                            on:click=move |_| st.unload_voice_from_memory()
                        >
                            <Icon kind=IconKind::Eject />
                        </button>
                    })}
                </div>
            </header>
            <p class="meta mono voice-meta" hidden=move || meta_line().is_empty()>
                {meta_line}
            </p>
            <div class="grid">
                <label class="field" for=model_id>
                    <span class="label">{move || st.t(Msg::VoiceModel)}</span>
                    <select
                        id=model_id
                        prop:value=move || voice.model.get()
                        on:change=move |ev| {
                            let next = event_target_value(&ev);
                            voice.model.set(next.clone());
                            remember_str(st, model_draft, next);
                            st.remember_draft(speaker_draft, None);
                            spawn_local(async move {
                                st.load_voice(prefix, &voice, false, None).await;
                            });
                        }
                    >
                        {move || {
                            let models = st.options.get().models;
                            if models.is_empty() {
                                vec![view! { <option value="">{move || st.t(Msg::NoVoices)}</option> }.into_any()]
                            } else {
                                models
                                    .into_iter()
                                    .map(|m| {
                                        let m_sel = m.clone();
                                        let m_lbl = m.clone();
                                        view! { <option value=m selected=move || voice.model.get() == m_sel>{m_lbl}</option> }.into_any()
                                    })
                                    .collect()
                            }
                        }}
                    </select>
                </label>
                <label class="field" for=speaker_id hidden=hide_speakers>
                    <span class="label">{move || st.t(Msg::Speaker)}</span>
                    <select
                        id=speaker_id
                        prop:value=move || voice.speaker.get()
                        on:change=move |ev| {
                            let next = event_target_value(&ev);
                            voice.speaker.set(next.clone());
                            remember_str(st, speaker_draft, next);
                            spawn_local(async move {
                                st.load_voice(prefix, &voice, true, None).await;
                            });
                        }
                    >
                        {move || {
                            speaker_choices()
                                .into_iter()
                                .map(|(val, label)| {
                                    let val_sel = val.clone();
                                    view! {
                                        <option value=val selected=move || voice.speaker.get() == val_sel>
                                            {label}
                                        </option>
                                    }
                                })
                                .collect_view()
                        }}
                    </select>
                </label>
            </div>
        </section>
    }.into_any()
}

#[component]
pub fn LogConsole(job_slot: JobSlot) -> AnyView {
    let pane_sig = use_studio().pane(job_slot);
    let log_ref = NodeRef::<leptos::html::Pre>::new();

    Effect::new(move |_| {
        let _text = pane_sig.get().log;
        if let Some(el) = log_ref.get() {
            el.set_scroll_top(el.scroll_height());
        }
    });

    view! {
        <div class="log-wrap">
            {move || {
                let pane = pane_sig.get();
                pane.progress_pct.map(|pct| {
                    let scale = format!("transform: scaleX({:.4})", (pct / 100.0).clamp(0.0, 1.0));
                    view! {
                        <div class="progress">
                            <span class="progress-text">{pane.progress_text.clone()}</span>
                            <span class="progress-track">
                                <span class="progress-fill" style=scale></span>
                            </span>
                        </div>
                    }
                })
            }}
            <pre
                node_ref=log_ref
                class=move || if pane_sig.get().is_error { "log is-error" } else { "log" }
                aria-live="polite"
            >
                {move || pane_sig.get().log}
            </pre>
        </div>
    }
    .into_any()
}

#[component]
pub fn JobActionBar(
    job_slot: JobSlot,
    primary_label: Msg,
    on_run: Callback<()>,
    #[prop(optional)] primary_disabled: Option<Signal<bool>>,
    #[prop(optional)] extra_slot: Option<Children>,
) -> AnyView {
    let st = use_studio();
    let pane_sig = st.pane(job_slot);

    let stop_visible = move || {
        let p = pane_sig.get();
        p.running || p.uploading
    };
    let stop_label = move || {
        let p = pane_sig.get();
        if p.cancelling {
            st.t(Msg::CancellingUpload)
        } else if p.uploading {
            st.t(Msg::CancelUpload)
        } else {
            st.t(Msg::Stop)
        }
    };
    let is_busy = move || {
        let p = pane_sig.get();
        let busy = st.is_busy();
        let blocked = primary_disabled.is_some_and(|d| d.get());
        p.running || p.uploading || busy || blocked
    };

    view! {
        <div class="actions">
            <button
                type="button"
                class="btn primary"
                disabled=is_busy
                on:click=move |_| on_run.run(())
            >
                {move || st.t(primary_label)}
            </button>
            <button
                type="button"
                class="btn danger"
                hidden=move || !stop_visible()
                disabled=move || pane_sig.get().cancelling
                on:click=move |_| st.cancel_slot(job_slot)
            >
                {stop_label}
            </button>
            {extra_slot.map(|children| children())}
        </div>
    }
    .into_any()
}

fn format_download_link(raw_src: &str, base_name: &str, fmt: Option<&str>) -> (String, String) {
    if let Some(fmt) = fmt {
        let stem = base_name
            .rsplit_once('.')
            .map(|(s, _)| s)
            .unwrap_or(base_name);
        let href = if let Some(base) = web_sys::window().and_then(|w| w.location().href().ok())
            && let Ok(u) = web_sys::Url::new_with_base(raw_src, &base)
        {
            let p = u.search_params();
            p.set("format", fmt);
            p.set("download", "true");
            format!("{}{}", u.pathname(), u.search())
        } else {
            format!("{raw_src}?format={fmt}&download=true")
        };
        (href, format!("{stem}.{fmt}"))
    } else {
        (raw_src.to_owned(), base_name.to_owned())
    }
}

#[component]
pub fn WaveformPlayer(
    src: Signal<Option<String>>,
    download_name: Signal<Option<String>>,
    #[prop(optional)] accent: bool,
    #[prop(optional)] eager: bool,
    #[prop(optional)] formats: &'static [&'static str],
    #[prop(optional)] reserve_menu_slot: bool,
    #[prop(optional)] external_audio_ref: Option<RwSignal<Option<HtmlAudioElement>, LocalStorage>>,
    #[prop(optional)] on_play_start: Option<Callback<()>>,
) -> AnyView {
    let st = use_studio();
    let audio_ref = NodeRef::<leptos::html::Audio>::new();
    let canvas_ref = NodeRef::<leptos::html::Canvas>::new();
    let wave_ref = NodeRef::<leptos::html::Div>::new();
    let menu_wrap_ref = NodeRef::<leptos::html::Div>::new();

    let is_playing = RwSignal::new(false);
    let current_time = RwSignal::new(0.0_f64);
    let duration = RwSignal::new(0.0_f64);
    let analysis = RwSignal::new(Option::<AudioAnalysis>::None);
    let loading_src = RwSignal::new(String::new());
    let menu_open = RwSignal::new(false);
    let dragging = RwSignal::new(false);

    let can_download = move || {
        src.get()
            .is_some_and(|s| !s.is_empty() && !s.starts_with("blob:"))
    };

    struct MenuDismissGuard {
        doc: web_sys::Document,
        on_pointer: Closure<dyn FnMut(PointerEvent)>,
        on_key: Closure<dyn FnMut(KeyboardEvent)>,
    }
    impl Drop for MenuDismissGuard {
        fn drop(&mut self) {
            let _ = self.doc.remove_event_listener_with_callback(
                "pointerdown",
                self.on_pointer.as_ref().unchecked_ref(),
            );
            let _ = self.doc.remove_event_listener_with_callback(
                "keydown",
                self.on_key.as_ref().unchecked_ref(),
            );
        }
    }
    let menu_dismiss_guard = StoredValue::new_local(Option::<MenuDismissGuard>::None);
    Effect::new(move |_| {
        if !menu_open.get() {
            menu_dismiss_guard.set_value(None);
            return;
        }
        let Some(doc) = web_sys::window().and_then(|w| w.document()) else {
            return;
        };
        let on_pointer = Closure::<dyn FnMut(PointerEvent)>::new(move |ev: PointerEvent| {
            let inside = menu_wrap_ref.get_untracked().is_some_and(|wrap| {
                let wrap_node: &web_sys::Node = wrap.as_ref();
                ev.target()
                    .and_then(|t| t.dyn_into::<web_sys::Node>().ok())
                    .is_some_and(|node| wrap_node.contains(Some(&node)))
            });
            if !inside {
                menu_open.set(false);
            }
        });
        let on_key = Closure::<dyn FnMut(KeyboardEvent)>::new(move |ev: KeyboardEvent| {
            if ev.key() == "Escape" {
                menu_open.set(false);
            }
        });
        let _ = doc
            .add_event_listener_with_callback("pointerdown", on_pointer.as_ref().unchecked_ref());
        let _ = doc.add_event_listener_with_callback("keydown", on_key.as_ref().unchecked_ref());
        menu_dismiss_guard.set_value(Some(MenuDismissGuard {
            doc,
            on_pointer,
            on_key,
        }));
    });

    // Expose audio element to A/B strip coordinator if requested
    Effect::new(move |_| {
        if let Some(target) = external_audio_ref {
            target.set(audio_ref.get());
        }
    });

    // Keep audio volume and mute synchronized across all studio players
    Effect::new(move |_| {
        let vol = st.player_volume.get().clamp(0.0, 1.0);
        let muted = st.player_muted.get();
        if let Some(a) = audio_ref.get() {
            a.set_volume(vol);
            a.set_muted(muted);
        }
    });

    let effective_vol = move || {
        if st.player_muted.get() {
            0.0
        } else {
            st.player_volume.get().clamp(0.0, 1.0)
        }
    };

    let load_peaks = move |url: String| {
        if url.is_empty() || loading_src.get_untracked() == url {
            return;
        }
        loading_src.set(url.clone());
        if let Some(hit) = cached_analysis(&url) {
            analysis.set(Some(hit));
            return;
        }
        analysis.set(None);
        spawn_local(async move {
            if let Ok(decoded) = decode_audio_analysis(&url).await
                && loading_src.get_untracked() == url
            {
                analysis.set(Some(decoded));
            }
        });
    };

    // Trigger decoding when src changes
    Effect::new(move |_| {
        let cur = src.get();
        is_playing.set(false);
        menu_open.set(false);
        current_time.set(0.0);
        duration.set(0.0);
        match cur {
            Some(url) if !url.is_empty() && (eager || url.starts_with("blob:")) => {
                load_peaks(url);
            }
            _ => {
                loading_src.set(String::new());
                analysis.set(None);
            }
        }
    });

    // Repaint canvas reactively when peaks or playback time change
    Effect::new(move |_| {
        let data = analysis.get();
        let cur = current_time.get();
        let dur = duration.get();
        let ratio = if dur > 0.0 && dur.is_finite() {
            cur / dur
        } else {
            0.0
        };
        if let Some(canvas) = canvas_ref.get() {
            draw_waveform(&canvas, data.as_ref(), ratio, accent);
        }
    });

    // Repaint on container resize; ResizeGuard disconnects automatically on unmount.
    struct ResizeGuard(ResizeObserver, Closure<dyn FnMut(js_sys::Array)>);
    impl Drop for ResizeGuard {
        fn drop(&mut self) {
            self.0.disconnect();
            let _ = &self.1;
        }
    }
    let resize_guard = StoredValue::new_local(Option::<ResizeGuard>::None);
    Effect::new(move |_| {
        let Some(wave_el) = wave_ref.get() else {
            return;
        };
        let canvas_node = canvas_ref;
        let cb = Closure::<dyn FnMut(js_sys::Array)>::new(move |_| {
            if let Some(canvas) = canvas_node.get_untracked() {
                let data = analysis.get_untracked();
                let dur = duration.get_untracked();
                let cur = current_time.get_untracked();
                let ratio = if dur > 0.0 && dur.is_finite() {
                    cur / dur
                } else {
                    0.0
                };
                draw_waveform(&canvas, data.as_ref(), ratio, accent);
            }
        });
        if let Ok(observer) = ResizeObserver::new(cb.as_ref().unchecked_ref()) {
            let elem: &web_sys::Element = wave_el.as_ref();
            observer.observe(elem);
            resize_guard.set_value(Some(ResizeGuard(observer, cb)));
        }
    });

    let seek_to_client_x = move |client_x: f64| {
        let Some(audio) = audio_ref.get_untracked() else {
            return;
        };
        let dur = audio.duration();
        if !dur.is_finite() || dur <= 0.0 {
            return;
        }
        let Some(wave) = wave_ref.get_untracked() else {
            return;
        };
        let rect = wave.get_bounding_client_rect();
        if rect.width() <= 0.0 {
            return;
        }
        let ratio = ((client_x - rect.left()) / rect.width()).clamp(0.0, 1.0);
        audio.set_current_time(ratio * dur);
        current_time.set(ratio * dur);
    };

    let toggle_play = move |_| {
        let Some(audio) = audio_ref.get_untracked() else {
            return;
        };
        if audio.paused() {
            pause_all_audio_except(Some(&audio));
            if let Some(url) = src.get_untracked() {
                load_peaks(url);
            }
            if let Ok(promise) = audio.play() {
                let st_err = st;
                spawn_local(async move {
                    if let Err(err) = wasm_bindgen_futures::JsFuture::from(promise).await {
                        let msg = err
                            .as_string()
                            .unwrap_or_else(|| "Playback failed".to_owned());
                        st_err.toast(msg, true);
                    }
                });
            }
        } else {
            let _ = audio.pause();
        }
    };

    let base_download_meta = move || -> Option<(String, String)> {
        let raw_src = src.get()?;
        if raw_src.is_empty() || raw_src.starts_with("blob:") {
            return None;
        }
        let base_name = download_name
            .get()
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| {
                raw_src
                    .rsplit(['/', '\\'])
                    .next()
                    .unwrap_or("audio.wav")
                    .to_owned()
            });
        Some((raw_src, base_name))
    };

    let ratio_pct = move || {
        let dur = duration.get();
        if dur > 0.0 && dur.is_finite() {
            ((current_time.get() / dur) * 100.0).round() as i32
        } else {
            0
        }
    };

    view! {
        <div
            class=move || if is_playing.get() { "player is-playing" } else { "player" }
            hidden=move || src.get().is_none_or(|s| s.is_empty())
        >
            <button
                type="button"
                class="player-toggle"
                aria-label=move || st.t(if is_playing.get() { Msg::Pause } else { Msg::Play })
                on:click=toggle_play
            >
                <Icon kind=IconKind::Play class="i-play" />
                <Icon kind=IconKind::Pause class="i-pause" />
            </button>
            <div
                node_ref=wave_ref
                class="player-wave"
                role="slider"
                tabindex="0"
                aria-label=move || st.t(Msg::Seek)
                aria-valuemin="0"
                aria-valuemax="100"
                aria-valuenow=ratio_pct
                on:pointerdown=move |ev: PointerEvent| {
                    if let Some(wave) = wave_ref.get_untracked() {
                        let _ = wave.set_pointer_capture(ev.pointer_id());
                    }
                    dragging.set(true);
                    seek_to_client_x(ev.client_x() as f64);
                }
                on:pointermove=move |ev: PointerEvent| {
                    if dragging.get_untracked() {
                        seek_to_client_x(ev.client_x() as f64);
                    }
                }
                on:pointerup=move |_| dragging.set(false)
                on:lostpointercapture=move |_| dragging.set(false)
                on:keydown=move |ev: KeyboardEvent| {
                    let step = match ev.key().as_str() {
                        "ArrowRight" => 5.0,
                        "ArrowLeft" => -5.0,
                        _ => return,
                    };
                    if let Some(audio) = audio_ref.get_untracked() {
                        let dur = audio.duration();
                        if dur.is_finite() && dur > 0.0 {
                            ev.prevent_default();
                            let next = (audio.current_time() + step).clamp(0.0, dur);
                            audio.set_current_time(next);
                            current_time.set(next);
                        }
                    }
                }
            >
                <canvas node_ref=canvas_ref></canvas>
            </div>
            <div class="player-side">
                {move || {
                    analysis.get().map(|a| {
                        view! {
                            <span class="player-peak mono" title=move || st.t(Msg::PeakLabel)>
                                {format_dbfs(a.peak_dbfs)}
                            </span>
                        }
                    })
                }}
                <span class="player-time mono">
                    {move || {
                        let cur = current_time.get();
                        let dur = duration.get();
                        if dur.is_finite() && dur > 0.0 {
                            format!("{} / {}", format_timecode(cur), format_timecode(dur))
                        } else {
                            format_timecode(cur)
                        }
                    }}
                </span>
                <div class="player-vol">
                    <button
                        type="button"
                        class=move || {
                            if effective_vol() <= 0.001 {
                                "icon-btn player-mute is-muted"
                            } else {
                                "icon-btn player-mute"
                            }
                        }
                        aria-label=move || st.t(if effective_vol() <= 0.001 { Msg::Unmute } else { Msg::Mute })
                        title=move || st.t(if effective_vol() <= 0.001 { Msg::Unmute } else { Msg::Mute })
                        aria-pressed=move || if effective_vol() <= 0.001 { "true" } else { "false" }
                        on:click=move |_| st.toggle_player_mute()
                    >
                        {move || {
                            if effective_vol() <= 0.001 {
                                view! { <Icon kind=IconKind::VolumeMute /> }.into_any()
                            } else {
                                view! { <Icon kind=IconKind::Volume /> }.into_any()
                            }
                        }}
                    </button>
                    <input
                        type="range"
                        class="player-vol-range"
                        min="0"
                        max="1"
                        step="0.02"
                        aria-label=move || st.t(Msg::Volume)
                        title=move || format!("{} {:.0}%", st.t(Msg::Volume), effective_vol() * 100.0)
                        prop:value=move || format!("{:.2}", effective_vol())
                        style=move || format!("--val: {:.0}%", effective_vol() * 100.0)
                        on:input=move |ev| {
                            if let Ok(v) = event_target_value(&ev).parse::<f64>() {
                                st.set_player_volume(v);
                            }
                        }
                    />
                </div>
                <div
                    node_ref=menu_wrap_ref
                    class=move || {
                        if !can_download() && reserve_menu_slot {
                            "player-more is-spacer"
                        } else if menu_open.get() {
                            "player-more is-open"
                        } else {
                            "player-more"
                        }
                    }
                    hidden=move || !can_download() && !reserve_menu_slot
                >
                    <button
                        type="button"
                        class="icon-btn player-more-btn"
                        aria-label=move || st.t(Msg::Download)
                        title=move || st.t(Msg::Download)
                        aria-haspopup="menu"
                        aria-expanded=move || if menu_open.get() { "true" } else { "false" }
                        tabindex=move || if !can_download() { "-1" } else { "0" }
                        on:click=move |_| {
                            if can_download() {
                                menu_open.update(|o| *o = !*o);
                            }
                        }
                    >
                        <Icon kind=IconKind::MoreVertical />
                    </button>
                    {move || {
                        if !menu_open.get() {
                            return None;
                        }
                        let (raw_src, base_name) = base_download_meta()?;
                        Some(view! {
                            <div
                                class="player-menu"
                                role="menu"
                                aria-label=move || st.t(Msg::DownloadFormat)
                            >
                                <div class="player-menu-head">{move || st.t(Msg::Download)}</div>
                                {if formats.is_empty() {
                                    let (href, name) = format_download_link(&raw_src, &base_name, None);
                                    view! {
                                        <a
                                            class="player-menu-item"
                                            role="menuitem"
                                            href=href
                                            download=name
                                            on:click=move |_| menu_open.set(false)
                                        >
                                            <Icon kind=IconKind::Download />
                                            <span>{move || st.t(Msg::Download)}</span>
                                        </a>
                                    }.into_any()
                                } else {
                                    formats
                                        .iter()
                                        .map(|&fmt| {
                                            let (href, name) = format_download_link(&raw_src, &base_name, Some(fmt));
                                            view! {
                                                <a
                                                    class="player-menu-item"
                                                    role="menuitem"
                                                    href=href
                                                    download=name
                                                    on:click=move |_| menu_open.set(false)
                                                >
                                                    <Icon kind=IconKind::Download />
                                                    <span class="mono">{fmt.to_ascii_uppercase()}</span>
                                                </a>
                                            }
                                        })
                                        .collect_view()
                                        .into_any()
                                }}
                            </div>
                        })
                    }}
                </div>
            </div>
            <audio
                node_ref=audio_ref
                preload="metadata"
                src=move || src.get().unwrap_or_default()
                on:timeupdate=move |_| {
                    if let Some(a) = audio_ref.get_untracked() {
                        current_time.set(a.current_time());
                    }
                }
                on:durationchange=move |_| {
                    if let Some(a) = audio_ref.get_untracked() {
                        let d = a.duration();
                        if d.is_finite() {
                            duration.set(d);
                        }
                    }
                }
                on:loadedmetadata=move |_| {
                    if let Some(a) = audio_ref.get_untracked() {
                        a.set_volume(st.player_volume.get_untracked().clamp(0.0, 1.0));
                        a.set_muted(st.player_muted.get_untracked());
                        let d = a.duration();
                        if d.is_finite() {
                            duration.set(d);
                        }
                        current_time.set(a.current_time());
                    }
                }
                on:play=move |_| {
                    if let Some(a) = audio_ref.get_untracked() {
                        a.set_volume(st.player_volume.get_untracked().clamp(0.0, 1.0));
                        a.set_muted(st.player_muted.get_untracked());
                    }
                    is_playing.set(true);
                    if let Some(cb) = on_play_start {
                        cb.run(());
                    }
                    if let Some(url) = src.get_untracked() {
                        load_peaks(url);
                    }
                }
                on:pause=move |_| is_playing.set(false)
                on:ended=move |_| is_playing.set(false)
            ></audio>
        </div>
    }.into_any()
}

/// Mastering Desk signature control: synchronized A/B auditioning strip comparing source vs converted voice.
#[component]
pub fn AbTakeStrip() -> AnyView {
    let st = use_studio();

    let source_url = Signal::derive(move || st.preview_urls.get().get("sAudio").cloned());
    let source_name = Signal::derive(move || {
        st.selected_files
            .get()
            .get("sAudio")
            .and_then(|v| v.first().map(|f| f.name()))
    });
    let result_url = Signal::derive(move || st.s_out_track.get().map(|t| t.url));
    let result_name = Signal::derive(move || st.s_out_track.get().map(|t| t.name));

    let has_source = move || source_url.get().is_some();
    let has_result = move || result_url.get().is_some();

    let switch_ab = move |target: char| {
        let prev = st.s_ab_active.get_untracked();
        if prev == target {
            return;
        }
        let src_el = st.ab_source_audio.get_untracked();
        let res_el = st.ab_result_audio.get_untracked();
        let (from_el, to_el) = if target == 'B' {
            (src_el, res_el)
        } else {
            (res_el, src_el)
        };
        st.s_ab_active.set(target);
        if let (Some(from), Some(to)) = (from_el, to_el) {
            let was_playing = !from.paused();
            let t = from.current_time();
            let _ = from.pause();
            let to_dur = to.duration();
            if to_dur.is_finite() && to_dur > 0.0 {
                to.set_current_time(t.min(to_dur));
            } else {
                to.set_current_time(t);
            }
            if was_playing {
                pause_all_audio_except(Some(&to));
                let _ = to.play();
            }
        }
    };

    view! {
        <div
            class="ab-deck"
            hidden=move || !has_source() && !has_result()
        >
            <header class="ab-head">
                <span class="ab-title">{move || st.t(Msg::AbCompareLabel)}</span>
                <div class="ab-switch" role="group" aria-label=move || st.t(Msg::AbCompareLabel)>
                    <button
                        type="button"
                        class=move || if st.s_ab_active.get() == 'A' { "ab-btn is-active" } else { "ab-btn" }
                        disabled=move || !has_source()
                        on:click=move |_| switch_ab('A')
                    >
                        {move || st.t(Msg::SourceTake)}
                    </button>
                    <button
                        type="button"
                        class=move || if st.s_ab_active.get() == 'B' { "ab-btn is-active" } else { "ab-btn" }
                        disabled=move || !has_result()
                        on:click=move |_| switch_ab('B')
                    >
                        {move || st.t(Msg::ConvertedTake)}
                    </button>
                </div>
                <span class="ab-shortcut hint">{move || st.t(Msg::AbHint)}</span>
            </header>

            <div class=move || if st.s_ab_active.get() == 'A' { "ab-lane is-selected" } else { "ab-lane" } hidden=move || !has_source()>
                <span class="ab-lane-tag mono">"A"</span>
                <WaveformPlayer
                    src=source_url
                    download_name=source_name
                    accent=false
                    eager=true
                    reserve_menu_slot=true
                    external_audio_ref=st.ab_source_audio
                    on_play_start=Callback::new(move |()| st.s_ab_active.set('A'))
                />
            </div>

            <div class=move || if st.s_ab_active.get() == 'B' { "ab-lane is-selected" } else { "ab-lane" } hidden=move || !has_result()>
                <span class="ab-lane-tag mono is-accent">"B"</span>
                <WaveformPlayer
                    src=result_url
                    download_name=result_name
                    accent=true
                    eager=true
                    reserve_menu_slot=true
                    formats=&["wav", "flac", "mp3", "m4a"]
                    external_audio_ref=st.ab_result_audio
                    on_play_start=Callback::new(move |()| st.s_ab_active.set('B'))
                />
            </div>

            <p class="ab-placeholder hint" hidden=move || has_result() || !has_source()>
                {move || st.t(Msg::NoConvertedYet)}
            </p>
        </div>
    }.into_any()
}

#[component]
pub fn TrackGroupsView(groups: RwSignal<Vec<TrackGroup>>) -> AnyView {
    let st = use_studio();
    view! {
        <div class="results" hidden=move || groups.get().is_empty()>
            {move || {
                let list = groups.get();
                let single_item = list.len() == 1 && list[0].tracks.len() == 1;
                list.into_iter()
                    .map(|group| {
                        let group_name = group.name.clone();
                        let suffixes = group.suffixes.clone();
                        view! {
                            <div class="result-group">
                                {group_name.map(|name| view! { <span class="result-name">{name}</span> })}
                                {group
                                    .tracks
                                    .into_iter()
                                    .enumerate()
                                    .map(|(idx, track)| {
                                        let suffix = suffixes.get(idx).cloned();
                                        let is_accent = suffix.as_deref() == Some("cover") || single_item;
                                        let url_sig = Signal::derive(move || Some(track.url.clone()));
                                        let name_sig = Signal::derive(move || Some(track.name.clone()));
                                        view! {
                                            <div class="result-track">
                                                {suffix.map(|s| {
                                                    view! {
                                                        <span class="result-label">
                                                            {move || stem_label(st.lang.get(), &s)}
                                                        </span>
                                                    }
                                                })}
                                                <WaveformPlayer
                                                    src=url_sig
                                                    download_name=name_sig
                                                    accent=is_accent
                                                    eager=is_accent
                                                    formats=&["wav", "flac", "mp3", "m4a"]
                                                />
                                            </div>
                                        }
                                    })
                                    .collect_view()}
                            </div>
                        }
                    })
                    .collect_view()
            }}
        </div>
    }.into_any()
}

#[component]
pub fn FactsList(rows: Signal<Vec<(String, String)>>) -> AnyView {
    view! {
        <dl class="facts mono" hidden=move || rows.get().is_empty()>
            {move || {
                rows.get()
                    .into_iter()
                    .flat_map(|(k, v)| [view! { <dt>{k}</dt> }.into_any(), view! { <dd>{v}</dd> }.into_any()])
                    .collect_view()
            }}
        </dl>
    }.into_any()
}

pub struct ConversionFields<'a> {
    pub pitch: &'a str,
    pub f0: &'a str,
    pub index_rate: &'a str,
    pub resample_sr: &'a str,
    pub precision: &'a str,
    pub nvc2_steps: &'a str,
    pub nvc2_ode: &'a str,
    pub nvc2_cfg: &'a str,
    pub uses_index: bool,
}

pub fn build_conversion_settings(
    st: StudioState,
    fields: ConversionFields<'_>,
) -> Result<api::ConversionSettingsPayload, String> {
    let err_hint = st.t(Msg::Settings);
    let pitch_val = parse_required_number(fields.pitch, st.t(Msg::Pitch), -48.0, 48.0, err_hint)?;
    let resample_val = parse_required_number(
        fields.resample_sr,
        st.t(Msg::Resample),
        0.0,
        192000.0,
        err_hint,
    )? as u32;
    let index_val = if fields.uses_index {
        parse_required_number(fields.index_rate, st.t(Msg::IndexRate), 0.0, 1.0, err_hint)?
    } else {
        0.0
    };
    let steps_val =
        parse_required_number(fields.nvc2_steps, st.t(Msg::Nvc2Steps), 1.0, 64.0, err_hint)? as u16;
    let cfg_val = parse_optional_number(fields.nvc2_cfg, st.t(Msg::Nvc2Cfg), 0.0, 5.0, err_hint)?;
    Ok(api::ConversionSettingsPayload {
        pitch: pitch_val,
        f0_method: fields.f0.to_owned(),
        index_rate: index_val,
        resample_sr: resample_val,
        precision: if fields.precision.is_empty() {
            "auto".to_owned()
        } else {
            fields.precision.to_owned()
        },
        nvc2_steps: steps_val,
        nvc2_ode_method: if fields.nvc2_ode.is_empty() {
            "midpoint".to_owned()
        } else {
            fields.nvc2_ode.to_owned()
        },
        nvc2_cfg: cfg_val,
    })
}

pub fn require_non_empty(val: &str, err_msg: &str) -> Result<String, String> {
    let trimmed = val.trim();
    if trimmed.is_empty() {
        Err(err_msg.to_owned())
    } else {
        Ok(trimmed.to_owned())
    }
}

pub const BUILTIN_PRETRAINS: [&str; 3] = [
    "assets/pretrained_nvc2/nvc_v3.pt",
    "assets/pretrained_nvc2/nvc_v2_5.pt",
    "assets/pretrained_nvc2/nvc_v2.pt",
];

pub fn train_pretrain_options(installed: &[String]) -> Vec<String> {
    let mut options: Vec<String> = BUILTIN_PRETRAINS.iter().map(|&p| p.to_owned()).collect();
    for path in installed {
        if !options.iter().any(|existing| existing == path) {
            options.push(path.clone());
        }
    }
    options
}

pub fn pretrain_display_name(path: &str) -> String {
    let file = path.rsplit(['/', '\\']).next().unwrap_or(path);
    match file {
        "nvc_v3.pt" | "ckpt_100000.pt" => "NVC V3".to_owned(),
        "nvc_v2.pt" | "ckpt_60000.pt" => "NVC V2".to_owned(),
        "nvc_v2_5.pt" | "ckpt_15000.pt" => "NVC V2.5".to_owned(),
        other => other.to_owned(),
    }
}

pub fn validation_fail(st: StudioState, slot: JobSlot, message: String) {
    st.pane(slot).update(|p| {
        p.log = message.clone();
        p.is_error = true;
    });
    st.toast(message, true);
}

#[cfg(test)]
mod pretrain_label_tests {
    use super::{pretrain_display_name, train_pretrain_options};

    #[test]
    fn maps_canonical_and_legacy_pretrain_filenames() {
        assert_eq!(pretrain_display_name("assets/pretrained_nvc2/nvc_v3.pt"), "NVC V3");
        assert_eq!(pretrain_display_name("assets/pretrained_nvc2/ckpt_100000.pt"), "NVC V3");
        assert_eq!(pretrain_display_name("assets/pretrained_nvc2/nvc_v2.pt"), "NVC V2");
        assert_eq!(pretrain_display_name("assets/pretrained_nvc2/ckpt_60000.pt"), "NVC V2");
        assert_eq!(pretrain_display_name("assets/pretrained_nvc2/nvc_v2_5.pt"), "NVC V2.5");
        assert_eq!(pretrain_display_name("assets/pretrained_nvc2/ckpt_15000.pt"), "NVC V2.5");
        assert_eq!(pretrain_display_name("assets/pretrained_nvc2/custom.pt"), "custom.pt");
    }

    #[test]
    fn train_pretrain_options_always_offers_v3_v25_v2_with_v3_default() {
        let opts = train_pretrain_options(&[
            "assets/pretrained_nvc2/nvc_v3.pt".to_owned(),
            "assets/pretrained_nvc2/custom.pt".to_owned(),
        ]);
        assert_eq!(
            opts,
            vec![
                "assets/pretrained_nvc2/nvc_v3.pt",
                "assets/pretrained_nvc2/nvc_v2_5.pt",
                "assets/pretrained_nvc2/nvc_v2.pt",
                "assets/pretrained_nvc2/custom.pt",
            ]
        );
        let empty = train_pretrain_options(&[]);
        assert_eq!(
            empty,
            vec![
                "assets/pretrained_nvc2/nvc_v3.pt",
                "assets/pretrained_nvc2/nvc_v2_5.pt",
                "assets/pretrained_nvc2/nvc_v2.pt",
            ]
        );
    }
}
