use leptos::prelude::*;
use leptos::task::spawn_local;

use crate::api::{self, ImportRequest, ModelInfo, encode_uri_component};
use crate::i18n::{Msg, format_one};
use crate::jobs::JobSlot;
use crate::state::{Tab, format_inspect_rows, remember_str, use_studio};
use crate::ui::controls::{
    DropZone, FactsList, Icon, IconKind, JobActionBar, LogConsole, SegLabel, SegOption,
    SegmentedGroup, pretrain_display_name, require_non_empty, validation_fail,
};

#[component]
pub fn LibraryPanel() -> AnyView {
    let st = use_studio();
    let drop_title = RwSignal::new(Msg::LibDropZip);
    let inspect_busy = RwSignal::new(false);

    let inspect_rows = Signal::derive(move || {
        let lang = st.lang.get();
        st.last_inspected
            .get()
            .map(|info| format_inspect_rows(lang, &info))
            .unwrap_or_default()
    });

    let run_import = Callback::new(move |()| {
        let target = st.lib_target.get_untracked();
        let name = st.lib_name.get_untracked().trim().to_owned();
        let url = st.lib_url.get_untracked().trim().to_owned();
        let files = st.files_for("libFile");
        if url.is_empty() && files.is_empty() {
            validation_fail(st, JobSlot::Library, st.t(Msg::ChooseUrlOrFile).to_owned());
            return;
        }
        let req = ImportRequest {
            operation: "import",
            target,
            name: (!name.is_empty()).then_some(name),
            url: (!url.is_empty()).then_some(url),
        };
        if let Ok(json) = serde_json::to_value(req) {
            st.start_job(JobSlot::Library, json, files);
        }
    });

    let run_inspect = move |_| {
        let path = match require_non_empty(&st.ins_path.get_untracked(), st.t(Msg::ChooseVoice)) {
            Ok(v) => v,
            Err(msg) => {
                st.ins_error.set(Some(msg.clone()));
                st.toast(msg, true);
                return;
            }
        };
        inspect_busy.set(true);
        st.ins_error.set(None);
        spawn_local(async move {
            let lang = st.lang.get_untracked();
            let url = format!("/api/studio/inspect?path={}", encode_uri_component(&path));
            match api::get_json::<ModelInfo>(&url, true, lang).await {
                Ok(info) => {
                    st.last_inspected.set(Some(info));
                }
                Err(err) => {
                    st.last_inspected.set(None);
                    st.ins_error.set(Some(err.message.clone()));
                    st.toast(err.message, true);
                }
            }
            inspect_busy.set(false);
        });
    };

    let delete_confirmed = move |name: String| {
        st.confirm_delete_voice.set(None);
        spawn_local(async move {
            let lang = st.lang.get_untracked();
            let url = format!("/api/studio/voice/{}", encode_uri_component(&name));
            match api::delete_empty(&url, lang).await {
                Ok(()) => {
                    st.toast(format_one(st.t(Msg::VoiceDeleted), &name), false);
                    st.refresh_options().await;
                }
                Err(err) => st.explain(&err, None),
            }
        });
    };

    view! {
        <section class="panel" hidden=move || st.active_tab.get() != Tab::Library>
            <header class="page-head">
                <h1>{move || st.t(Msg::LibTitle)}</h1>
                <p>{move || st.t(Msg::LibLead)}</p>
            </header>
            <div class="work even">
                {view! {
                    <div class="col">
                    <section class="desk-section">
                        <header class="section-head">
                            <h2>{move || st.t(Msg::LibImport)}</h2>
                            <SegmentedGroup
                                name="libTarget"
                                draft_key="radio:libTarget"
                                selected=st.lib_target
                                compact=true
                                options=vec![
                                    SegOption { value: "voice", label: SegLabel::I18n(Msg::LibVoice) },
                                    SegOption { value: "pretrain", label: SegLabel::I18n(Msg::LibPretrain) },
                                ]
                            />
                        </header>
                        <div class="stack">
                            <label class="field" for="libUrl">
                                <span class="label">{move || st.t(Msg::LibUrl)}</span>
                                <input
                                    id="libUrl"
                                    type="url"
                                    spellcheck="false"
                                    autocomplete="off"
                                    placeholder="https://"
                                    prop:value=move || st.lib_url.get()
                                    on:input=move |ev| {
                                        let next = event_target_value(&ev);
                                        st.lib_url.set(next.clone());
                                        remember_str(st, "field:libUrl", next);
                                    }
                                />
                            </label>
                            <DropZone
                                id="libFile"
                                accept=".zip,.pt,.pth"
                                multiple=false
                                title=drop_title
                                hint=Msg::LibDropHint
                            />
                            <label class="field" for="libName">
                                <span class="label">{move || st.t(Msg::ImportName)}</span>
                                <input
                                    id="libName"
                                    type="text"
                                    spellcheck="false"
                                    autocomplete="off"
                                    prop:value=move || st.lib_name.get()
                                    on:input=move |ev| {
                                        let next = event_target_value(&ev);
                                        st.lib_name.set(next.clone());
                                        remember_str(st, "field:libName", next);
                                    }
                                />
                            </label>
                            <JobActionBar
                                job_slot=JobSlot::Library
                                primary_label=Msg::LibImportBtn
                                on_run=run_import
                            />
                            <LogConsole job_slot=JobSlot::Library />
                        </div>
                    </section>

                    <section class="desk-section">
                        <header class="section-head">
                            <h2>{move || st.t(Msg::Inspect)}</h2>
                        </header>
                        <div class="stack">
                            <label class="field" for="insPath">
                                <span class="label">{move || st.t(Msg::ModelPath)}</span>
                                <input
                                    id="insPath"
                                    list="modelNames"
                                    type="text"
                                    spellcheck="false"
                                    prop:value=move || st.ins_path.get()
                                    on:input=move |ev| {
                                        let next = event_target_value(&ev);
                                        st.ins_path.set(next.clone());
                                        remember_str(st, "field:insPath", next);
                                    }
                                />
                            </label>
                            <div class="actions">
                                <button
                                    type="button"
                                    class="btn primary"
                                    disabled=move || inspect_busy.get()
                                    on:click=run_inspect
                                >
                                    {move || st.t(Msg::Inspect)}
                                </button>
                            </div>
                            {move || {
                                st.ins_error.get().map(|err| {
                                    view! { <pre class="log is-error" aria-live="polite">{err}</pre> }
                                })
                            }}
                            <FactsList rows=inspect_rows />
                        </div>
                    </section>
                </div>
                }.into_any()}

                {view! {
                    <div class="col">
                    <section class="desk-section">
                        <header class="section-head">
                            <h2>{move || st.t(Msg::InstalledVoices)}</h2>
                            <span class="meta mono">{move || st.options.get().models.len().to_string()}</span>
                        </header>
                        <ul class="list mono">
                            {move || {
                                let models = st.options.get().models;
                                if models.is_empty() {
                                    vec![view! {
                                        <li><span class="empty-row">{move || st.t(Msg::NoVoices)}</span></li>
                                    }.into_any()]
                                } else {
                                    models
                                        .into_iter()
                                        .map(|name| {
                                            let name_dl = name.clone();
                                            let name_dl_aria = name.clone();
                                            let name_del_aria = name.clone();
                                            let name_del = name.clone();
                                            let name_confirm = name.clone();
                                            let name_prompt = name.clone();
                                            let name_row = name.clone();
                                            let href = format!("/api/studio/export/{}", encode_uri_component(&name));
                                            let is_confirming = move || st.confirm_delete_voice.get().as_deref() == Some(name_row.as_str());
                                            view! {
                                                <li class="voice-item">
                                                    <div class="voice-row">
                                                        <span class="voice-name">{name.clone()}</span>
                                                        <span class="actions tight">
                                                            <a
                                                                class="icon-btn"
                                                                href=href
                                                                download=name_dl
                                                                title=move || st.t(Msg::DownloadModel)
                                                                aria-label=move || format!("{} · {}", st.t(Msg::DownloadModel), name_dl_aria)
                                                            >
                                                                <Icon kind=IconKind::Download />
                                                            </a>
                                                            <button
                                                                type="button"
                                                                class="icon-btn"
                                                                title=move || st.t(Msg::DeleteVoice)
                                                                aria-label=move || format!("{} · {}", st.t(Msg::DeleteVoice), name_del_aria)
                                                                on:click=move |_| st.confirm_delete_voice.set(Some(name_del.clone()))
                                                            >
                                                                <Icon kind=IconKind::Trash />
                                                            </button>
                                                        </span>
                                                    </div>
                                                    <div class="confirm-bar" hidden=move || !is_confirming()>
                                                        <span class="confirm-text">
                                                            {move || format_one(st.t(Msg::DeleteVoicePrompt), &name_prompt)}
                                                        </span>
                                                        <span class="actions tight">
                                                            <button
                                                                type="button"
                                                                class="btn danger compact-btn"
                                                                on:click=move |_| delete_confirmed(name_confirm.clone())
                                                            >
                                                                {move || st.t(Msg::DeleteConfirmAction)}
                                                            </button>
                                                            <button
                                                                type="button"
                                                                class="btn compact-btn"
                                                                on:click=move |_| st.confirm_delete_voice.set(None)
                                                            >
                                                                {move || st.t(Msg::CancelAction)}
                                                            </button>
                                                        </span>
                                                    </div>
                                                </li>
                                            }.into_any()
                                        })
                                        .collect()
                                }
                            }}
                        </ul>
                        <div class="sub">
                            <h3>{move || st.t(Msg::InstalledPretrains)}</h3>
                            <ul class="list mono">
                                {move || {
                                    let list = st.options.get().nvc2_pretrains;
                                    if list.is_empty() {
                                        vec![view! {
                                            <li><span class="empty-row">{move || st.t(Msg::NoPretrains)}</span></li>
                                        }.into_any()]
                                    } else {
                                        list.into_iter()
                                            .map(|path| {
                                                let lbl = pretrain_display_name(&path);
                                                view! {
                                                    <li>
                                                        <span class="voice-name" title=path>{lbl}</span>
                                                    </li>
                                                }.into_any()
                                            })
                                            .collect()
                                    }
                                }}
                            </ul>
                        </div>
                    </section>
                </div>
                }.into_any()}
            </div>

            <datalist id="modelNames">
                {move || {
                    st.options
                        .get()
                        .models
                        .into_iter()
                        .map(|m| view! { <option value=m /> })
                        .collect_view()
                }}
            </datalist>
        </section>
    }.into_any()
}
