use leptos::prelude::*;

use crate::api::SeparateJobRequest;
use crate::i18n::{Msg, preset_label};
use crate::jobs::JobSlot;
use crate::state::{Tab, remember_str, use_studio};
use crate::ui::controls::{
    DropZone, JobActionBar, LogConsole, SegLabel, SegOption, SegmentedGroup, SwitchRow,
    TrackGroupsView, require_non_empty, validation_fail,
};

#[component]
pub fn SeparatePanel() -> AnyView {
    let st = use_studio();
    let drop_title = RwSignal::new(Msg::DropMany);

    let preset_info = move || {
        let lang = st.lang.get();
        let selected = st.p_model.get();
        st.options
            .get()
            .presets
            .into_iter()
            .find(|p| p.id == selected)
            .map(|p| {
                if p.installed {
                    p.checkpoint
                } else {
                    format!(
                        "{} · {}",
                        p.checkpoint,
                        crate::i18n::t(lang, Msg::DownloadsOnUse)
                    )
                }
            })
            .unwrap_or_default()
    };

    let run_separate = Callback::new(move |()| {
        let input = st.p_in.get_untracked().trim().to_owned();
        let files = if input.is_empty() {
            st.files_for("pFiles")
        } else {
            Vec::new()
        };
        if input.is_empty() && files.is_empty() {
            validation_fail(st, JobSlot::Separate, st.t(Msg::ChooseAudio).to_owned());
            return;
        }
        let output = match require_non_empty(&st.p_vocal.get_untracked(), st.t(Msg::ChooseOutput)) {
            Ok(v) => v,
            Err(msg) => {
                validation_fail(st, JobSlot::Separate, msg);
                return;
            }
        };
        let sec = st.p_residual.get_untracked().trim().to_owned();
        let req = SeparateJobRequest {
            operation: "separate",
            input,
            preset: st.p_model.get_untracked(),
            output,
            secondary_output: (!sec.is_empty()).then_some(sec),
            format: st.p_fmt.get_untracked(),
            overwrite: st.p_overwrite.get_untracked(),
            device: st.p_device.get_untracked(),
        };
        if let Ok(json) = serde_json::to_value(req) {
            st.start_job(JobSlot::Separate, json, files);
        }
    });

    view! {
        <section class="panel" hidden=move || st.active_tab.get() != Tab::Separate>
            <header class="page-head">
                <h1>{move || st.t(Msg::SepTitle)}</h1>
            </header>
            <div class="work">
                {view! {
                    <div class="col">
                    <section class="desk-section">
                        <header class="section-head">
                            <h2>{move || st.t(Msg::SepModel)}</h2>
                        </header>
                        <div class="stack">
                            <label class="field" for="pModel">
                                <span class="label">{move || st.t(Msg::SepMode)}</span>
                                <select
                                    id="pModel"
                                    prop:value=move || st.p_model.get()
                                    on:change=move |ev| {
                                        let next = event_target_value(&ev);
                                        st.p_model.set(next.clone());
                                        remember_str(st, "field:pModel", next);
                                    }
                                >
                                    {move || {
                                        let lang = st.lang.get();
                                        let suffix = crate::i18n::t(lang, Msg::DownloadsOnUse);
                                        st.options
                                            .get()
                                            .presets
                                            .into_iter()
                                            .map(|p| {
                                                let id = p.id.clone();
                                                let base = preset_label(lang, &p.id, &p.label);
                                                let text = if p.installed {
                                                    base
                                                } else {
                                                    format!("{base} · {suffix}")
                                                };
                                                view! {
                                                    <option value=id.clone() selected=move || st.p_model.get() == id>
                                                        {text}
                                                    </option>
                                                }
                                            })
                                            .collect_view()
                                    }}
                                </select>
                            </label>
                            <p class="meta mono">{preset_info}</p>
                            <div class="grid">
                                <label class="field" for="pVocal">
                                    <span class="label">{move || st.t(Msg::VocalFolder)}</span>
                                    <input
                                        id="pVocal"
                                        type="text"
                                        spellcheck="false"
                                        prop:value=move || st.p_vocal.get()
                                        on:input=move |ev| {
                                            let next = event_target_value(&ev);
                                            st.p_vocal.set(next.clone());
                                            remember_str(st, "field:pVocal", next);
                                        }
                                    />
                                </label>
                                <label class="field" for="pResidual">
                                    <span class="label">{move || st.t(Msg::ResidualFolder)}</span>
                                    <input
                                        id="pResidual"
                                        type="text"
                                        spellcheck="false"
                                        prop:value=move || st.p_residual.get()
                                        on:input=move |ev| {
                                            let next = event_target_value(&ev);
                                            st.p_residual.set(next.clone());
                                            remember_str(st, "field:pResidual", next);
                                        }
                                    />
                                </label>
                            </div>
                            <div class="field">
                                <span class="label">{move || st.t(Msg::ExportFormat)}</span>
                                <SegmentedGroup
                                    name="pFmt"
                                    draft_key="radio:pFmt"
                                    selected=st.p_fmt
                                    options=vec![
                                        SegOption { value: "wav", label: SegLabel::Text("wav") },
                                        SegOption { value: "flac", label: SegLabel::Text("flac") },
                                        SegOption { value: "mp3", label: SegLabel::Text("mp3") },
                                        SegOption { value: "m4a", label: SegLabel::Text("m4a") },
                                    ]
                                />
                            </div>
                            <label class="field" for="pDevice">
                                <span class="label">{move || st.t(Msg::Device)}</span>
                                <select
                                    id="pDevice"
                                    prop:value=move || st.p_device.get()
                                    on:change=move |ev| {
                                        let next = event_target_value(&ev);
                                        st.p_device.set(next.clone());
                                        remember_str(st, "field:pDevice", next);
                                    }
                                >
                                    <option value="auto">{move || st.t(Msg::Automatic)}</option>
                                    <option value="cpu">"CPU"</option>
                                </select>
                            </label>
                            <SwitchRow
                                id="sepOverwrite"
                                draft_key="field:sepOverwrite"
                                label=Msg::Overwrite
                                checked=st.p_overwrite
                            />
                        </div>
                    </section>
                </div>
                }.into_any()}

                {view! {
                    <div class="col take">
                    <section class="desk-section">
                        <header class="section-head">
                            <h2>{move || st.t(Msg::Source)}</h2>
                        </header>
                        <div class="stack">
                            <label class="field" for="pIn">
                                <span class="label">{move || st.t(Msg::InFolder)}</span>
                                <input
                                    id="pIn"
                                    type="text"
                                    spellcheck="false"
                                    autocomplete="off"
                                    prop:value=move || st.p_in.get()
                                    on:input=move |ev| {
                                        let next = event_target_value(&ev);
                                        st.p_in.set(next.clone());
                                        remember_str(st, "field:pIn", next);
                                    }
                                />
                            </label>
                            <DropZone
                                id="pFiles"
                                accept="audio/*,.mkv,.webm,.mp4"
                                multiple=true
                                title=drop_title
                            />
                            <JobActionBar
                                job_slot=JobSlot::Separate
                                primary_label=Msg::Separate
                                on_run=run_separate
                            />
                            <LogConsole job_slot=JobSlot::Separate />
                            <TrackGroupsView groups=st.p_results />
                        </div>
                    </section>
                </div>
                }.into_any()}
            </div>
        </section>
    }.into_any()
}
