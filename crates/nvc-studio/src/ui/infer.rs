use leptos::prelude::*;

use crate::api::{BatchJobRequest, SingleJobRequest};
use crate::i18n::Msg;
use crate::jobs::JobSlot;
use crate::state::{StudioState, remember_str, use_studio};
use crate::ui::controls::{
    AbTakeStrip, ConversionFields, DropZone, JobActionBar, LogConsole, RangeNumber, SegLabel,
    SegOption, SegmentedGroup, SwitchRow, TrackGroupsView, VoiceSection, build_conversion_settings,
    require_non_empty, validation_fail,
};

fn f0_disabled(st: &StudioState, method: &str) -> bool {
    let p = &st.options.get().pitch;
    match method {
        "rmvpe" => !p.rmvpe,
        "fcpe" => !p.fcpe,
        "rmcpe" => !p.rmcpe,
        _ => false,
    }
}

#[component]
pub fn InferPanel() -> AnyView {
    let st = use_studio();
    let index_disabled = Signal::derive(move || !st.infer_voice.uses_index());
    let single_drop_title = RwSignal::new(Msg::DropAudio);
    let batch_drop_title = RwSignal::new(Msg::DropMany);

    let build_base_request =
        move || -> Result<(String, Option<i64>, crate::api::ConversionSettingsPayload), String> {
            let model = require_non_empty(
                &st.infer_voice.model.get_untracked(),
                st.t(Msg::ChooseVoice),
            )?;
            let speaker_id = st.infer_voice.speaker_id();
            let settings = build_conversion_settings(
                st,
                ConversionFields {
                    pitch: &st.i_pitch.get_untracked(),
                    f0: &st.i_f0.get_untracked(),
                    index_rate: &st.i_index_rate.get_untracked(),
                    resample_sr: &st.i_resample.get_untracked(),
                    precision: &st.i_precision.get_untracked(),
                    nvc2_steps: &st.i_nvc2_steps.get_untracked(),
                    nvc2_ode: &st.i_nvc2_ode.get_untracked(),
                    nvc2_cfg: &st.i_nvc2_cfg.get_untracked(),
                    uses_index: st.infer_voice.uses_index(),
                },
            )?;
            Ok((model, speaker_id, settings))
        };

    let run_single = Callback::new(move |()| {
        let files = st.files_for("sAudio");
        if files.is_empty() {
            validation_fail(st, JobSlot::Single, st.t(Msg::ChooseAudio).to_owned());
            return;
        }
        let (model, speaker_id, settings) = match build_base_request() {
            Ok(v) => v,
            Err(msg) => {
                validation_fail(st, JobSlot::Single, msg);
                return;
            }
        };
        let req = SingleJobRequest {
            operation: "single",
            model,
            speaker_id,
            device: st.i_device.get_untracked(),
            settings,
            auto_register: st.i_auto_register.get_untracked(),
        };
        if let Ok(json) = serde_json::to_value(req) {
            st.start_job(JobSlot::Single, json, vec![files[0].clone()]);
        }
    });

    let run_batch = Callback::new(move |()| {
        let input = st.b_in.get_untracked().trim().to_owned();
        let files = if input.is_empty() {
            st.files_for("bFiles")
        } else {
            Vec::new()
        };
        if input.is_empty() && files.is_empty() {
            validation_fail(st, JobSlot::Batch, st.t(Msg::ChooseAudio).to_owned());
            return;
        }
        let output = match require_non_empty(&st.b_out.get_untracked(), st.t(Msg::ChooseOutput)) {
            Ok(v) => v,
            Err(msg) => {
                validation_fail(st, JobSlot::Batch, msg);
                return;
            }
        };
        let (model, speaker_id, settings) = match build_base_request() {
            Ok(v) => v,
            Err(msg) => {
                validation_fail(st, JobSlot::Batch, msg);
                return;
            }
        };
        let req = BatchJobRequest {
            operation: "batch",
            model,
            speaker_id,
            device: st.i_device.get_untracked(),
            settings,
            auto_register: st.i_auto_register.get_untracked(),
            input,
            output,
            format: st.b_fmt.get_untracked(),
            recursive: st.b_recursive.get_untracked(),
            overwrite: st.b_overwrite.get_untracked(),
        };
        if let Ok(json) = serde_json::to_value(req) {
            st.start_job(JobSlot::Batch, json, files);
        }
    });

    view! {
        <section class="panel" hidden=move || st.active_tab.get() != crate::state::Tab::Infer>
            <header class="page-head">
                <h1>{move || st.t(Msg::InferTitle)}</h1>
            </header>
            <div class="work">
                {view! {
                    <div class="col">
                    <VoiceSection prefix="i" voice=st.infer_voice show_unload=true />

                    <section class="desk-section">
                        <header class="section-head">
                            <h2>{move || st.t(Msg::Settings)}</h2>
                        </header>
                        <div class="stack">
                            <div class="grid">
                                <label class="field" for="iPitch">
                                    <span class="label">{move || st.t(Msg::Pitch)}</span>
                                    <input
                                        id="iPitch"
                                        type="number"
                                        min="-48"
                                        max="48"
                                        step="0.1"
                                        prop:value=move || st.i_pitch.get()
                                        on:input=move |ev| {
                                            let next = event_target_value(&ev);
                                            st.i_pitch.set(next.clone());
                                            remember_str(st, "field:iPitch", next);
                                        }
                                    />
                                </label>
                                <label class="field" for="iResample">
                                    <span class="label">{move || st.t(Msg::Resample)}</span>
                                    <input
                                        id="iResample"
                                        type="number"
                                        min="0"
                                        max="192000"
                                        step="1"
                                        title=move || st.t(Msg::ResampleHint)
                                        prop:value=move || st.i_resample.get()
                                        on:input=move |ev| {
                                            let next = event_target_value(&ev);
                                            st.i_resample.set(next.clone());
                                            remember_str(st, "field:iResample", next);
                                        }
                                    />
                                    <small class="hint">{move || st.t(Msg::ResampleHint)}</small>
                                </label>
                            </div>

                            <div class="field">
                                <span class="label">{move || st.t(Msg::F0Method)}</span>
                                <SegmentedGroup
                                    name="iF0"
                                    draft_key="radio:iF0"
                                    selected=st.i_f0
                                    disabled_fn=f0_disabled
                                    options=vec![
                                        SegOption { value: "rmvpe", label: SegLabel::Text("RMVPE") },
                                        SegOption { value: "fcpe", label: SegLabel::Text("FCPE") },
                                        SegOption { value: "rmcpe", label: SegLabel::Text("RMCPE") },
                                    ]
                                />
                            </div>

                            <RangeNumber
                                id="iIndexRate"
                                draft_key="field:iIndexRate"
                                label=Msg::IndexRate
                                value=st.i_index_rate
                                min="0"
                                max="1"
                                step="0.01"
                                hint=Msg::IndexRateHint
                                disabled=index_disabled
                            />

                            <RangeNumber
                                id="iNvc2Steps"
                                draft_key="field:iNvc2Steps"
                                label=Msg::Nvc2Steps
                                value=st.i_nvc2_steps
                                min="1"
                                max="64"
                                step="1"
                                hint=Msg::Nvc2StepsHint
                            />

                            <SwitchRow
                                id="iAutoRegister"
                                draft_key="field:iAutoRegister"
                                label=Msg::AutoRegister
                                checked=st.i_auto_register
                                hint=Msg::AutoRegisterHint
                            />

                            <details
                                class="more"
                                prop:open=move || st.i_details_open.get()
                                on:toggle=move |ev| {
                                    if let Some(el) = ev.target().and_then(|t| wasm_bindgen::JsCast::dyn_into::<web_sys::HtmlDetailsElement>(t).ok()) {
                                        let open = el.open();
                                        st.i_details_open.set(open);
                                        crate::state::remember_bool(st, "details:infer:fineTuning", open);
                                    }
                                }
                            >
                                <summary>{move || st.t(Msg::FineTuning)}</summary>
                                <div class="stack">
                                    <div class="grid">
                                        <label class="field" for="iNvc2Ode">
                                            <span class="label">{move || st.t(Msg::Nvc2OdeMethod)}</span>
                                            <select
                                                id="iNvc2Ode"
                                                prop:value=move || st.i_nvc2_ode.get()
                                                on:change=move |ev| {
                                                    let next = event_target_value(&ev);
                                                    st.i_nvc2_ode.set(next.clone());
                                                    remember_str(st, "field:iNvc2Ode", next);
                                                }
                                            >
                                                <option value="midpoint">"Midpoint"</option>
                                                <option value="euler">"Euler"</option>
                                                <option value="heun">"Heun"</option>
                                            </select>
                                        </label>
                                        <label class="field" for="iNvc2Cfg">
                                            <span class="label">{move || st.t(Msg::Nvc2Cfg)}</span>
                                            <input
                                                id="iNvc2Cfg"
                                                type="number"
                                                min="0"
                                                max="5"
                                                step="0.05"
                                                placeholder=move || st.t(Msg::Automatic)
                                                prop:value=move || st.i_nvc2_cfg.get()
                                                on:input=move |ev| {
                                                    let next = event_target_value(&ev);
                                                    st.i_nvc2_cfg.set(next.clone());
                                                    remember_str(st, "field:iNvc2Cfg", next);
                                                }
                                            />
                                        </label>
                                    </div>
                                    <small class="hint">{move || st.t(Msg::Nvc2CfgHint)}</small>
                                    <div class="grid">
                                        <label class="field" for="iPrecision">
                                            <span class="label">{move || st.t(Msg::Precision)}</span>
                                            <select
                                                id="iPrecision"
                                                prop:value=move || st.i_precision.get()
                                                on:change=move |ev| {
                                                    let next = event_target_value(&ev);
                                                    st.i_precision.set(next.clone());
                                                    remember_str(st, "field:iPrecision", next);
                                                }
                                            >
                                                <option value="auto">{move || st.t(Msg::Automatic)}</option>
                                                <option value="fp32">"FP32"</option>
                                            </select>
                                        </label>
                                        <label class="field" for="iDevice">
                                            <span class="label">{move || st.t(Msg::Device)}</span>
                                            <select
                                                id="iDevice"
                                                prop:value=move || st.i_device.get()
                                                on:change=move |ev| {
                                                    let next = event_target_value(&ev);
                                                    st.i_device.set(next.clone());
                                                    remember_str(st, "field:iDevice", next);
                                                }
                                            >
                                                <option value="auto">{move || st.t(Msg::Automatic)}</option>
                                                <option value="cpu">"CPU"</option>
                                            </select>
                                        </label>
                                    </div>
                                </div>
                            </details>
                        </div>
                    </section>
                </div>
                }.into_any()}

                {view! {
                    <div class="col take">
                    <section class="desk-section">
                        <header class="section-head">
                            <h2>{move || st.t(Msg::Take)}</h2>
                            <SegmentedGroup
                                name="iMode"
                                draft_key="radio:iMode"
                                selected=st.i_mode
                                compact=true
                                options=vec![
                                    SegOption { value: "single", label: SegLabel::I18n(Msg::SingleInfer) },
                                    SegOption { value: "batch", label: SegLabel::I18n(Msg::BatchInfer) },
                                ]
                            />
                        </header>

                        {view! {
                            <div class="stack" hidden=move || st.i_mode.get() != "single">
                            <DropZone
                                id="sAudio"
                                accept="audio/*,.mkv,.webm,.mp4"
                                multiple=false
                                title=single_drop_title
                            />
                            <JobActionBar
                                job_slot=JobSlot::Single
                                primary_label=Msg::Convert
                                on_run=run_single
                            />
                            <LogConsole job_slot=JobSlot::Single />
                            <AbTakeStrip />
                        </div>
                        }.into_any()}

                        {view! {
                            <div class="stack" hidden=move || st.i_mode.get() != "batch">
                            <p class="hint">{move || st.t(Msg::BatchNote)}</p>
                            <label class="field" for="bIn">
                                <span class="label">{move || st.t(Msg::InFolder)}</span>
                                <input
                                    id="bIn"
                                    type="text"
                                    spellcheck="false"
                                    autocomplete="off"
                                    placeholder="audio/input"
                                    prop:value=move || st.b_in.get()
                                    on:input=move |ev| {
                                        let next = event_target_value(&ev);
                                        st.b_in.set(next.clone());
                                        remember_str(st, "field:bIn", next);
                                    }
                                />
                            </label>
                            <DropZone
                                id="bFiles"
                                accept="audio/*,.mkv,.webm,.mp4"
                                multiple=true
                                title=batch_drop_title
                            />
                            <div class="grid">
                                <label class="field" for="bOut">
                                    <span class="label">{move || st.t(Msg::OutFolder)}</span>
                                    <input
                                        id="bOut"
                                        type="text"
                                        spellcheck="false"
                                        prop:value=move || st.b_out.get()
                                        on:input=move |ev| {
                                            let next = event_target_value(&ev);
                                            st.b_out.set(next.clone());
                                            remember_str(st, "field:bOut", next);
                                        }
                                    />
                                </label>
                                <div class="field">
                                    <span class="label">{move || st.t(Msg::ExportFormat)}</span>
                                    <SegmentedGroup
                                        name="bFmt"
                                        draft_key="radio:bFmt"
                                        selected=st.b_fmt
                                        options=vec![
                                            SegOption { value: "wav", label: SegLabel::Text("wav") },
                                            SegOption { value: "flac", label: SegLabel::Text("flac") },
                                            SegOption { value: "mp3", label: SegLabel::Text("mp3") },
                                            SegOption { value: "m4a", label: SegLabel::Text("m4a") },
                                        ]
                                    />
                                </div>
                            </div>
                            <div class="row">
                                <SwitchRow
                                    id="bRecursive"
                                    draft_key="field:bRecursive"
                                    label=Msg::Recursive
                                    checked=st.b_recursive
                                />
                                <SwitchRow
                                    id="bOverwrite"
                                    draft_key="field:bOverwrite"
                                    label=Msg::Overwrite
                                    checked=st.b_overwrite
                                />
                            </div>
                            <JobActionBar
                                job_slot=JobSlot::Batch
                                primary_label=Msg::Convert
                                on_run=run_batch
                            />
                            <LogConsole job_slot=JobSlot::Batch />
                            <TrackGroupsView groups=st.b_results />
                        </div>
                        }.into_any()}
                    </section>
                </div>
                }.into_any()}
            </div>
        </section>
    }.into_any()
}
