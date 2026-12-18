use leptos::prelude::*;

use crate::api::CoverJobRequest;
use crate::i18n::Msg;
use crate::jobs::JobSlot;
use crate::state::{Tab, remember_bool, remember_str, use_studio};
use crate::ui::controls::{
    DropZone, JobActionBar, LogConsole, RangeNumber, SegLabel, SegOption, SegmentedGroup,
    SwitchRow, TrackGroupsView, VoiceSection, WaveformPlayer, parse_optional_number,
    parse_required_number, require_non_empty, validation_fail,
};

#[component]
pub fn CoverPanel() -> AnyView {
    let st = use_studio();
    let index_disabled = Signal::derive(move || !st.cover_voice.uses_index());
    let cover_missing = Signal::derive(move || !st.options.get().cover);
    let drop_title = RwSignal::new(Msg::DropSongs);
    let inst_title = RwSignal::new(Msg::DropInstrumental);

    Effect::new(move |_| {
        let is_vocals = st.c_source.get() == "vocals";
        drop_title.set(if is_vocals {
            Msg::DropVocals
        } else {
            Msg::DropSongs
        });
    });

    let preview_src = Signal::derive(move || st.preview_urls.get().get("cFiles").cloned());
    let preview_name = Signal::derive(move || {
        st.selected_files
            .get()
            .get("cFiles")
            .and_then(|v| v.first().map(|f| f.name()))
    });

    let run_cover = Callback::new(move |()| {
        if !st.options.get_untracked().cover {
            validation_fail(st, JobSlot::Cover, st.t(Msg::CoverMissing).to_owned());
            return;
        }
        let model = match require_non_empty(
            &st.cover_voice.model.get_untracked(),
            st.t(Msg::ChooseVoice),
        ) {
            Ok(v) => v,
            Err(msg) => {
                validation_fail(st, JobSlot::Cover, msg);
                return;
            }
        };
        let vocals_only = st.c_source.get_untracked() == "vocals";
        let input = st.c_in.get_untracked().trim().to_owned();
        let mut files = if input.is_empty() {
            st.files_for("cFiles")
        } else {
            Vec::new()
        };
        if input.is_empty() && files.is_empty() {
            validation_fail(st, JobSlot::Cover, st.t(Msg::ChooseAudio).to_owned());
            return;
        }
        let inst_file = if vocals_only && input.is_empty() {
            st.files_for("cInstFile").into_iter().next()
        } else {
            None
        };
        if let Some(inst) = inst_file.clone() {
            if files.len() != 1 {
                validation_fail(
                    st,
                    JobSlot::Cover,
                    st.t(Msg::OneVocalForInstrumental).to_owned(),
                );
                return;
            }
            files.push(inst);
        }

        let err_hint = st.t(Msg::Settings);
        let pitch = match parse_required_number(
            &st.c_pitch.get_untracked(),
            st.t(Msg::Pitch),
            -24.0,
            24.0,
            err_hint,
        ) {
            Ok(v) => v,
            Err(msg) => {
                validation_fail(st, JobSlot::Cover, msg);
                return;
            }
        };
        let index_rate = if st.cover_voice.uses_index() {
            match parse_required_number(
                &st.c_index_rate.get_untracked(),
                st.t(Msg::IndexRate),
                0.0,
                1.0,
                err_hint,
            ) {
                Ok(v) => v,
                Err(msg) => {
                    validation_fail(st, JobSlot::Cover, msg);
                    return;
                }
            }
        } else {
            0.0
        };
        let vocal_gain = match parse_required_number(
            &st.c_vocal_gain.get_untracked(),
            st.t(Msg::VocalGain),
            -12.0,
            12.0,
            err_hint,
        ) {
            Ok(v) => v,
            Err(msg) => {
                validation_fail(st, JobSlot::Cover, msg);
                return;
            }
        };
        let nvc2_steps = match parse_required_number(
            &st.c_nvc2_steps.get_untracked(),
            st.t(Msg::Nvc2Steps),
            1.0,
            64.0,
            err_hint,
        ) {
            Ok(v) => v as u16,
            Err(msg) => {
                validation_fail(st, JobSlot::Cover, msg);
                return;
            }
        };
        let nvc2_cfg = match parse_optional_number(
            &st.c_nvc2_cfg.get_untracked(),
            st.t(Msg::Nvc2Cfg),
            0.0,
            5.0,
            err_hint,
        ) {
            Ok(v) => v,
            Err(msg) => {
                validation_fail(st, JobSlot::Cover, msg);
                return;
            }
        };

        let c_out = st.c_out.get_untracked().trim().to_owned();
        let c_inst = st.c_inst_path.get_untracked().trim().to_owned();
        let req = CoverJobRequest {
            operation: "cover",
            model,
            speaker_id: st.cover_voice.speaker_id(),
            use_cache: st.c_use_cache.get_untracked(),
            index_rate,
            pitch,
            f0_method: st.c_f0.get_untracked(),
            vocals_only,
            backing: st.c_backing.get_untracked(),
            dry: !st.c_reverb.get_untracked(),
            vocal_gain,
            format: st.c_fmt.get_untracked(),
            device: st.c_device.get_untracked(),
            precision: st.c_precision.get_untracked(),
            nvc2_steps,
            nvc2_ode_method: st.c_nvc2_ode.get_untracked(),
            nvc2_cfg,
            input: (!input.is_empty()).then_some(input),
            output: (!c_out.is_empty()).then_some(c_out),
            instrumental: (vocals_only && inst_file.is_none() && !c_inst.is_empty())
                .then_some(c_inst),
            instrumental_upload: inst_file.is_some(),
        };
        if let Ok(json) = serde_json::to_value(req) {
            st.start_job(JobSlot::Cover, json, files);
        }
    });

    view! {
        <section class="panel" hidden=move || st.active_tab.get() != Tab::Cover>
            <header class="page-head">
                <h1>{move || st.t(Msg::CoverTitle)}</h1>
                <p>{move || st.t(Msg::CoverLead)}</p>
            </header>
            <p class="notice" hidden=move || !cover_missing.get()>
                {move || st.t(Msg::CoverMissing)}
            </p>
            <div class="work">
                {view! {
                    <div class="col">
                    <VoiceSection prefix="c" voice=st.cover_voice show_unload=false />

                    <section class="desk-section">
                        <header class="section-head">
                            <h2>{move || st.t(Msg::Settings)}</h2>
                        </header>
                        <div class="stack">
                            <div class="grid">
                                <label class="field" for="cPitch">
                                    <span class="label">{move || st.t(Msg::Pitch)}</span>
                                    <input
                                        id="cPitch"
                                        type="number"
                                        min="-24"
                                        max="24"
                                        step="1"
                                        prop:value=move || st.c_pitch.get()
                                        on:input=move |ev| {
                                            let next = event_target_value(&ev);
                                            st.c_pitch.set(next.clone());
                                            remember_str(st, "field:cPitch", next);
                                        }
                                    />
                                </label>
                                <label class="field" for="cF0">
                                    <span class="label">{move || st.t(Msg::F0Method)}</span>
                                    <select
                                        id="cF0"
                                        prop:value=move || st.c_f0.get()
                                        on:change=move |ev| {
                                            let next = event_target_value(&ev);
                                            st.c_f0.set(next.clone());
                                            remember_str(st, "field:cF0", next);
                                        }
                                    >
                                        <option value="rmvpe" disabled=move || !st.options.get().pitch.rmvpe>"RMVPE"</option>
                                        <option value="rmcpe" disabled=move || !st.options.get().pitch.rmcpe>"RMCPE"</option>
                                        <option value="fcpe" disabled=move || !st.options.get().pitch.fcpe>"FCPE"</option>
                                    </select>
                                </label>
                            </div>

                            <RangeNumber
                                id="cIndexRate"
                                draft_key="field:cIndexRate"
                                label=Msg::IndexRate
                                value=st.c_index_rate
                                min="0"
                                max="1"
                                step="0.01"
                                hint=Msg::IndexRateHint
                                disabled=index_disabled
                            />

                            <div class="field">
                                <span class="label">{move || st.t(Msg::Backing)}</span>
                                <SegmentedGroup
                                    name="cBacking"
                                    draft_key="radio:cBacking"
                                    selected=st.c_backing
                                    options=vec![
                                        SegOption { value: "convert", label: SegLabel::I18n(Msg::BackingConvert) },
                                        SegOption { value: "keep", label: SegLabel::I18n(Msg::BackingKeep) },
                                        SegOption { value: "drop", label: SegLabel::I18n(Msg::BackingDrop) },
                                    ]
                                />
                                <small class="hint">{move || st.t(Msg::BackingHint)}</small>
                            </div>

                            <SwitchRow
                                id="cReverb"
                                draft_key="field:cReverb"
                                label=Msg::RebuildReverb
                                checked=st.c_reverb
                                hint=Msg::RebuildReverbHint
                            />

                            <RangeNumber
                                id="cVocalGain"
                                draft_key="field:cVocalGain"
                                label=Msg::VocalGain
                                value=st.c_vocal_gain
                                min="-12"
                                max="12"
                                step="0.5"
                                hint=Msg::VocalGainHint
                            />

                            <details
                                class="more"
                                prop:open=move || st.c_details_open.get()
                                on:toggle=move |ev| {
                                    if let Some(el) = ev.target().and_then(|t| wasm_bindgen::JsCast::dyn_into::<web_sys::HtmlDetailsElement>(t).ok()) {
                                        let open = el.open();
                                        st.c_details_open.set(open);
                                        remember_bool(st, "details:cover:fineTuning", open);
                                    }
                                }
                            >
                                <summary>{move || st.t(Msg::FineTuning)}</summary>
                                <div class="stack">
                                    <RangeNumber
                                        id="cNvc2Steps"
                                        draft_key="field:cNvc2Steps"
                                        label=Msg::Nvc2Steps
                                        value=st.c_nvc2_steps
                                        min="1"
                                        max="64"
                                        step="1"
                                    />
                                    <div class="grid">
                                        <label class="field" for="cNvc2Ode">
                                            <span class="label">{move || st.t(Msg::Nvc2OdeMethod)}</span>
                                            <select
                                                id="cNvc2Ode"
                                                prop:value=move || st.c_nvc2_ode.get()
                                                on:change=move |ev| {
                                                    let next = event_target_value(&ev);
                                                    st.c_nvc2_ode.set(next.clone());
                                                    remember_str(st, "field:cNvc2Ode", next);
                                                }
                                            >
                                                <option value="midpoint">"Midpoint"</option>
                                                <option value="euler">"Euler"</option>
                                                <option value="heun">"Heun"</option>
                                            </select>
                                        </label>
                                        <label class="field" for="cNvc2Cfg">
                                            <span class="label">{move || st.t(Msg::Nvc2Cfg)}</span>
                                            <input
                                                id="cNvc2Cfg"
                                                type="number"
                                                min="0"
                                                max="5"
                                                step="0.05"
                                                placeholder=move || st.t(Msg::Automatic)
                                                prop:value=move || st.c_nvc2_cfg.get()
                                                on:input=move |ev| {
                                                    let next = event_target_value(&ev);
                                                    st.c_nvc2_cfg.set(next.clone());
                                                    remember_str(st, "field:cNvc2Cfg", next);
                                                }
                                            />
                                        </label>
                                    </div>
                                    <div class="grid">
                                        <label class="field" for="cPrecision">
                                            <span class="label">{move || st.t(Msg::Precision)}</span>
                                            <select
                                                id="cPrecision"
                                                prop:value=move || st.c_precision.get()
                                                on:change=move |ev| {
                                                    let next = event_target_value(&ev);
                                                    st.c_precision.set(next.clone());
                                                    remember_str(st, "field:cPrecision", next);
                                                }
                                            >
                                                <option value="auto">{move || st.t(Msg::Automatic)}</option>
                                                <option value="fp32">"FP32"</option>
                                            </select>
                                        </label>
                                        <label class="field" for="cDevice">
                                            <span class="label">{move || st.t(Msg::Device)}</span>
                                            <select
                                                id="cDevice"
                                                prop:value=move || st.c_device.get()
                                                on:change=move |ev| {
                                                    let next = event_target_value(&ev);
                                                    st.c_device.set(next.clone());
                                                    remember_str(st, "field:cDevice", next);
                                                }
                                            >
                                                <option value="auto">{move || st.t(Msg::Automatic)}</option>
                                                <option value="cpu">"CPU"</option>
                                            </select>
                                        </label>
                                    </div>
                                    <small class="hint">{move || st.t(Msg::CoverDeviceHint)}</small>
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
                            <h2>{move || st.t(Msg::Source)}</h2>
                            <SegmentedGroup
                                name="cSource"
                                draft_key="radio:cSource"
                                selected=st.c_source
                                compact=true
                                options=vec![
                                    SegOption { value: "song", label: SegLabel::I18n(Msg::SourceSong) },
                                    SegOption { value: "vocals", label: SegLabel::I18n(Msg::SourceVocals) },
                                ]
                            />
                        </header>
                        <div class="stack">
                            <DropZone
                                id="cFiles"
                                accept="audio/*,.mkv,.webm,.mp4"
                                multiple=true
                                title=drop_title
                            />
                            <WaveformPlayer
                                src=preview_src
                                download_name=preview_name
                                eager=true
                            />
                            <label class="field" for="cIn">
                                <span class="label">{move || st.t(Msg::SongPath)}</span>
                                <input
                                    id="cIn"
                                    type="text"
                                    spellcheck="false"
                                    autocomplete="off"
                                    placeholder="music/song.flac"
                                    prop:value=move || st.c_in.get()
                                    on:input=move |ev| {
                                        let next = event_target_value(&ev);
                                        st.c_in.set(next.clone());
                                        remember_str(st, "field:cIn", next);
                                    }
                                />
                            </label>

                            <div class="stack" hidden=move || st.c_source.get() != "vocals">
                                <DropZone
                                    id="cInstFile"
                                    accept="audio/*,.mkv,.webm,.mp4"
                                    multiple=false
                                    title=inst_title
                                    hint=Msg::InstrumentalHint
                                />
                                <label class="field" for="cInstPath">
                                    <span class="label">{move || st.t(Msg::InstrumentalPath)}</span>
                                    <input
                                        id="cInstPath"
                                        type="text"
                                        spellcheck="false"
                                        autocomplete="off"
                                        prop:value=move || st.c_inst_path.get()
                                        on:input=move |ev| {
                                            let next = event_target_value(&ev);
                                            st.c_inst_path.set(next.clone());
                                            remember_str(st, "field:cInstPath", next);
                                        }
                                    />
                                </label>
                            </div>

                            <div class="grid">
                                <label class="field" for="cOut">
                                    <span class="label">{move || st.t(Msg::OutFolderOptional)}</span>
                                    <input
                                        id="cOut"
                                        type="text"
                                        spellcheck="false"
                                        autocomplete="off"
                                        placeholder="covers"
                                        prop:value=move || st.c_out.get()
                                        on:input=move |ev| {
                                            let next = event_target_value(&ev);
                                            st.c_out.set(next.clone());
                                            remember_str(st, "field:cOut", next);
                                        }
                                    />
                                </label>
                                <div class="field">
                                    <span class="label">{move || st.t(Msg::ExportFormat)}</span>
                                    <SegmentedGroup
                                        name="cFmt"
                                        draft_key="radio:cFmt"
                                        selected=st.c_fmt
                                        options=vec![
                                            SegOption { value: "wav", label: SegLabel::Text("wav") },
                                            SegOption { value: "flac", label: SegLabel::Text("flac") },
                                            SegOption { value: "mp3", label: SegLabel::Text("mp3") },
                                            SegOption { value: "m4a", label: SegLabel::Text("m4a") },
                                        ]
                                    />
                                </div>
                            </div>

                            <SwitchRow
                                id="cUseCache"
                                draft_key="field:cUseCache"
                                label=Msg::CoverCache
                                checked=st.c_use_cache
                                hint=Msg::CoverCacheHint
                            />

                            <JobActionBar
                                job_slot=JobSlot::Cover
                                primary_label=Msg::MakeCover
                                primary_disabled=cover_missing
                                on_run=run_cover
                            />
                            <LogConsole job_slot=JobSlot::Cover />
                            <TrackGroupsView groups=st.c_results />
                        </div>
                    </section>
                </div>
                }.into_any()}
            </div>
        </section>
    }.into_any()
}
