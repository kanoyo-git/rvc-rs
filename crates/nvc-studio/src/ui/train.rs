use leptos::prelude::*;

use crate::api::{FinetuneNvc2Request, InstallEmbedderRequest, encode_uri_component};
use crate::i18n::{Msg, format_one};
use crate::jobs::JobSlot;
use crate::state::{Tab, remember_bool, remember_str, use_studio};
use crate::ui::controls::{
    DropZone, Icon, IconKind, JobActionBar, LogConsole, SegLabel, SegOption, SegmentedGroup,
    SwitchRow, parse_optional_number, parse_required_number, pretrain_display_name,
    require_non_empty, train_pretrain_options, validation_fail,
};

#[component]
pub fn TrainPanel() -> AnyView {
    let st = use_studio();
    let drop_title = RwSignal::new(Msg::DropNvc2Audio);

    let selected_embedder = move || {
        let sel = st.nvc2_pretrain.get();
        let file = sel.rsplit(['/', '\\']).next().unwrap_or(&sel);
        if file == "nvc_v3.pt" || file == "ckpt_100000.pt" {
            ("mhubert147", "mHuBERT-147")
        } else {
            ("contentvec", "ContentVec")
        }
    };

    let embedder_installed = move || {
        let (emb_id, _) = selected_embedder();
        st.options
            .get()
            .embedders
            .iter()
            .any(|e| e.name == emb_id && e.installed)
    };

    let embedder_status = move || {
        let (_, emb_label) = selected_embedder();
        let state_msg = if embedder_installed() {
            Msg::Installed
        } else {
            Msg::DownloadsOnTrain
        };
        format!("{emb_label} · {}", st.t(state_msg))
    };

    let run_train = Callback::new(move |()| {
        let name =
            match require_non_empty(&st.exp_name.get_untracked(), st.t(Msg::ChooseExperiment)) {
                Ok(v) => v,
                Err(msg) => {
                    validation_fail(st, JobSlot::Train, msg);
                    return;
                }
            };
        let pre_sel = st.nvc2_pretrain.get_untracked();
        let pretrain_raw = if pre_sel == "custom" {
            st.nvc2_pretrain_path.get_untracked()
        } else {
            pre_sel
        };
        let pretrain = match require_non_empty(&pretrain_raw, st.t(Msg::PretrainedPathMissing)) {
            Ok(v) => v,
            Err(msg) => {
                validation_fail(st, JobSlot::Train, msg);
                return;
            }
        };
        let input_path = st.nvc2_input_path.get_untracked().trim().to_owned();
        let files = st.files_for("nvc2InputFiles");
        if !input_path.is_empty() && !files.is_empty() {
            validation_fail(st, JobSlot::Train, st.t(Msg::Nvc2InputBoth).to_owned());
            return;
        }
        if input_path.is_empty() && files.is_empty() {
            validation_fail(st, JobSlot::Train, st.t(Msg::ChooseDataset).to_owned());
            return;
        }

        let err_hint = st.t(Msg::Settings);
        let auto_steps = st.nvc2_auto_steps.get_untracked();
        let steps = match parse_required_number(
            &st.nvc2_steps.get_untracked(),
            st.t(Msg::Nvc2TrainSteps),
            10.0,
            50000.0,
            err_hint,
        ) {
            Ok(v) => v as usize,
            Err(_) if auto_steps => 2500,
            Err(msg) => {
                validation_fail(st, JobSlot::Train, msg);
                return;
            }
        };
        let save_every = match parse_required_number(
            &st.nvc2_save_every.get_untracked(),
            st.t(Msg::Nvc2SaveEvery),
            10.0,
            50000.0,
            err_hint,
        ) {
            Ok(v) => v as usize,
            Err(msg) => {
                validation_fail(st, JobSlot::Train, msg);
                return;
            }
        };
        let batch_size = match parse_required_number(
            &st.nvc2_batch.get_untracked(),
            st.t(Msg::Nvc2Batch),
            1.0,
            32.0,
            err_hint,
        ) {
            Ok(v) => v as usize,
            Err(msg) => {
                validation_fail(st, JobSlot::Train, msg);
                return;
            }
        };
        let lr = match parse_required_number(
            &st.nvc2_lr.get_untracked(),
            st.t(Msg::Nvc2Lr),
            1e-5,
            0.01,
            err_hint,
        ) {
            Ok(v) => v,
            Err(msg) => {
                validation_fail(st, JobSlot::Train, msg);
                return;
            }
        };
        let heldout_tail_sec = match parse_required_number(
            &st.nvc2_heldout.get_untracked(),
            st.t(Msg::Nvc2Heldout),
            0.0,
            600.0,
            err_hint,
        ) {
            Ok(v) => v,
            Err(msg) => {
                validation_fail(st, JobSlot::Train, msg);
                return;
            }
        };
        let seed = match parse_optional_number(
            &st.nvc2_seed.get_untracked(),
            st.t(Msg::Seed),
            0.0,
            u64::MAX as f64,
            err_hint,
        ) {
            Ok(v) => v.map(|n| n as u64),
            Err(msg) => {
                validation_fail(st, JobSlot::Train, msg);
                return;
            }
        };
        let l2sp_weight = match parse_optional_number(
            &st.nvc2_l2sp.get_untracked(),
            st.t(Msg::Nvc2L2sp),
            0.0,
            10.0,
            err_hint,
        ) {
            Ok(v) => v,
            Err(msg) => {
                validation_fail(st, JobSlot::Train, msg);
                return;
            }
        };
        let null_cfg_prob = match parse_optional_number(
            &st.nvc2_null_cfg.get_untracked(),
            st.t(Msg::Nvc2NullCfg),
            0.0,
            1.0,
            err_hint,
        ) {
            Ok(v) => v,
            Err(msg) => {
                validation_fail(st, JobSlot::Train, msg);
                return;
            }
        };
        let pitch_perturb = match parse_optional_number(
            &st.nvc2_pitch_perturb.get_untracked(),
            st.t(Msg::Nvc2PitchPerturb),
            0.0,
            12.0,
            err_hint,
        ) {
            Ok(v) => v,
            Err(msg) => {
                validation_fail(st, JobSlot::Train, msg);
                return;
            }
        };
        let degrade_prob = match parse_optional_number(
            &st.nvc2_degrade_prob.get_untracked(),
            st.t(Msg::Nvc2DegradeProb),
            0.0,
            1.0,
            err_hint,
        ) {
            Ok(v) => v,
            Err(msg) => {
                validation_fail(st, JobSlot::Train, msg);
                return;
            }
        };

        st.nvc2_exported_model.set(None);
        let req = FinetuneNvc2Request {
            operation: "finetune_nvc2",
            pretrain,
            input: (!input_path.is_empty()).then_some(input_path),
            name,
            steps,
            batch_size,
            save_every,
            heldout_tail_sec,
            lr,
            device: st.nvc2_device.get_untracked(),
            f0_method: st.nvc2_f0.get_untracked(),
            seed,
            no_v3_ft: st.nvc2_no_v3.get_untracked(),
            auto_steps,
            l2sp_weight,
            null_cfg_prob,
            pitch_perturb,
            degrade_prob,
        };
        if let Ok(json) = serde_json::to_value(req) {
            st.start_job(JobSlot::Train, json, files);
        }
    });

    let install_embedder = move |_: web_sys::MouseEvent| {
        let (emb_id, _) = selected_embedder();
        let req = InstallEmbedderRequest {
            operation: "install_embedder",
            embedder: emb_id,
        };
        if let Ok(json) = serde_json::to_value(req) {
            st.start_job(JobSlot::Train, json, Vec::new());
        }
    };

    view! {
        <section class="panel" hidden=move || st.active_tab.get() != Tab::Train>
            <header class="page-head">
                <h1>{move || st.t(Msg::Nvc2TrainStep)}</h1>
                <p>{move || st.t(Msg::Nvc2TrainLead)}</p>
            </header>
            <div class="work">
                {view! {
                    <div class="col">
                    <section class="desk-section">
                        <header class="section-head">
                            <h2>{move || st.t(Msg::Nvc2SourceCard)}</h2>
                        </header>
                        <div class="stack">
                            <label class="field" for="expName">
                                <span class="label">{move || st.t(Msg::VoiceName)}</span>
                                <input
                                    id="expName"
                                    type="text"
                                    spellcheck="false"
                                    autocomplete="off"
                                    placeholder="my_voice"
                                    prop:value=move || st.exp_name.get()
                                    on:input=move |ev| {
                                        let next = event_target_value(&ev);
                                        st.exp_name.set(next.clone());
                                        remember_str(st, "field:expName", next);
                                    }
                                />
                            </label>
                            <label class="field" for="nvc2Pretrain">
                                <span class="label">{move || st.t(Msg::Nvc2Pretrain)}</span>
                                <select
                                    id="nvc2Pretrain"
                                    prop:value=move || st.nvc2_pretrain.get()
                                    on:change=move |ev| {
                                        let next = event_target_value(&ev);
                                        st.nvc2_pretrain.set(next.clone());
                                        remember_str(st, "field:nvc2Pretrain", next);
                                    }
                                >
                                    {move || {
                                        let list =
                                            train_pretrain_options(&st.options.get().nvc2_pretrains);
                                        let mut items: Vec<_> = list
                                            .into_iter()
                                            .map(|path| {
                                                let p2 = path.clone();
                                                let lbl = pretrain_display_name(&path);
                                                view! {
                                                    <option value=path selected=move || st.nvc2_pretrain.get() == p2>
                                                        {lbl}
                                                    </option>
                                                }.into_any()
                                            })
                                            .collect();
                                        items.push(
                                            view! {
                                                <option value="custom" selected=move || st.nvc2_pretrain.get() == "custom">
                                                    {move || st.t(Msg::PretrainedPath)}
                                                </option>
                                            }.into_any(),
                                        );
                                        items
                                    }}
                                </select>
                            </label>
                            <label
                                class="field"
                                for="nvc2PretrainPath"
                                hidden=move || st.nvc2_pretrain.get() != "custom"
                            >
                                <span class="label">{move || st.t(Msg::PretrainedPath)}</span>
                                <input
                                    id="nvc2PretrainPath"
                                    type="text"
                                    spellcheck="false"
                                    autocomplete="off"
                                    prop:value=move || st.nvc2_pretrain_path.get()
                                    on:input=move |ev| {
                                        let next = event_target_value(&ev);
                                        st.nvc2_pretrain_path.set(next.clone());
                                        remember_str(st, "field:nvc2PretrainPath", next);
                                    }
                                />
                            </label>
                            <DropZone
                                id="nvc2InputFiles"
                                accept=".zip,application/zip,audio/*,.wav,.flac,.mp3,.m4a,.ogg,.opus,.aac"
                                multiple=true
                                title=drop_title
                                hint=Msg::DropNvc2Hint
                            />
                            <label class="field" for="nvc2InputPath">
                                <span class="label">{move || st.t(Msg::Nvc2InputPath)}</span>
                                <input
                                    id="nvc2InputPath"
                                    type="text"
                                    spellcheck="false"
                                    autocomplete="off"
                                    placeholder="datasets/voice"
                                    prop:value=move || st.nvc2_input_path.get()
                                    on:input=move |ev| {
                                        let next = event_target_value(&ev);
                                        st.nvc2_input_path.set(next.clone());
                                        remember_str(st, "field:nvc2InputPath", next);
                                    }
                                />
                            </label>
                        </div>
                    </section>
                </div>
                }.into_any()}

                {view! {
                    <div class="col take">
                    <section class="desk-section">
                        <header class="section-head">
                            <h2>{move || st.t(Msg::Settings)}</h2>
                            <span class="meta mono">{embedder_status}</span>
                        </header>
                        <div class="stack">
                            <SwitchRow
                                id="nvc2AutoSteps"
                                draft_key="field:nvc2AutoSteps"
                                label=Msg::Nvc2AutoSteps
                                checked=st.nvc2_auto_steps
                                hint=Msg::Nvc2AutoStepsHint
                            />
                            <div class="grid">
                                <label class="field" for="nvc2Steps">
                                    <span class="label">{move || st.t(Msg::Nvc2TrainSteps)}</span>
                                    <input
                                        id="nvc2Steps"
                                        type="number"
                                        min="10"
                                        max="50000"
                                        step="50"
                                        required=move || !st.nvc2_auto_steps.get()
                                        disabled=move || st.nvc2_auto_steps.get()
                                        prop:value=move || st.nvc2_steps.get()
                                        on:input=move |ev| {
                                            let next = event_target_value(&ev);
                                            st.nvc2_steps.set(next.clone());
                                            remember_str(st, "field:nvc2Steps", next);
                                        }
                                    />
                                </label>
                                <label class="field" for="nvc2SaveEvery">
                                    <span class="label">{move || st.t(Msg::Nvc2SaveEvery)}</span>
                                    <input
                                        id="nvc2SaveEvery"
                                        type="number"
                                        min="10"
                                        max="50000"
                                        step="50"
                                        required
                                        prop:value=move || st.nvc2_save_every.get()
                                        on:input=move |ev| {
                                            let next = event_target_value(&ev);
                                            st.nvc2_save_every.set(next.clone());
                                            remember_str(st, "field:nvc2SaveEvery", next);
                                        }
                                    />
                                </label>
                                <label class="field" for="nvc2Batch">
                                    <span class="label">{move || st.t(Msg::Nvc2Batch)}</span>
                                    <input
                                        id="nvc2Batch"
                                        type="number"
                                        min="1"
                                        max="32"
                                        step="1"
                                        required
                                        prop:value=move || st.nvc2_batch.get()
                                        on:input=move |ev| {
                                            let next = event_target_value(&ev);
                                            st.nvc2_batch.set(next.clone());
                                            remember_str(st, "field:nvc2Batch", next);
                                        }
                                    />
                                </label>
                                <label class="field" for="nvc2Lr">
                                    <span class="label">{move || st.t(Msg::Nvc2Lr)}</span>
                                    <input
                                        id="nvc2Lr"
                                        type="number"
                                        min="0.00001"
                                        max="0.01"
                                        step="0.00001"
                                        required
                                        prop:value=move || st.nvc2_lr.get()
                                        on:input=move |ev| {
                                            let next = event_target_value(&ev);
                                            st.nvc2_lr.set(next.clone());
                                            remember_str(st, "field:nvc2Lr", next);
                                        }
                                    />
                                </label>
                                <label class="field" for="nvc2Heldout">
                                    <span class="label">{move || st.t(Msg::Nvc2Heldout)}</span>
                                    <input
                                        id="nvc2Heldout"
                                        type="number"
                                        min="0"
                                        max="600"
                                        step="1"
                                        required
                                        prop:value=move || st.nvc2_heldout.get()
                                        on:input=move |ev| {
                                            let next = event_target_value(&ev);
                                            st.nvc2_heldout.set(next.clone());
                                            remember_str(st, "field:nvc2Heldout", next);
                                        }
                                    />
                                </label>
                                <label class="field" for="nvc2Device">
                                    <span class="label">{move || st.t(Msg::Device)}</span>
                                    <select
                                        id="nvc2Device"
                                        prop:value=move || st.nvc2_device.get()
                                        on:change=move |ev| {
                                            let next = event_target_value(&ev);
                                            st.nvc2_device.set(next.clone());
                                            remember_str(st, "field:nvc2Device", next);
                                        }
                                    >
                                        <option value="auto">{move || st.t(Msg::Automatic)}</option>
                                        <option value="cpu">"CPU"</option>
                                    </select>
                                </label>
                            </div>

                            <div class="field">
                                <span class="label">{move || st.t(Msg::F0Method)}</span>
                                <SegmentedGroup
                                    name="nvc2F0"
                                    draft_key="radio:nvc2F0"
                                    selected=st.nvc2_f0
                                    options=vec![
                                        SegOption { value: "rmvpe", label: SegLabel::Text("RMVPE") },
                                        SegOption { value: "rmcpe", label: SegLabel::Text("RMCPE") },
                                    ]
                                />
                            </div>

                            {view! {
                                <details
                                    class="more"
                                prop:open=move || st.nvc2_details_open.get()
                                on:toggle=move |ev| {
                                    if let Some(el) = ev.target().and_then(|t| wasm_bindgen::JsCast::dyn_into::<web_sys::HtmlDetailsElement>(t).ok()) {
                                        let open = el.open();
                                        st.nvc2_details_open.set(open);
                                        remember_bool(st, "details:train:nvc2Advanced", open);
                                    }
                                }
                            >
                                <summary>{move || st.t(Msg::Nvc2Advanced)}</summary>
                                <div class="stack">
                                    <SwitchRow
                                        id="nvc2NoV3"
                                        draft_key="field:nvc2NoV3"
                                        label=Msg::Nvc2NoV3
                                        checked=st.nvc2_no_v3
                                        hint=Msg::Nvc2NoV3Hint
                                    />
                                    <div class="grid">
                                        <label class="field" for="nvc2L2sp">
                                            <span class="label">{move || st.t(Msg::Nvc2L2sp)}</span>
                                            <input
                                                id="nvc2L2sp"
                                                type="number"
                                                min="0"
                                                max="10"
                                                step="0.001"
                                                placeholder=move || st.t(Msg::Automatic)
                                                prop:value=move || st.nvc2_l2sp.get()
                                                on:input=move |ev| {
                                                    let next = event_target_value(&ev);
                                                    st.nvc2_l2sp.set(next.clone());
                                                    remember_str(st, "field:nvc2L2sp", next);
                                                }
                                            />
                                        </label>
                                        <label class="field" for="nvc2NullCfg">
                                            <span class="label">{move || st.t(Msg::Nvc2NullCfg)}</span>
                                            <input
                                                id="nvc2NullCfg"
                                                type="number"
                                                min="0"
                                                max="1"
                                                step="0.05"
                                                placeholder=move || st.t(Msg::Automatic)
                                                prop:value=move || st.nvc2_null_cfg.get()
                                                on:input=move |ev| {
                                                    let next = event_target_value(&ev);
                                                    st.nvc2_null_cfg.set(next.clone());
                                                    remember_str(st, "field:nvc2NullCfg", next);
                                                }
                                            />
                                        </label>
                                        <label class="field" for="nvc2PitchPerturb">
                                            <span class="label">{move || st.t(Msg::Nvc2PitchPerturb)}</span>
                                            <input
                                                id="nvc2PitchPerturb"
                                                type="number"
                                                min="0"
                                                max="12"
                                                step="0.5"
                                                placeholder=move || st.t(Msg::Automatic)
                                                prop:value=move || st.nvc2_pitch_perturb.get()
                                                on:input=move |ev| {
                                                    let next = event_target_value(&ev);
                                                    st.nvc2_pitch_perturb.set(next.clone());
                                                    remember_str(st, "field:nvc2PitchPerturb", next);
                                                }
                                            />
                                        </label>
                                        <label class="field" for="nvc2DegradeProb">
                                            <span class="label">{move || st.t(Msg::Nvc2DegradeProb)}</span>
                                            <input
                                                id="nvc2DegradeProb"
                                                type="number"
                                                min="0"
                                                max="1"
                                                step="0.05"
                                                placeholder=move || st.t(Msg::Automatic)
                                                prop:value=move || st.nvc2_degrade_prob.get()
                                                on:input=move |ev| {
                                                    let next = event_target_value(&ev);
                                                    st.nvc2_degrade_prob.set(next.clone());
                                                    remember_str(st, "field:nvc2DegradeProb", next);
                                                }
                                            />
                                        </label>
                                        <label class="field" for="nvc2Seed">
                                            <span class="label">{move || st.t(Msg::Seed)}</span>
                                            <input
                                                id="nvc2Seed"
                                                type="number"
                                                min="0"
                                                step="1"
                                                prop:value=move || st.nvc2_seed.get()
                                                on:input=move |ev| {
                                                    let next = event_target_value(&ev);
                                                    st.nvc2_seed.set(next.clone());
                                                    remember_str(st, "field:nvc2Seed", next);
                                                }
                                            />
                                        </label>
                                    </div>
                                </div>
                            </details>
                            }.into_any()}

                            <JobActionBar
                                job_slot=JobSlot::Train
                                primary_label=Msg::Nvc2TrainBtn
                                on_run=run_train
                                extra_slot=Box::new(move || {
                                    view! {
                                        <button
                                            type="button"
                                            class="btn"
                                            hidden=embedder_installed
                                            disabled=move || st.is_busy()
                                            on:click=install_embedder
                                        >
                                            {move || {
                                                let (_, emb_label) = selected_embedder();
                                                format_one(st.t(Msg::InstallEmbedder), emb_label)
                                            }}
                                        </button>
                                        {move || {
                                            st.nvc2_exported_model.get().map(|model| {
                                                let href = format!("/api/studio/export/{}", encode_uri_component(&model));
                                                view! {
                                                    <a class="btn" href=href download=model>
                                                        <Icon kind=IconKind::Download />
                                                        {move || st.t(Msg::DownloadModel)}
                                                    </a>
                                                }
                                            })
                                        }}
                                    }
                                    .into_any()
                                })
                            />
                            <LogConsole job_slot=JobSlot::Train />
                        </div>
                    </section>
                </div>
                }.into_any()}
            </div>
        </section>
    }.into_any()
}
