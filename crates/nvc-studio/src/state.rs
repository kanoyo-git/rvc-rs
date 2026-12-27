use std::collections::BTreeMap;

use gloo_timers::future::TimeoutFuture;
use leptos::prelude::*;
use leptos::task::spawn_local;
use serde_json::Value;
use wasm_bindgen::JsCast;
use wasm_bindgen::closure::Closure;
use web_sys::{AbortController, File, HtmlAudioElement, Url};

use crate::api::{
    self, ApiError, EmbedderResult, FinetuneResult, ImportResult, JobPageResponse, JobSummary,
    LegacyJobStatus, MediaTrack, ModelInfo, StudioOptions, TrackGroup, VoiceResponse,
    encode_uri_component,
};
use crate::i18n::{Lang, Msg, display_job_line, op_label, t};
use crate::idb::FileStore;
use crate::jobs::{ActiveTransport, JobSlot, SavedOutputNote, extract_percent};
use crate::session;
use crate::transfers::{self, TicketOutcome};

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Tab {
    #[default]
    Infer,
    Cover,
    Separate,
    Train,
    Library,
    Faq,
}

impl Tab {
    pub const ALL: [Self; 6] = [
        Self::Infer,
        Self::Cover,
        Self::Separate,
        Self::Train,
        Self::Library,
        Self::Faq,
    ];

    pub fn slug(self) -> &'static str {
        match self {
            Self::Infer => "infer",
            Self::Cover => "cover",
            Self::Separate => "separate",
            Self::Train => "train",
            Self::Library => "library",
            Self::Faq => "faq",
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "infer" | "convert" => Some(Self::Infer),
            "cover" => Some(Self::Cover),
            "separate" | "separation" => Some(Self::Separate),
            "train" | "training" => Some(Self::Train),
            "library" | "models" => Some(Self::Library),
            "faq" | "help" => Some(Self::Faq),
            _ => None,
        }
    }

    pub fn label_msg(self) -> Msg {
        match self {
            Self::Infer => Msg::TabInfer,
            Self::Cover => Msg::TabCover,
            Self::Separate => Msg::TabSeparate,
            Self::Train => Msg::TabTrain,
            Self::Library => Msg::TabLibrary,
            Self::Faq => Msg::TabFaq,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ToastItem {
    pub id: u64,
    pub message: String,
    pub is_error: bool,
}

#[derive(Clone, Debug, Default)]
pub struct JobPane {
    pub job_id: Option<String>,
    pub log: String,
    pub is_error: bool,
    pub progress_pct: Option<f64>,
    pub progress_text: String,
    pub running: bool,
    pub uploading: bool,
    pub cancelling: bool,
}

#[derive(Clone, Copy)]
pub struct VoiceState {
    pub model: RwSignal<String>,
    pub speaker: RwSignal<String>,
    pub loaded: RwSignal<Option<VoiceResponse>>,
    revision: RwSignal<u64>,
}

impl VoiceState {
    pub fn new() -> Self {
        Self {
            model: RwSignal::new(String::new()),
            speaker: RwSignal::new(String::new()),
            loaded: RwSignal::new(None),
            revision: RwSignal::new(0),
        }
    }

    pub fn uses_index(&self) -> bool {
        self.loaded.get().is_some_and(|v| v.embedded_index)
    }

    pub fn speaker_id(&self) -> Option<i64> {
        self.loaded.get().map(|v| v.speaker)
    }
}

impl Default for VoiceState {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Clone, Copy)]
pub struct StudioState {
    pub lang: RwSignal<Lang>,
    pub active_tab: RwSignal<Tab>,
    pub options: RwSignal<StudioOptions>,
    pub startup_error: RwSignal<Option<String>>,
    pub toasts: RwSignal<Vec<ToastItem>>,
    next_toast_id: RwSignal<u64>,
    pub draft_key: RwSignal<String>,
    pub snapshot_prefix: RwSignal<String>,

    // Global transport & per-slot job state
    pub transport: RwSignal<ActiveTransport>,
    pub panes: [RwSignal<JobPane>; 6],
    discover_in_flight: RwSignal<bool>,
    upload_aborts: RwSignal<BTreeMap<String, AbortController>, LocalStorage>,

    // IndexedDB file store & blob URLs for file dropzones
    file_store: StoredValue<FileStore, LocalStorage>,
    pub selected_files: RwSignal<BTreeMap<String, Vec<File>>, LocalStorage>,
    pub preview_urls: RwSignal<BTreeMap<String, String>>,

    // Convert panel form state
    pub infer_voice: VoiceState,
    pub i_mode: RwSignal<String>,
    pub i_pitch: RwSignal<String>,
    pub i_resample: RwSignal<String>,
    pub i_f0: RwSignal<String>,
    pub i_index_rate: RwSignal<String>,
    pub i_nvc2_steps: RwSignal<String>,
    pub i_auto_register: RwSignal<bool>,
    pub i_nvc2_ode: RwSignal<String>,
    pub i_nvc2_cfg: RwSignal<String>,
    pub i_precision: RwSignal<String>,
    pub i_device: RwSignal<String>,
    pub i_details_open: RwSignal<bool>,
    pub b_in: RwSignal<String>,
    pub b_out: RwSignal<String>,
    pub b_fmt: RwSignal<String>,
    pub b_recursive: RwSignal<bool>,
    pub b_overwrite: RwSignal<bool>,
    pub s_out_track: RwSignal<Option<MediaTrack>>,
    pub s_ab_active: RwSignal<char>,
    pub b_results: RwSignal<Vec<TrackGroup>>,

    // Cover panel form state
    pub cover_voice: VoiceState,
    pub c_pitch: RwSignal<String>,
    pub c_f0: RwSignal<String>,
    pub c_index_rate: RwSignal<String>,
    pub c_backing: RwSignal<String>,
    pub c_reverb: RwSignal<bool>,
    pub c_vocal_gain: RwSignal<String>,
    pub c_nvc2_steps: RwSignal<String>,
    pub c_nvc2_ode: RwSignal<String>,
    pub c_nvc2_cfg: RwSignal<String>,
    pub c_precision: RwSignal<String>,
    pub c_device: RwSignal<String>,
    pub c_details_open: RwSignal<bool>,
    pub c_source: RwSignal<String>,
    pub c_in: RwSignal<String>,
    pub c_inst_path: RwSignal<String>,
    pub c_out: RwSignal<String>,
    pub c_fmt: RwSignal<String>,
    pub c_use_cache: RwSignal<bool>,
    pub c_results: RwSignal<Vec<TrackGroup>>,

    // Separate panel form state
    pub p_model: RwSignal<String>,
    pub p_vocal: RwSignal<String>,
    pub p_residual: RwSignal<String>,
    pub p_fmt: RwSignal<String>,
    pub p_device: RwSignal<String>,
    pub p_overwrite: RwSignal<bool>,
    pub p_in: RwSignal<String>,
    pub p_results: RwSignal<Vec<TrackGroup>>,

    // Finetune NVC v2 form state
    pub exp_name: RwSignal<String>,
    pub nvc2_pretrain: RwSignal<String>,
    pub nvc2_pretrain_path: RwSignal<String>,
    pub nvc2_input_path: RwSignal<String>,
    pub nvc2_auto_steps: RwSignal<bool>,
    pub nvc2_steps: RwSignal<String>,
    pub nvc2_save_every: RwSignal<String>,
    pub nvc2_batch: RwSignal<String>,
    pub nvc2_lr: RwSignal<String>,
    pub nvc2_heldout: RwSignal<String>,
    pub nvc2_device: RwSignal<String>,
    pub nvc2_f0: RwSignal<String>,
    pub nvc2_details_open: RwSignal<bool>,
    pub nvc2_no_v3: RwSignal<bool>,
    pub nvc2_l2sp: RwSignal<String>,
    pub nvc2_null_cfg: RwSignal<String>,
    pub nvc2_pitch_perturb: RwSignal<String>,
    pub nvc2_degrade_prob: RwSignal<String>,
    pub nvc2_seed: RwSignal<String>,
    pub nvc2_exported_model: RwSignal<Option<String>>,

    // Library panel state
    pub lib_target: RwSignal<String>,
    pub lib_url: RwSignal<String>,
    pub lib_name: RwSignal<String>,
    pub ins_path: RwSignal<String>,
    pub last_inspected: RwSignal<Option<ModelInfo>>,
    pub ins_error: RwSignal<Option<String>>,
    pub confirm_delete_voice: RwSignal<Option<String>>,

    // Single source/result player elements for synchronized A/B auditioning
    pub ab_source_audio: RwSignal<Option<HtmlAudioElement>, LocalStorage>,
    pub ab_result_audio: RwSignal<Option<HtmlAudioElement>, LocalStorage>,
    pub player_volume: RwSignal<f64>,
    pub player_muted: RwSignal<bool>,
}

const ALL_DROP_INPUTS: [&str; 7] = [
    "sAudio",
    "bFiles",
    "cFiles",
    "cInstFile",
    "pFiles",
    "nvc2InputFiles",
    "libFile",
];

impl StudioState {
    pub fn init() -> Self {
        let browser_lang = web_sys::window()
            .and_then(|w| w.navigator().language())
            .unwrap_or_else(|| "en".to_owned());
        let initial_lang = session::preference(session::LANG_KEY)
            .map(|c| Lang::from_code(&c))
            .unwrap_or_else(|| Lang::from_code(&browser_lang));
        let initial_volume = session::preference(session::VOLUME_KEY)
            .and_then(|v| v.parse::<f64>().ok())
            .filter(|v| v.is_finite())
            .map(|v| v.clamp(0.0, 1.0))
            .unwrap_or(1.0);

        let state = Self {
            lang: RwSignal::new(initial_lang),
            active_tab: RwSignal::new(address_tab().unwrap_or(Tab::Infer)),
            options: RwSignal::new(StudioOptions::default()),
            startup_error: RwSignal::new(None),
            toasts: RwSignal::new(Vec::new()),
            next_toast_id: RwSignal::new(1),
            draft_key: RwSignal::new(String::new()),
            snapshot_prefix: RwSignal::new("nvc-studio-output-v1/".to_owned()),

            transport: RwSignal::new(ActiveTransport::default()),
            panes: [
                RwSignal::new(JobPane::default()),
                RwSignal::new(JobPane::default()),
                RwSignal::new(JobPane::default()),
                RwSignal::new(JobPane::default()),
                RwSignal::new(JobPane::default()),
                RwSignal::new(JobPane::default()),
            ],
            discover_in_flight: RwSignal::new(false),
            upload_aborts: RwSignal::new_local(BTreeMap::new()),

            file_store: StoredValue::new_local(FileStore::new()),
            selected_files: RwSignal::new_local(BTreeMap::new()),
            preview_urls: RwSignal::new(BTreeMap::new()),

            infer_voice: VoiceState::new(),
            i_mode: RwSignal::new("single".to_owned()),
            i_pitch: RwSignal::new("0".to_owned()),
            i_resample: RwSignal::new("0".to_owned()),
            i_f0: RwSignal::new("rmvpe".to_owned()),
            i_index_rate: RwSignal::new("0.75".to_owned()),
            i_nvc2_steps: RwSignal::new("12".to_owned()),
            i_auto_register: RwSignal::new(false),
            i_nvc2_ode: RwSignal::new("midpoint".to_owned()),
            i_nvc2_cfg: RwSignal::new(String::new()),
            i_precision: RwSignal::new("auto".to_owned()),
            i_device: RwSignal::new("auto".to_owned()),
            i_details_open: RwSignal::new(false),
            b_in: RwSignal::new(String::new()),
            b_out: RwSignal::new("opt".to_owned()),
            b_fmt: RwSignal::new("wav".to_owned()),
            b_recursive: RwSignal::new(false),
            b_overwrite: RwSignal::new(false),
            s_out_track: RwSignal::new(None),
            s_ab_active: RwSignal::new('A'),
            b_results: RwSignal::new(Vec::new()),

            cover_voice: VoiceState::new(),
            c_pitch: RwSignal::new("0".to_owned()),
            c_f0: RwSignal::new("rmvpe".to_owned()),
            c_index_rate: RwSignal::new("0.5".to_owned()),
            c_backing: RwSignal::new("convert".to_owned()),
            c_reverb: RwSignal::new(true),
            c_vocal_gain: RwSignal::new("0".to_owned()),
            c_nvc2_steps: RwSignal::new("12".to_owned()),
            c_nvc2_ode: RwSignal::new("midpoint".to_owned()),
            c_nvc2_cfg: RwSignal::new(String::new()),
            c_precision: RwSignal::new("auto".to_owned()),
            c_device: RwSignal::new("auto".to_owned()),
            c_details_open: RwSignal::new(false),
            c_source: RwSignal::new("song".to_owned()),
            c_in: RwSignal::new(String::new()),
            c_inst_path: RwSignal::new(String::new()),
            c_out: RwSignal::new(String::new()),
            c_fmt: RwSignal::new("flac".to_owned()),
            c_use_cache: RwSignal::new(true),
            c_results: RwSignal::new(Vec::new()),

            p_model: RwSignal::new(String::new()),
            p_vocal: RwSignal::new("opt".to_owned()),
            p_residual: RwSignal::new("opt".to_owned()),
            p_fmt: RwSignal::new("flac".to_owned()),
            p_device: RwSignal::new("auto".to_owned()),
            p_overwrite: RwSignal::new(false),
            p_in: RwSignal::new(String::new()),
            p_results: RwSignal::new(Vec::new()),

            exp_name: RwSignal::new(String::new()),
            nvc2_pretrain: RwSignal::new(
                crate::ui::controls::BUILTIN_PRETRAINS[0].to_owned(),
            ),
            nvc2_pretrain_path: RwSignal::new(String::new()),
            nvc2_input_path: RwSignal::new(String::new()),
            nvc2_auto_steps: RwSignal::new(false),
            nvc2_steps: RwSignal::new("2500".to_owned()),
            nvc2_save_every: RwSignal::new("1250".to_owned()),
            nvc2_batch: RwSignal::new("16".to_owned()),
            nvc2_lr: RwSignal::new("0.00015".to_owned()),
            nvc2_heldout: RwSignal::new("0".to_owned()),
            nvc2_device: RwSignal::new("auto".to_owned()),
            nvc2_f0: RwSignal::new("rmvpe".to_owned()),
            nvc2_details_open: RwSignal::new(false),
            nvc2_no_v3: RwSignal::new(false),
            nvc2_l2sp: RwSignal::new(String::new()),
            nvc2_null_cfg: RwSignal::new(String::new()),
            nvc2_pitch_perturb: RwSignal::new(String::new()),
            nvc2_degrade_prob: RwSignal::new(String::new()),
            nvc2_seed: RwSignal::new("2026".to_owned()),
            nvc2_exported_model: RwSignal::new(None),

            lib_target: RwSignal::new("voice".to_owned()),
            lib_url: RwSignal::new(String::new()),
            lib_name: RwSignal::new(String::new()),
            ins_path: RwSignal::new(String::new()),
            last_inspected: RwSignal::new(None),
            ins_error: RwSignal::new(None),
            confirm_delete_voice: RwSignal::new(None),

            ab_source_audio: RwSignal::new_local(None),
            ab_result_audio: RwSignal::new_local(None),
            player_volume: RwSignal::new(initial_volume),
            player_muted: RwSignal::new(false),
        };

        state.sync_document_head();
        state
    }

    pub fn t(&self, msg: Msg) -> &'static str {
        t(self.lang.get(), msg)
    }

    pub fn pane(&self, slot: JobSlot) -> RwSignal<JobPane> {
        let idx = match slot {
            JobSlot::Single => 0,
            JobSlot::Batch => 1,
            JobSlot::Cover => 2,
            JobSlot::Separate => 3,
            JobSlot::Library => 4,
            JobSlot::Train => 5,
        };
        self.panes[idx]
    }

    pub fn sync_document_head(&self) {
        let lang = self.lang.get_untracked();
        let tab = self.active_tab.get_untracked();
        if let Some(doc) = web_sys::window().and_then(|w| w.document()) {
            if let Some(html) = doc.document_element() {
                let _ = html.set_attribute("lang", lang.code());
            }
            doc.set_title(&format!("NVC Studio · {}", t(lang, tab.label_msg())));
        }
    }

    pub fn set_lang(&self, lang: Lang) {
        self.lang.set(lang);
        session::store_preference(session::LANG_KEY, lang.code());
        self.sync_document_head();
    }

    pub fn set_player_volume(&self, volume: f64) {
        let clamped = if volume.is_finite() {
            volume.clamp(0.0, 1.0)
        } else {
            1.0
        };
        self.player_volume.set(clamped);
        if clamped > 0.001 {
            self.player_muted.set(false);
        }
        session::store_preference(session::VOLUME_KEY, &format!("{clamped:.2}"));
    }

    pub fn toggle_player_mute(&self) {
        if self.player_muted.get_untracked() || self.player_volume.get_untracked() <= 0.001 {
            self.player_muted.set(false);
            if self.player_volume.get_untracked() <= 0.001 {
                self.player_volume.set(0.8);
                session::store_preference(session::VOLUME_KEY, "0.80");
            }
        } else {
            self.player_muted.set(true);
        }
    }

    pub fn show_tab(&self, tab: Tab, update_location: bool) {
        self.active_tab.set(tab);
        self.remember_draft("panel", Some(Value::String(tab.slug().to_owned())));
        crate::audio::pause_all_audio_except(None);
        self.sync_document_head();
        if update_location
            && let Some(window) = web_sys::window()
            && let Ok(href) = window.location().href()
            && let Ok(url) = Url::new(&href)
        {
            let params = url.search_params();
            let key = if params.has("tab") && !params.has("panel") {
                "tab"
            } else {
                "panel"
            };
            params.delete("panel");
            params.delete("tab");
            if tab != Tab::Infer {
                params.set(key, tab.slug());
            }
            let next_href = url.href();
            if next_href != href
                && let Ok(history) = window.history()
            {
                let state = js_sys::Object::new();
                let _ = js_sys::Reflect::set(
                    &state,
                    &wasm_bindgen::JsValue::from_str("studioPanel"),
                    &wasm_bindgen::JsValue::from_str(tab.slug()),
                );
                let _ = history.push_state_with_url(&state, "", Some(&next_href));
            }
        }
    }

    pub fn toast(&self, message: impl Into<String>, is_error: bool) {
        let msg = message.into();
        let clipped = if msg.chars().count() > 240 {
            let head: String = msg.chars().take(237).collect();
            format!("{head}…")
        } else {
            msg
        };
        let id = self.next_toast_id.get_untracked();
        self.next_toast_id.set(id + 1);
        self.toasts.update(|list| {
            list.push(ToastItem {
                id,
                message: clipped,
                is_error,
            });
            while list.len() > 4 {
                list.remove(0);
            }
        });
        let toasts = self.toasts;
        let delay = if is_error { 9000 } else { 4500 };
        spawn_local(async move {
            TimeoutFuture::new(delay).await;
            toasts.update(|list| list.retain(|item| item.id != id));
        });
    }

    pub fn dismiss_toast(&self, id: u64) {
        self.toasts.update(|list| list.retain(|item| item.id != id));
    }

    pub fn explain(&self, err: &ApiError, slot: Option<JobSlot>) {
        let clean = api::tidy_error(&err.message);
        if let Some(slot) = slot {
            self.pane(slot).update(|p| {
                p.log = clean.clone();
                p.is_error = true;
            });
            self.remember_output(slot);
        }
        self.toast(clean, true);
    }

    pub fn remember_draft(&self, key: &str, value: Option<Value>) {
        let dkey = self.draft_key.get_untracked();
        if !dkey.is_empty() {
            session::write_draft_field(&dkey, key, value);
        }
    }

    pub fn remember_output(&self, slot: JobSlot) {
        let prefix = self.snapshot_prefix.get_untracked();
        let pane = self.pane(slot).get_untracked();
        let note = SavedOutputNote {
            after: pane.job_id.clone(),
            text: pane.log,
            error: pane.is_error,
            rows: None,
        };
        if let Ok(json) = serde_json::to_string(&note) {
            session::store_preference(&format!("{prefix}{}", slot.key()), &json);
        }
    }

    fn read_output_note(&self, key: &str) -> Option<SavedOutputNote> {
        let prefix = self.snapshot_prefix.get_untracked();
        let raw = session::preference(&format!("{prefix}{key}"))?;
        serde_json::from_str(&raw).ok()
    }

    fn restore_saved_notes(&self) {
        for slot in [
            JobSlot::Single,
            JobSlot::Batch,
            JobSlot::Cover,
            JobSlot::Separate,
            JobSlot::Library,
            JobSlot::Train,
        ] {
            if let Some(note) = self.read_output_note(slot.key()) {
                self.pane(slot).update(|p| {
                    p.log = note.text;
                    p.is_error = note.error;
                });
            }
        }
    }

    pub fn files_for(&self, input_id: &str) -> Vec<File> {
        self.selected_files
            .get_untracked()
            .get(input_id)
            .cloned()
            .unwrap_or_default()
    }

    pub fn set_files(&self, input_id: &str, files: Vec<File>) {
        self.apply_files(input_id, files.clone());
        let st = *self;
        self.file_store.with_value(|store| {
            store.changed(input_id, files, move || {
                st.toast(st.t(Msg::FileNotSaved), true);
            });
        });
    }

    fn apply_files(&self, input_id: &str, files: Vec<File>) {
        let preview_file = files.iter().find(|f| {
            let name = f.name().to_ascii_lowercase();
            f.type_().starts_with("audio/")
                || [".aac", ".flac", ".m4a", ".mp3", ".ogg", ".opus", ".wav"]
                    .iter()
                    .any(|ext| name.ends_with(ext))
        });
        let next_url = preview_file.and_then(|f| Url::create_object_url_with_blob(f).ok());
        self.preview_urls.update(|urls| {
            if let Some(old) = urls.remove(input_id) {
                let _ = Url::revoke_object_url(&old);
            }
            if let Some(ref url) = next_url {
                urls.insert(input_id.to_owned(), url.clone());
            }
        });
        self.selected_files.update(|map| {
            if files.is_empty() {
                map.remove(input_id);
            } else {
                map.insert(input_id.to_owned(), files);
            }
        });
        if input_id == "sAudio" && next_url.is_none() {
            self.s_ab_active.set('B');
        } else if input_id == "sAudio" && next_url.is_some() {
            self.s_ab_active.set('A');
        }
    }

    pub fn boot(&self) {
        let st = *self;
        // Start transport elapsed timer (1s tick)
        spawn_local(async move {
            loop {
                TimeoutFuture::new(1000).await;
                let now_ms = js_sys::Date::now();
                st.transport.update(|tr| {
                    if tr.is_live() {
                        tr.elapsed_sec =
                            ((now_ms - tr.started_at_ms).max(0.0) / 1000.0).floor() as u64;
                    }
                });
            }
        });

        // Install window popstate, visibilitychange, and online listeners
        if let Some(window) = web_sys::window() {
            let st_pop = *self;
            let on_pop = Closure::<dyn FnMut()>::new(move || {
                let target = address_tab()
                    .or_else(|| {
                        session::read_draft(&st_pop.draft_key.get_untracked())
                            .get("panel")
                            .and_then(|v| v.as_str())
                            .and_then(Tab::parse)
                    })
                    .unwrap_or(Tab::Infer);
                st_pop.show_tab(target, false);
            });
            let _ = window
                .add_event_listener_with_callback("popstate", on_pop.as_ref().unchecked_ref());
            on_pop.forget();

            let st_online = *self;
            let on_online = Closure::<dyn FnMut()>::new(move || {
                let st_inner = st_online;
                spawn_local(async move {
                    st_inner.discover_jobs().await;
                });
            });
            let _ = window
                .add_event_listener_with_callback("online", on_online.as_ref().unchecked_ref());
            on_online.forget();

            if let Some(doc) = window.document() {
                let st_vis = *self;
                let on_vis = Closure::<dyn FnMut()>::new(move || {
                    if let Some(d) = web_sys::window().and_then(|w| w.document())
                        && !d.hidden()
                    {
                        let st_inner = st_vis;
                        spawn_local(async move {
                            st_inner.discover_jobs().await;
                        });
                    }
                });
                let _ = doc.add_event_listener_with_callback(
                    "visibilitychange",
                    on_vis.as_ref().unchecked_ref(),
                );
                on_vis.forget();
            }
        }

        // Initial options + draft restoration + job discovery
        spawn_local(async move {
            let lang = st.lang.get_untracked();
            match api::get_json::<StudioOptions>("/api/studio/options", false, lang).await {
                Ok(opts) => {
                    let scope = if opts.workspace.is_empty() {
                        "nvc-studio".to_owned()
                    } else {
                        opts.workspace.clone()
                    };
                    let dkey = session::draft_storage_key(&session::current_pathname(), &scope);
                    st.draft_key.set(dkey.clone());
                    st.snapshot_prefix.set(format!(
                        "nvc-studio-output-v1/{}/",
                        encode_uri_component(&scope)
                    ));
                    st.options.set(opts.clone());
                    st.restore_draft_fields(&dkey, &opts);
                    st.restore_saved_notes();

                    let st_files = st;
                    st.file_store.with_value(|store| {
                        store.open_workspace(
                            &scope,
                            ALL_DROP_INPUTS.iter().map(|s| (*s).to_owned()).collect(),
                            move |id, files| st_files.apply_files(id, files),
                            move || st_files.toast(st_files.t(Msg::FileNotSaved), true),
                        );
                    });

                    if let Some(tab) = address_tab().or_else(|| {
                        session::read_draft(&dkey)
                            .get("panel")
                            .and_then(|v| v.as_str())
                            .and_then(Tab::parse)
                    }) {
                        st.show_tab(tab, false);
                    }

                    st.sync_voices_with_options(&opts).await;
                    st.discover_jobs().await;
                }
                Err(err) => {
                    st.startup_error.set(Some(err.message.clone()));
                    st.toast(err.message, true);
                }
            }
        });
    }

    fn restore_draft_fields(&self, dkey: &str, opts: &StudioOptions) {
        let draft = session::read_draft(dkey);
        let get_str = |k: &str| -> Option<String> {
            draft.get(k).and_then(|v| v.as_str()).map(str::to_owned)
        };
        let get_bool = |k: &str| -> Option<bool> { draft.get(k).and_then(|v| v.as_bool()) };

        if let Some(v) = get_str("radio:iMode") {
            self.i_mode.set(v);
        }
        if let Some(v) = get_str("field:iPitch") {
            self.i_pitch.set(v);
        }
        if let Some(v) = get_str("field:iResample") {
            self.i_resample.set(v);
        }
        if let Some(v) = get_str("radio:iF0") {
            self.i_f0.set(v);
        }
        if let Some(v) = get_str("field:iIndexRate") {
            self.i_index_rate.set(v);
        }
        if let Some(v) = get_str("field:iNvc2Steps") {
            self.i_nvc2_steps.set(v);
        }
        if let Some(v) = get_bool("field:iAutoRegister") {
            self.i_auto_register.set(v);
        }
        if let Some(v) = get_str("field:iNvc2Ode") {
            self.i_nvc2_ode.set(v);
        }
        if let Some(v) = get_str("field:iNvc2Cfg") {
            self.i_nvc2_cfg.set(v);
        }
        if let Some(v) = get_str("field:iPrecision") {
            self.i_precision.set(v);
        }
        if let Some(v) = get_str("field:iDevice") {
            self.i_device.set(v);
        }
        if let Some(v) = get_bool("details:infer:fineTuning") {
            self.i_details_open.set(v);
        }
        if let Some(v) = get_str("field:bIn") {
            self.b_in.set(v);
        }
        if let Some(v) = get_str("field:bOut") {
            self.b_out.set(v);
        }
        if let Some(v) = get_str("radio:bFmt") {
            self.b_fmt.set(v);
        }
        if let Some(v) = get_bool("field:bRecursive") {
            self.b_recursive.set(v);
        }
        if let Some(v) = get_bool("field:bOverwrite") {
            self.b_overwrite.set(v);
        }

        if let Some(v) = get_str("field:cPitch") {
            self.c_pitch.set(v);
        }
        if let Some(v) = get_str("field:cF0") {
            self.c_f0.set(v);
        }
        if let Some(v) = get_str("field:cIndexRate") {
            self.c_index_rate.set(v);
        }
        if let Some(v) = get_str("radio:cBacking") {
            self.c_backing.set(v);
        }
        if let Some(v) = get_bool("field:cReverb") {
            self.c_reverb.set(v);
        }
        if let Some(v) = get_str("field:cVocalGain") {
            self.c_vocal_gain.set(v);
        }
        if let Some(v) = get_str("field:cNvc2Steps") {
            self.c_nvc2_steps.set(v);
        }
        if let Some(v) = get_str("field:cNvc2Ode") {
            self.c_nvc2_ode.set(v);
        }
        if let Some(v) = get_str("field:cNvc2Cfg") {
            self.c_nvc2_cfg.set(v);
        }
        if let Some(v) = get_str("field:cPrecision") {
            self.c_precision.set(v);
        }
        if let Some(v) = get_str("field:cDevice") {
            self.c_device.set(v);
        }
        if let Some(v) = get_bool("details:cover:fineTuning") {
            self.c_details_open.set(v);
        }
        if let Some(v) = get_str("radio:cSource") {
            self.c_source.set(v);
        }
        if let Some(v) = get_str("field:cIn") {
            self.c_in.set(v);
        }
        if let Some(v) = get_str("field:cInstPath") {
            self.c_inst_path.set(v);
        }
        if let Some(v) = get_str("field:cOut") {
            self.c_out.set(v);
        }
        if let Some(v) = get_str("radio:cFmt") {
            self.c_fmt.set(v);
        }
        if let Some(v) = get_bool("field:cUseCache") {
            self.c_use_cache.set(v);
        }

        let default_preset = opts
            .presets
            .iter()
            .find(|p| p.installed)
            .or_else(|| opts.presets.first())
            .map(|p| p.id.clone())
            .unwrap_or_default();
        if let Some(v) =
            get_str("field:pModel").filter(|id| opts.presets.iter().any(|p| &p.id == id))
        {
            self.p_model.set(v);
        } else {
            self.p_model.set(default_preset);
        }
        if let Some(v) = get_str("field:pVocal") {
            self.p_vocal.set(v);
        }
        if let Some(v) = get_str("field:pResidual") {
            self.p_residual.set(v);
        }
        if let Some(v) = get_str("radio:pFmt") {
            self.p_fmt.set(v);
        }
        if let Some(v) = get_str("field:pDevice") {
            self.p_device.set(v);
        }
        if let Some(v) = get_bool("field:sepOverwrite") {
            self.p_overwrite.set(v);
        }
        if let Some(v) = get_str("field:pIn") {
            self.p_in.set(v);
        }

        if let Some(v) = get_str("field:expName") {
            self.exp_name.set(v);
        }
        let train_pretrains = crate::ui::controls::train_pretrain_options(&opts.nvc2_pretrains);
        let default_pre = train_pretrains[0].clone();
        if let Some(v) = get_str("field:nvc2Pretrain")
            .filter(|p| p == "custom" || train_pretrains.contains(p))
        {
            self.nvc2_pretrain.set(v);
        } else {
            self.nvc2_pretrain.set(default_pre);
        }
        if let Some(v) = get_str("field:nvc2PretrainPath") {
            self.nvc2_pretrain_path.set(v);
        }
        if let Some(v) = get_str("field:nvc2InputPath") {
            self.nvc2_input_path.set(v);
        }
        if let Some(v) = get_bool("field:nvc2AutoSteps") {
            self.nvc2_auto_steps.set(v);
        }
        if let Some(v) = get_str("field:nvc2Steps") {
            self.nvc2_steps.set(v);
        }
        if let Some(v) = get_str("field:nvc2SaveEvery") {
            self.nvc2_save_every.set(v);
        }
        if let Some(v) = get_str("field:nvc2Batch") {
            self.nvc2_batch.set(v);
        }
        if let Some(v) = get_str("field:nvc2Lr") {
            self.nvc2_lr.set(v);
        }
        if let Some(v) = get_str("field:nvc2Heldout") {
            self.nvc2_heldout.set(v);
        }
        if let Some(v) = get_str("field:nvc2Device") {
            self.nvc2_device.set(v);
        }
        if let Some(v) = get_str("radio:nvc2F0")
            .filter(|m| matches!(m.as_str(), "rmvpe" | "rmcpe"))
        {
            self.nvc2_f0.set(v);
        }
        if let Some(v) = get_bool("details:train:nvc2Advanced") {
            self.nvc2_details_open.set(v);
        }
        if let Some(v) = get_bool("field:nvc2NoV3") {
            self.nvc2_no_v3.set(v);
        }
        if let Some(v) = get_str("field:nvc2L2sp") {
            self.nvc2_l2sp.set(v);
        }
        if let Some(v) = get_str("field:nvc2NullCfg") {
            self.nvc2_null_cfg.set(v);
        }
        if let Some(v) = get_str("field:nvc2PitchPerturb") {
            self.nvc2_pitch_perturb.set(v);
        }
        if let Some(v) = get_str("field:nvc2DegradeProb") {
            self.nvc2_degrade_prob.set(v);
        }
        if let Some(v) = get_str("field:nvc2Seed") {
            self.nvc2_seed.set(v);
        }

        if let Some(v) = get_str("radio:libTarget") {
            self.lib_target.set(v);
        }
        if let Some(v) = get_str("field:libUrl") {
            self.lib_url.set(v);
        }
        if let Some(v) = get_str("field:libName") {
            self.lib_name.set(v);
        }
        if let Some(v) = get_str("field:insPath") {
            self.ins_path.set(v);
        }
    }

    pub async fn refresh_options(&self) {
        let lang = self.lang.get_untracked();
        match api::get_json::<StudioOptions>("/api/studio/options", true, lang).await {
            Ok(latest) => {
                self.options.set(latest.clone());
                let train_pretrains =
                    crate::ui::controls::train_pretrain_options(&latest.nvc2_pretrains);
                let cur = self.nvc2_pretrain.get_untracked();
                if cur != "custom" && !train_pretrains.contains(&cur) {
                    self.nvc2_pretrain.set(train_pretrains[0].clone());
                }
                if !latest
                    .presets
                    .iter()
                    .any(|p| p.id == self.p_model.get_untracked())
                {
                    let fallback = latest
                        .presets
                        .iter()
                        .find(|p| p.installed)
                        .or_else(|| latest.presets.first())
                        .map(|p| p.id.clone())
                        .unwrap_or_default();
                    self.p_model.set(fallback);
                }
                self.sync_voices_with_options(&latest).await;
            }
            Err(err) => self.explain(&err, None),
        }
    }

    async fn sync_voices_with_options(&self, opts: &StudioOptions) {
        let dkey = self.draft_key.get_untracked();
        let draft = session::read_draft(&dkey);
        self.sync_single_voice("i", &self.infer_voice, &opts.models, &draft)
            .await;
        self.sync_single_voice("c", &self.cover_voice, &opts.models, &draft)
            .await;
    }

    async fn sync_single_voice(
        &self,
        prefix: &str,
        voice: &VoiceState,
        models: &[String],
        draft: &BTreeMap<String, Value>,
    ) {
        let model_key = format!("field:{prefix}Model");
        let speaker_key = format!("field:{prefix}Speaker");
        let current = voice.model.get_untracked();
        let wanted = draft
            .get(&model_key)
            .and_then(|v| v.as_str())
            .filter(|m| models.iter().any(|avail| avail == m))
            .map(str::to_owned);
        let next_model = if !current.is_empty() && models.iter().any(|m| m == &current) {
            current
        } else if let Some(w) = wanted {
            w
        } else {
            models.first().cloned().unwrap_or_default()
        };
        let saved_speaker = draft
            .get(&speaker_key)
            .and_then(|v| v.as_str())
            .map(str::to_owned);
        voice.model.set(next_model.clone());
        self.load_voice(prefix, voice, false, saved_speaker).await;
    }

    pub async fn load_voice(
        &self,
        prefix: &str,
        voice: &VoiceState,
        speaker_changed: bool,
        preferred_speaker: Option<String>,
    ) {
        let rev = voice.revision.get_untracked() + 1;
        voice.revision.set(rev);
        let model = voice.model.get_untracked();
        if model.is_empty() {
            voice.loaded.set(None);
            voice.speaker.set(String::new());
            return;
        }
        let lang = self.lang.get_untracked();
        let mut speaker_arg = if speaker_changed {
            voice.speaker.get_untracked()
        } else {
            String::new()
        };
        let base = format!("/api/studio/voice/{}?", encode_uri_component(&model));
        let query = if speaker_arg.is_empty() {
            base.clone()
        } else {
            format!("{base}speaker={}", encode_uri_component(&speaker_arg))
        };
        match api::get_json::<VoiceResponse>(&query, true, lang).await {
            Ok(mut res) => {
                if voice.revision.get_untracked() != rev {
                    return;
                }
                if !speaker_changed
                    && let Some(pref) = preferred_speaker
                    && pref != res.speaker.to_string()
                    && res.info.speakers.contains_key(&pref)
                {
                    speaker_arg = pref;
                    let q2 = format!("{base}speaker={}", encode_uri_component(&speaker_arg));
                    if let Ok(res2) = api::get_json::<VoiceResponse>(&q2, true, lang).await {
                        if voice.revision.get_untracked() != rev {
                            return;
                        }
                        res = res2;
                    }
                }
                let spk = res.speaker.to_string();
                voice.speaker.set(spk.clone());
                voice.loaded.set(Some(res));
                let _ = prefix;
            }
            Err(err) => {
                if voice.revision.get_untracked() == rev {
                    voice.loaded.set(None);
                    self.explain(&err, None);
                }
            }
        }
    }

    pub fn unload_voice_from_memory(&self) {
        let st = *self;
        spawn_local(async move {
            let lang = st.lang.get_untracked();
            match api::delete_empty("/api/voice", lang).await {
                Ok(()) => st.toast(st.t(Msg::VoiceReleased), false),
                Err(err) => st.explain(&err, None),
            }
        });
    }

    pub fn is_busy(&self) -> bool {
        let live = self.transport.with(|tr| tr.is_live());
        let uploading = self.upload_aborts.with(|m| !m.is_empty());
        live || uploading
    }

    pub fn is_busy_untracked(&self) -> bool {
        self.transport.with_untracked(|tr| tr.is_live())
            || self.upload_aborts.with_untracked(|m| !m.is_empty())
    }

    pub fn start_job(&self, slot: JobSlot, settings: Value, files: Vec<File>) {
        if self.is_busy_untracked() {
            self.toast(self.t(Msg::BusyTask), true);
            return;
        }
        let operation = settings["operation"].as_str().unwrap_or("job").to_owned();
        let st = *self;
        let pane_sig = self.pane(slot);
        let has_files = !files.is_empty();

        spawn_local(async move {
            let lang = st.lang.get_untracked();
            pane_sig.update(|p| {
                p.log = st.t(Msg::Working).to_owned();
                p.is_error = false;
                p.progress_pct = None;
                p.progress_text.clear();
                p.uploading = has_files;
                p.cancelling = false;
                p.running = !has_files;
            });

            let job_id = if has_files {
                let Ok(controller) = AbortController::new() else {
                    st.toast(st.t(Msg::NetworkError), true);
                    pane_sig.update(|p| {
                        p.uploading = false;
                        p.running = false;
                    });
                    return;
                };
                st.upload_aborts.update(|m| {
                    m.insert(slot.key().to_owned(), controller.clone());
                });
                let progress_sig = pane_sig;
                let st_retry = st;
                let res = transfers::send_ticketed_upload(
                    &settings,
                    &files,
                    lang,
                    controller,
                    move |pct| {
                        progress_sig.update(|p| {
                            if !p.cancelling {
                                p.log = format!("{} · {pct}%", st_retry.t(Msg::Uploading));
                            }
                        });
                    },
                    move || {
                        st_retry.toast(st_retry.t(Msg::CancelUploadRetry), false);
                    },
                )
                .await;
                st.upload_aborts.update(|m| {
                    m.remove(slot.key());
                });
                match res {
                    Ok(TicketOutcome::UploadCancelled) => {
                        pane_sig.update(|p| {
                            p.uploading = false;
                            p.cancelling = false;
                            p.running = false;
                            p.log = st.t(Msg::UploadCancelled).to_owned();
                            p.is_error = false;
                        });
                        st.remember_output(slot);
                        return;
                    }
                    Ok(TicketOutcome::Started(id)) => id,
                    Err(err) => {
                        pane_sig.update(|p| {
                            p.uploading = false;
                            p.cancelling = false;
                            p.running = false;
                        });
                        st.explain(&err, Some(slot));
                        return;
                    }
                }
            } else {
                let progress_sig = pane_sig;
                let st_prog = st;
                match transfers::upload_multipart(
                    "/api/studio/job",
                    &settings,
                    &files,
                    lang,
                    move |pct| {
                        progress_sig.update(|p| {
                            p.log = format!("{} · {pct}%", st_prog.t(Msg::Uploading));
                        });
                    },
                    None,
                )
                .await
                {
                    Ok(started) => started.id,
                    Err(err) => {
                        pane_sig.update(|p| {
                            p.uploading = false;
                            p.running = false;
                        });
                        st.explain(&err, Some(slot));
                        return;
                    }
                }
            };

            pane_sig.update(|p| {
                p.uploading = false;
                p.cancelling = false;
            });
            let pending_key = format!(
                "{}pending:{}",
                st.snapshot_prefix.get_untracked(),
                slot.key()
            );
            session::store_preference(&pending_key, &job_id);
            st.follow_job(slot, job_id, operation, js_sys::Date::now(), true)
                .await;
        });
    }

    pub fn cancel_slot(&self, slot: JobSlot) {
        if let Some(controller) = self.upload_aborts.get_untracked().get(slot.key()).cloned() {
            self.pane(slot).update(|p| {
                p.cancelling = true;
                p.log = self.t(Msg::CancellingUpload).to_owned();
            });
            controller.abort();
            return;
        }
        let Some(job_id) = self.pane(slot).get_untracked().job_id else {
            return;
        };
        self.transport.update(|tr| tr.stopping = true);
        let st = *self;
        spawn_local(async move {
            let lang = st.lang.get_untracked();
            let url = format!("/api/studio/job/{}", encode_uri_component(&job_id));
            if let Err(err) = api::delete_empty(&url, lang).await {
                st.transport.update(|tr| tr.stopping = false);
                st.explain(&err, None);
            }
        });
    }

    pub fn cancel_active_transport(&self) {
        if let Some(slot) = self.transport.get_untracked().slot {
            self.cancel_slot(slot);
        } else if let Some(job_id) = self.transport.get_untracked().job_id {
            self.transport.update(|tr| tr.stopping = true);
            let st = *self;
            spawn_local(async move {
                let lang = st.lang.get_untracked();
                let _ = api::delete_empty("/api/job", lang).await;
                let _ = job_id;
            });
        }
    }

    async fn follow_job(
        &self,
        slot: JobSlot,
        job_id: String,
        operation: String,
        started_at_ms: f64,
        original: bool,
    ) {
        let pane_sig = self.pane(slot);
        pane_sig.update(|p| {
            p.job_id = Some(job_id.clone());
            p.running = original;
            p.is_error = false;
        });

        let note = self.read_output_note(slot.key());
        let mut keep_note =
            !original && note.as_ref().and_then(|n| n.after.as_deref()) == Some(&job_id);
        if !keep_note {
            pane_sig.update(|p| {
                p.log = self.t(Msg::Working).to_owned();
            });
        }
        if original {
            self.attach_transport(slot, &job_id, &operation, started_at_ms);
        }

        let mut cursor: u64 = 0;
        let mut retries: u32 = 0;
        let mut running = original;
        let mut log_buffer = String::new();

        loop {
            if pane_sig.get_untracked().job_id.as_deref() != Some(job_id.as_str()) {
                return;
            }
            let lang = self.lang.get_untracked();
            let url = format!(
                "/api/studio/job/{}?cursor={cursor}",
                encode_uri_component(&job_id)
            );
            let job = match api::get_json::<JobPageResponse>(&url, true, lang).await {
                Ok(page) => {
                    if page.studio.is_none() {
                        if !keep_note {
                            pane_sig.update(|p| {
                                p.log.push('\n');
                                p.log.push_str(self.t(Msg::JobUnavailable));
                                p.is_error = true;
                                p.running = false;
                            });
                        }
                        self.detach_transport_if(&job_id);
                        return;
                    }
                    retries = 0;
                    page
                }
                Err(err) => {
                    if err.status == Some(404) || err.status.is_some_and(|s| s < 500) {
                        if !keep_note {
                            pane_sig.update(|p| {
                                p.log.push('\n');
                                p.log.push_str(self.t(Msg::JobUnavailable));
                                p.is_error = true;
                                p.running = false;
                            });
                        }
                        self.detach_transport_if(&job_id);
                        return;
                    }
                    retries += 1;
                    if retries == 1 {
                        self.toast(self.t(Msg::JobReconnect), false);
                    }
                    TimeoutFuture::new((retries * 1000).min(5000)).await;
                    continue;
                }
            };

            if pane_sig.get_untracked().job_id.as_deref() != Some(job_id.as_str()) {
                return;
            }

            if job.status == "running" {
                running = true;
                keep_note = false;
                let started = if job.started_at > 0 {
                    job.started_at as f64
                } else {
                    started_at_ms
                };
                self.attach_transport(slot, &job_id, &job.operation, started);
                pane_sig.update(|p| p.running = true);
            }

            if running {
                let msg_pct = if job.status == "running" {
                    extract_percent(&job.message)
                } else {
                    None
                };
                self.transport.update(|tr| {
                    if tr.job_id.as_deref() == Some(job_id.as_str()) {
                        tr.percent = msg_pct;
                    }
                });
                pane_sig.update(|p| {
                    p.progress_pct = msg_pct;
                    p.progress_text = if msg_pct.is_some() {
                        job.message.clone()
                    } else {
                        String::new()
                    };
                });
            }

            if !keep_note && !job.log.is_empty() {
                let chunk: String = job
                    .log
                    .iter()
                    .map(|l| display_job_line(lang, l))
                    .collect::<Vec<_>>()
                    .join("\n");
                if !log_buffer.is_empty() {
                    log_buffer.push('\n');
                }
                log_buffer.push_str(&chunk);
                pane_sig.update(|p| p.log = log_buffer.clone());
            }

            cursor = job.next_cursor;
            if job.more {
                continue;
            }
            if job.status == "running" {
                TimeoutFuture::new(600).await;
                continue;
            }

            if !keep_note {
                let tail = match job.status.as_str() {
                    "complete" => self.t(Msg::Done).to_owned(),
                    "cancelled" => self.t(Msg::Cancelled).to_owned(),
                    _ => api::tidy_error(&job.message),
                };
                if !log_buffer.is_empty() {
                    log_buffer.push('\n');
                }
                log_buffer.push_str(&tail);
                pane_sig.update(|p| {
                    p.log = log_buffer.clone();
                    p.is_error = job.status == "failed";
                    p.running = false;
                    p.progress_pct = None;
                    p.progress_text.clear();
                });
            } else {
                pane_sig.update(|p| {
                    p.running = false;
                    p.progress_pct = None;
                    p.progress_text.clear();
                });
            }

            let pending_key = format!(
                "{}pending:{}",
                self.snapshot_prefix.get_untracked(),
                slot.key()
            );
            let was_pending = session::preference(&pending_key).as_deref() == Some(job_id.as_str());
            if was_pending {
                session::remove_preference(&pending_key);
            }

            if job.status == "complete" {
                self.present_job_result(slot, &job, running || was_pending, keep_note)
                    .await;
                if running {
                    self.toast(
                        format!(
                            "{} · {}",
                            self.t(Msg::DoneShort),
                            op_label(lang, &job.operation)
                        ),
                        false,
                    );
                }
            }
            self.remember_output(slot);
            self.detach_transport_if(&job_id);
            return;
        }
    }

    fn attach_transport(&self, slot: JobSlot, job_id: &str, operation: &str, started_at_ms: f64) {
        self.transport.update(|tr| {
            if tr.job_id.as_deref() == Some(job_id) {
                return;
            }
            let now = js_sys::Date::now();
            tr.operation = Some(operation.to_owned());
            tr.slot = Some(slot);
            tr.job_id = Some(job_id.to_owned());
            tr.started_at_ms = started_at_ms;
            tr.elapsed_sec = ((now - started_at_ms).max(0.0) / 1000.0).floor() as u64;
            tr.percent = None;
            tr.stopping = false;
        });
    }

    fn detach_transport_if(&self, job_id: &str) {
        self.transport.update(|tr| {
            if tr.job_id.as_deref() == Some(job_id) {
                *tr = ActiveTransport::default();
            }
        });
    }

    async fn present_job_result(
        &self,
        slot: JobSlot,
        job: &JobPageResponse,
        refresh: bool,
        keep_note: bool,
    ) {
        let Some(ref result) = job.result else {
            return;
        };
        let pane_sig = self.pane(slot);
        match job.operation.as_str() {
            "single" => {
                if let Ok(track) = serde_json::from_value::<MediaTrack>(result.clone()) {
                    self.s_out_track.set(Some(track));
                    self.s_ab_active.set('B');
                }
            }
            "batch" => {
                if let Ok(tracks) = serde_json::from_value::<Vec<MediaTrack>>(result.clone()) {
                    let groups = tracks
                        .into_iter()
                        .map(|tr| TrackGroup {
                            name: Some(tr.name.clone()),
                            tracks: vec![tr],
                            suffixes: Vec::new(),
                        })
                        .collect();
                    self.b_results.set(groups);
                }
            }
            "cover" => {
                if let Ok(groups) = serde_json::from_value::<Vec<TrackGroup>>(result.clone()) {
                    self.c_results.set(groups);
                }
            }
            "separate" => {
                if let Ok(groups) = serde_json::from_value::<Vec<TrackGroup>>(result.clone()) {
                    self.p_results.set(groups);
                }
            }
            "finetune_nvc2" => {
                if let Ok(res) = serde_json::from_value::<FinetuneResult>(result.clone()) {
                    if !keep_note {
                        let summary = format!(
                            "{} · {} {} · {} MiB · L1 {:.4}",
                            res.model,
                            res.steps,
                            self.t(Msg::Nvc2StepsUnit),
                            res.peak_vram_mb.round() as i64,
                            res.final_flow_l1
                        );
                        pane_sig.update(|p| {
                            if !p.log.trim().is_empty() {
                                p.log.push('\n');
                            }
                            p.log.push_str(&summary);
                        });
                    }
                    let model_file = res
                        .model
                        .rsplit(['/', '\\'])
                        .next()
                        .unwrap_or(&res.model)
                        .to_owned();
                    self.nvc2_exported_model.set(Some(model_file));
                    if refresh {
                        self.refresh_options().await;
                    }
                }
            }
            "import" => {
                if let Ok(res) = serde_json::from_value::<ImportResult>(result.clone()) {
                    if !keep_note && !res.paths.is_empty() {
                        pane_sig.update(|p| {
                            if !p.log.is_empty() {
                                p.log.push('\n');
                            }
                            p.log.push_str(&res.paths.join("\n"));
                        });
                    }
                    if refresh {
                        self.refresh_options().await;
                    }
                }
            }
            "install_embedder" => {
                if let Ok(res) = serde_json::from_value::<EmbedderResult>(result.clone()) {
                    if !keep_note {
                        pane_sig.update(|p| {
                            if !p.log.is_empty() {
                                p.log.push('\n');
                            }
                            p.log.push_str(&res.path);
                        });
                    }
                    self.options.update(|opts| {
                        for item in &mut opts.embedders {
                            if item.name == "contentvec" {
                                item.installed = true;
                            }
                        }
                    });
                }
            }
            _ => {}
        }
    }

    pub async fn discover_jobs(&self) {
        if self.discover_in_flight.get_untracked() {
            return;
        }
        self.discover_in_flight.set(true);
        let lang = self.lang.get_untracked();
        let records = match api::get_json::<Vec<JobSummary>>("/api/studio/jobs", true, lang).await {
            Ok(list) => list,
            Err(_) => {
                self.discover_in_flight.set(false);
                return;
            }
        };

        for job in &records {
            if let Some(slot) = JobSlot::from_output_id(&job.studio.output) {
                let cur_id = self.pane(slot).get_untracked().job_id;
                if cur_id.as_deref() == Some(job.id.as_str()) {
                    continue;
                }
                let st = *self;
                let id = job.id.clone();
                let op = job.operation.clone();
                let started = if job.started_at > 0 {
                    job.started_at as f64
                } else {
                    js_sys::Date::now()
                };
                let is_running = job.status == "running";
                spawn_local(async move {
                    st.follow_job(slot, id, op, started, is_running).await;
                });
            }
        }

        if !self.transport.get_untracked().is_live()
            && let Ok(current) = api::get_json::<LegacyJobStatus>("/api/job", true, lang).await
            && current.status == "running"
            && !records.iter().any(|r| r.id == current.id)
        {
            if let Ok(latest_list) =
                api::get_json::<Vec<JobSummary>>("/api/studio/jobs", true, lang).await
                && let Some(latest) = latest_list.into_iter().find(|r| r.id == current.id)
                && let Some(slot) = JobSlot::from_output_id(&latest.studio.output)
            {
                let st = *self;
                spawn_local(async move {
                    st.follow_job(
                        slot,
                        latest.id,
                        latest.operation,
                        if latest.started_at > 0 {
                            latest.started_at as f64
                        } else {
                            js_sys::Date::now()
                        },
                        true,
                    )
                    .await;
                });
            } else {
                // Foreign CLI/API job sharing the compute slot.
                let foreign_id = current.id.clone();
                self.transport.set(ActiveTransport {
                    operation: Some(current.operation),
                    slot: None,
                    job_id: Some(foreign_id.clone()),
                    started_at_ms: js_sys::Date::now(),
                    percent: None,
                    elapsed_sec: 0,
                    stopping: false,
                });
                let st = *self;
                spawn_local(async move {
                    loop {
                        TimeoutFuture::new(1500).await;
                        if st.transport.get_untracked().job_id.as_deref() != Some(&foreign_id) {
                            return;
                        }
                        let next = api::get_json::<LegacyJobStatus>(
                            "/api/job",
                            true,
                            st.lang.get_untracked(),
                        )
                        .await;
                        match next {
                            Ok(j) if j.id == foreign_id && j.status == "running" => continue,
                            _ => {
                                st.detach_transport_if(&foreign_id);
                                st.discover_jobs().await;
                                return;
                            }
                        }
                    }
                });
            }
        }
        self.discover_in_flight.set(false);
    }
}

pub fn address_tab() -> Option<Tab> {
    let search = web_sys::window()?.location().search().ok()?;
    let params = web_sys::UrlSearchParams::new_with_str(&search).ok()?;
    let raw = params.get("panel").or_else(|| params.get("tab"))?;
    Tab::parse(&raw)
}

/// Bind a string RwSignal directly to a draft field key.
pub fn remember_str(st: StudioState, key: &str, value: String) {
    st.remember_draft(key, Some(Value::String(value)));
}

pub fn remember_bool(st: StudioState, key: &str, value: bool) {
    st.remember_draft(key, Some(Value::Bool(value)));
}

pub fn format_inspect_rows(lang: Lang, info: &ModelInfo) -> Vec<(String, String)> {
    let ver = api::model_version_label(info);
    let arch = match info.sample_rate {
        Some(sr) => format!("{ver} · {} kHz", sr / 1000),
        None => ver.to_owned(),
    };
    let speakers = if info.speakers.is_empty() {
        info.speaker_count.to_string()
    } else {
        info.speakers
            .iter()
            .map(|(id, name)| format!("{name} · {id}"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let mut rows = vec![
        (t(lang, Msg::Model).to_owned(), arch),
        (
            t(lang, Msg::ContentEmbedder).to_owned(),
            api::embedder_label(&info.embedder).to_owned(),
        ),
        (t(lang, Msg::Speakers).to_owned(), speakers),
        (
            t(lang, Msg::EmbeddedIndex).to_owned(),
            t(
                lang,
                if info.embedded_index {
                    Msg::Yes
                } else {
                    Msg::No
                },
            )
            .to_owned(),
        ),
    ];
    if let Some(ref desc) = info.info
        && !desc.trim().is_empty()
    {
        rows.push((t(lang, Msg::ModelInfo).to_owned(), desc.clone()));
    }
    rows
}

pub fn use_studio() -> StudioState {
    expect_context::<StudioState>()
}
