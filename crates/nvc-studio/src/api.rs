use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use wasm_bindgen::JsCast;
use wasm_bindgen_futures::JsFuture;
use web_sys::{Headers, RequestCache, RequestInit, Response};

use crate::i18n::{Lang, Msg, t};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ApiError {
    pub status: Option<u16>,
    pub message: String,
}

impl std::fmt::Display for ApiError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

/// Strip native libtorch C++ stack traces so users see the actionable reason.
pub fn tidy_error(raw: &str) -> String {
    let head = if let Some((first, _)) = raw.split_once("\nException raised from") {
        first
    } else if let Some((first, _)) = raw.split_once("\nframe #") {
        first
    } else {
        raw
    };
    head.trim().to_owned()
}

pub fn parse_response_error(status: u16, body: &str) -> ApiError {
    let json_message = serde_json::from_str::<Value>(body)
        .ok()
        .and_then(|v| v.get("error").and_then(|e| e.as_str()).map(str::to_owned));
    let message = match json_message {
        Some(msg) if !msg.is_empty() => tidy_error(&msg),
        _ => {
            let trimmed = body.trim();
            if trimmed.is_empty() {
                format!("HTTP {status}")
            } else {
                let preview: String = trimmed.chars().take(180).collect();
                format!("HTTP {status} · {preview}")
            }
        }
    };
    ApiError {
        status: Some(status),
        message,
    }
}

pub fn embedder_label(name: &str) -> &str {
    match name {
        "hubert_base" | "contentvec" => "ContentVec",
        "spin" => "Spin",
        "spin-v2" => "Spin-v2",
        "mhubert147" => "mHuBERT-147",
        other => other,
    }
}

pub fn model_version_label(info: &ModelInfo) -> &'static str {
    if info.version == "nvc3" || info.embedder.eq_ignore_ascii_case("mhubert147") {
        "NVC v3"
    } else {
        "NVC v2"
    }
}

#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
pub struct PitchAvailability {
    pub rmvpe: bool,
    pub fcpe: bool,
    pub rmcpe: bool,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct PresetInfo {
    pub id: String,
    pub label: String,
    pub checkpoint: String,
    #[serde(default)]
    pub installed: bool,
    #[serde(default)]
    pub suffixes: Vec<String>,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct EmbedderInfo {
    pub name: String,
    pub installed: bool,
}

#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
pub struct StudioOptions {
    #[serde(default)]
    pub workspace: String,
    #[serde(default)]
    pub device: String,
    #[serde(default)]
    pub models: Vec<String>,
    #[serde(default)]
    pub presets: Vec<PresetInfo>,
    #[serde(default)]
    pub cover: bool,
    #[serde(default)]
    pub embedders: Vec<EmbedderInfo>,
    #[serde(default)]
    pub nvc2_pretrains: Vec<String>,
    #[serde(default)]
    pub nvc2_vocoders: Vec<String>,
    #[serde(default)]
    pub pitch: PitchAvailability,
}

#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
pub struct ModelInfo {
    #[serde(default)]
    pub speaker_count: i64,
    #[serde(default)]
    pub speakers: BTreeMap<String, String>,
    #[serde(default)]
    pub version: String,
    #[serde(default)]
    pub uses_f0: bool,
    #[serde(default)]
    pub sample_rate: Option<u32>,
    #[serde(default)]
    pub info: Option<String>,
    #[serde(default)]
    pub embedded_index: bool,
    #[serde(default)]
    pub embedder: String,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct VoiceResponse {
    pub info: ModelInfo,
    pub speaker: i64,
    #[serde(default)]
    pub is_nvc2: bool,
    #[serde(default)]
    pub embedded_index: bool,
}

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct ConversionSettingsPayload {
    pub pitch: f64,
    pub f0_method: String,
    pub index_rate: f64,
    pub resample_sr: u32,
    pub precision: String,
    pub nvc2_steps: u16,
    pub nvc2_ode_method: String,
    pub nvc2_cfg: Option<f64>,
}

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct SingleJobRequest {
    pub operation: &'static str,
    pub model: String,
    pub speaker_id: Option<i64>,
    pub device: String,
    pub settings: ConversionSettingsPayload,
    pub auto_register: bool,
}

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct BatchJobRequest {
    pub operation: &'static str,
    pub model: String,
    pub speaker_id: Option<i64>,
    pub device: String,
    pub settings: ConversionSettingsPayload,
    pub auto_register: bool,
    pub input: String,
    pub output: String,
    pub format: String,
    pub recursive: bool,
    pub overwrite: bool,
}

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct CoverJobRequest {
    pub operation: &'static str,
    pub model: String,
    pub speaker_id: Option<i64>,
    pub use_cache: bool,
    pub index_rate: f64,
    pub pitch: f64,
    pub f0_method: String,
    pub vocals_only: bool,
    pub backing: String,
    pub dry: bool,
    pub vocal_gain: f64,
    pub format: String,
    pub device: String,
    pub precision: String,
    pub nvc2_steps: u16,
    pub nvc2_ode_method: String,
    pub nvc2_cfg: Option<f64>,
    pub input: Option<String>,
    pub output: Option<String>,
    pub instrumental: Option<String>,
    pub instrumental_upload: bool,
}

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct SeparateJobRequest {
    pub operation: &'static str,
    pub input: String,
    pub preset: String,
    pub output: String,
    pub secondary_output: Option<String>,
    pub format: String,
    pub overwrite: bool,
    pub device: String,
}

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct FinetuneNvc2Request {
    pub operation: &'static str,
    pub pretrain: String,
    pub input: Option<String>,
    pub name: String,
    pub steps: usize,
    pub batch_size: usize,
    pub save_every: usize,
    pub heldout_tail_sec: f64,
    pub lr: f64,
    pub device: String,
    pub f0_method: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    pub no_v3_ft: bool,
    pub auto_steps: bool,
    pub l2sp_weight: Option<f64>,
    pub null_cfg_prob: Option<f64>,
    pub pitch_perturb: Option<f64>,
    pub degrade_prob: Option<f64>,
}

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct ImportRequest {
    pub operation: &'static str,
    pub target: String,
    pub name: Option<String>,
    pub url: Option<String>,
}

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct InstallEmbedderRequest {
    pub operation: &'static str,
    pub embedder: &'static str,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct JobStudioMeta {
    pub output: String,
    pub stop: String,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub detail: Option<String>,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct JobSummary {
    pub id: String,
    pub operation: String,
    pub status: String,
    #[serde(default)]
    pub started_at: u64,
    pub studio: JobStudioMeta,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct JobPageResponse {
    pub id: String,
    pub operation: String,
    pub status: String,
    #[serde(default)]
    pub started_at: u64,
    #[serde(default)]
    pub studio: Option<JobStudioMeta>,
    #[serde(default)]
    pub message: String,
    #[serde(default)]
    pub log: Vec<String>,
    #[serde(default)]
    pub next_cursor: u64,
    #[serde(default)]
    pub more: bool,
    #[serde(default)]
    pub result: Option<Value>,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct LegacyJobStatus {
    pub id: String,
    pub operation: String,
    pub status: String,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct MediaTrack {
    pub url: String,
    pub name: String,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct TrackGroup {
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub tracks: Vec<MediaTrack>,
    #[serde(default)]
    pub suffixes: Vec<String>,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct FinetuneResult {
    pub model: String,
    pub steps: usize,
    pub peak_vram_mb: f64,
    #[serde(default)]
    pub elapsed_s: f64,
    pub final_flow_l1: f64,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct ImportResult {
    #[serde(default)]
    pub paths: Vec<String>,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct EmbedderResult {
    pub path: String,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct TicketResponse {
    pub id: String,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct CancelResponse {
    #[serde(default)]
    pub upload_cancelled: bool,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct StartJobResponse {
    pub id: String,
}

pub fn encode_uri_component(s: &str) -> String {
    js_sys::encode_uri_component(s)
        .as_string()
        .unwrap_or_else(|| s.to_owned())
}

async fn send_raw(
    url: &str,
    method: &str,
    body: Option<&str>,
    no_store: bool,
    keepalive: bool,
    lang: Lang,
) -> Result<(u16, String, Option<String>), ApiError> {
    let window = web_sys::window().ok_or_else(|| ApiError {
        status: None,
        message: t(lang, Msg::NetworkError).to_owned(),
    })?;
    let init = RequestInit::new();
    init.set_method(method);
    if no_store {
        init.set_cache(RequestCache::NoStore);
    }
    if keepalive {
        // Keepalive is ignored by older browsers cleanly if unsupported, but web-sys exposes it.
        let _ = js_sys::Reflect::set(
            &init,
            &wasm_bindgen::JsValue::from_str("keepalive"),
            &wasm_bindgen::JsValue::TRUE,
        );
    }
    if let Some(json_body) = body {
        let headers = Headers::new().map_err(|_| ApiError {
            status: None,
            message: t(lang, Msg::NetworkError).to_owned(),
        })?;
        let _ = headers.set("Content-Type", "application/json");
        init.set_headers(&headers);
        init.set_body(&wasm_bindgen::JsValue::from_str(json_body));
    }

    let promise = window.fetch_with_str_and_init(url, &init);
    let resp_val = JsFuture::from(promise).await.map_err(|_| ApiError {
        status: None,
        message: t(lang, Msg::NetworkError).to_owned(),
    })?;
    let response: Response = resp_val.dyn_into().map_err(|_| ApiError {
        status: None,
        message: t(lang, Msg::NetworkError).to_owned(),
    })?;
    let status = response.status();
    let content_type = response.headers().get("content-type").ok().flatten();
    let text_promise = response.text().map_err(|_| ApiError {
        status: Some(status),
        message: t(lang, Msg::NetworkError).to_owned(),
    })?;
    let text_val = JsFuture::from(text_promise).await.map_err(|_| ApiError {
        status: Some(status),
        message: t(lang, Msg::NetworkError).to_owned(),
    })?;
    let text = text_val.as_string().unwrap_or_default();
    if !(200..300).contains(&status) {
        return Err(parse_response_error(status, &text));
    }
    Ok((status, text, content_type))
}

pub async fn get_json<T: serde::de::DeserializeOwned>(
    url: &str,
    no_store: bool,
    lang: Lang,
) -> Result<T, ApiError> {
    let (_status, text, _ct) = send_raw(url, "GET", None, no_store, false, lang).await?;
    serde_json::from_str(&text).map_err(|err| ApiError {
        status: None,
        message: format!("Invalid JSON response: {err}"),
    })
}

pub async fn post_empty_json<T: serde::de::DeserializeOwned>(
    url: &str,
    lang: Lang,
) -> Result<T, ApiError> {
    let (_status, text, _ct) = send_raw(url, "POST", None, true, false, lang).await?;
    serde_json::from_str(&text).map_err(|err| ApiError {
        status: None,
        message: format!("Invalid JSON response: {err}"),
    })
}

pub async fn delete_optional_json<T: serde::de::DeserializeOwned>(
    url: &str,
    keepalive: bool,
    lang: Lang,
) -> Result<Option<T>, ApiError> {
    let (status, text, ct) = send_raw(url, "DELETE", None, true, keepalive, lang).await?;
    if status == 204 || !ct.as_deref().is_some_and(|v| v.contains("json")) || text.trim().is_empty()
    {
        return Ok(None);
    }
    serde_json::from_str(&text)
        .map(Some)
        .map_err(|err| ApiError {
            status: None,
            message: format!("Invalid JSON response: {err}"),
        })
}

pub async fn delete_empty(url: &str, lang: Lang) -> Result<(), ApiError> {
    let _ = send_raw(url, "DELETE", None, true, false, lang).await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tidy_error_strips_libtorch_frames() {
        let raw = "CUDA out of memory\nException raised from empty_strided at c10/cuda/CUDACachingAllocator.cpp:10\nframe #0: libtorch";
        assert_eq!(tidy_error(raw), "CUDA out of memory");
        let raw2 = "bad tensor shape\nframe #0: torch::jit";
        assert_eq!(tidy_error(raw2), "bad tensor shape");
    }

    #[test]
    fn parse_response_error_reads_json_error_field() {
        let err = parse_response_error(409, r#"{"error":"Wait for the current task to finish."}"#);
        assert_eq!(err.status, Some(409));
        assert_eq!(err.message, "Wait for the current task to finish.");
    }

    #[test]
    fn finetune_payload_omits_none_seed_and_cover_preserves_dry_flag() {
        let req = FinetuneNvc2Request {
            operation: "finetune_nvc2",
            pretrain: "assets/pretrained_nvc2/ckpt_60000.pt".into(),
            input: None,
            name: "demo".into(),
            steps: 2500,
            batch_size: 16,
            save_every: 1250,
            heldout_tail_sec: 0.0,
            lr: 1.5e-4,
            device: "auto".into(),
            f0_method: "rmcpe".into(),
            seed: None,
            no_v3_ft: false,
            auto_steps: false,
            l2sp_weight: None,
            null_cfg_prob: None,
            pitch_perturb: None,
            degrade_prob: None,
        };
        let v = serde_json::to_value(&req).unwrap();
        assert!(v.get("seed").is_none());
        assert_eq!(v["operation"], "finetune_nvc2");
        assert_eq!(v["f0_method"], "rmcpe");

        let cover = CoverJobRequest {
            operation: "cover",
            model: "voice.pt".into(),
            speaker_id: Some(0),
            use_cache: true,
            index_rate: 0.5,
            pitch: 0.0,
            f0_method: "rmvpe".into(),
            vocals_only: false,
            backing: "convert".into(),
            dry: false,
            vocal_gain: 0.0,
            format: "flac".into(),
            device: "auto".into(),
            precision: "auto".into(),
            nvc2_steps: 12,
            nvc2_ode_method: "midpoint".into(),
            nvc2_cfg: None,
            input: None,
            output: None,
            instrumental: None,
            instrumental_upload: false,
        };
        let cv = serde_json::to_value(&cover).unwrap();
        assert_eq!(cv["dry"], false);
        assert_eq!(cv["operation"], "cover");
    }

    #[test]
    fn model_version_label_distinguishes_nvc3_and_nvc2() {
        let v3 = ModelInfo {
            speaker_count: 1,
            speakers: BTreeMap::new(),
            version: "nvc3".into(),
            uses_f0: true,
            sample_rate: Some(44100),
            info: None,
            embedded_index: true,
            embedder: "mhubert147".into(),
        };
        assert_eq!(model_version_label(&v3), "NVC v3");

        let v3_legacy_ver = ModelInfo {
            version: "nvc2".into(),
            ..v3.clone()
        };
        assert_eq!(model_version_label(&v3_legacy_ver), "NVC v3");

        let v2 = ModelInfo {
            version: "nvc2".into(),
            embedder: "contentvec".into(),
            ..v3
        };
        assert_eq!(model_version_label(&v2), "NVC v2");
    }
}
