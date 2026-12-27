mod files;
pub(super) mod jobs;
mod library;
mod shared_link;
mod transfers;

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{Context, Result, ensure};
use axum::extract::{DefaultBodyLimit, Multipart, Path as RoutePath, Query, State};
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio_util::io::ReaderStream;
use uuid::Uuid;

use super::{
    Action, Convert, JobState, Shared, StateData, WebResult, asset, automatic, checkpoint_model,
    compute, installed_model, job_progress, launch_job_with_id, lock,
};
use crate::audio::{self, Format};
use crate::catalog::{Embedder, ModelInfo};
use crate::cover;
use crate::model::{self, PitchMethod};
use crate::separation::{self, StemFiles};

/// Separation presets `nvc cover` loads.
const COVER_PRESETS: [&str; 3] = [
    "vocals-bs-roformer-ft1-anvuew",
    "karaoke-bs-roformer-anvuew",
    "dereverb-bs-roformer-anvuew-22.5050",
];
const EMBEDDERS: [Embedder; 5] = [
    Embedder::Contentvec,
    Embedder::HubertBase,
    Embedder::Spin,
    Embedder::SpinV2,
    Embedder::Mhubert147,
];

pub(super) use files::Files;

pub(super) fn routes() -> Router<Shared> {
    Router::new()
        .route(
            "/studio/pkg/nvc_studio.js",
            get(|| async {
                (
                    [
                        (header::CONTENT_TYPE, "text/javascript; charset=utf-8"),
                        (header::CACHE_CONTROL, "no-cache"),
                    ],
                    include_str!("../../web/pkg/nvc_studio.js"),
                )
            }),
        )
        .route(
            "/studio/pkg/nvc_studio_bg.wasm",
            get(|| async {
                (
                    [
                        (header::CONTENT_TYPE, "application/wasm"),
                        (header::CACHE_CONTROL, "no-cache"),
                    ],
                    include_bytes!("../../web/pkg/nvc_studio_bg.wasm").as_slice(),
                )
            }),
        )
        .route(
            "/studio/wordmark.svg",
            get(|| async {
                asset(
                    "image/svg+xml; charset=utf-8",
                    include_str!("../../web/wordmark.svg"),
                )
            }),
        )
        .route(
            "/studio/logo.svg",
            get(|| async {
                asset(
                    "image/svg+xml; charset=utf-8",
                    include_str!("../../web/logo.svg"),
                )
            }),
        )
        .route("/studio/fonts/{name}", get(font_asset))
        .route("/api/studio/options", get(options))
        .route("/api/studio/voice/{name}", get(voice).delete(delete_voice))
        .route("/api/studio/export/{name}", get(export_voice))
        .route("/api/studio/inspect", get(inspect))
        .route("/api/studio/media/{id}", get(files::media))
        .route("/api/studio/conversion-ticket", post(transfers::ticket))
        .route("/api/studio/jobs", get(jobs::list))
        .route("/api/studio/job/{id}", get(jobs::status).delete(cancel))
        .route(
            "/api/studio/job",
            post(start).layer(DefaultBodyLimit::max(files::UPLOAD_LIMIT)),
        )
}

async fn font_asset(RoutePath(name): RoutePath<String>) -> Response {
    let bytes: &[u8] = match name.as_str() {
        "ibm-plex-sans-latin.woff2" => include_bytes!("../../web/fonts/ibm-plex-sans-latin.woff2"),
        "ibm-plex-sans-cyrillic.woff2" => {
            include_bytes!("../../web/fonts/ibm-plex-sans-cyrillic.woff2")
        }
        "ibm-plex-mono-400-latin.woff2" => {
            include_bytes!("../../web/fonts/ibm-plex-mono-400-latin.woff2")
        }
        "ibm-plex-mono-400-cyrillic.woff2" => {
            include_bytes!("../../web/fonts/ibm-plex-mono-400-cyrillic.woff2")
        }
        "ibm-plex-mono-500-latin.woff2" => {
            include_bytes!("../../web/fonts/ibm-plex-mono-500-latin.woff2")
        }
        "ibm-plex-mono-500-cyrillic.woff2" => {
            include_bytes!("../../web/fonts/ibm-plex-mono-500-cyrillic.woff2")
        }
        _ => return StatusCode::NOT_FOUND.into_response(),
    };
    (
        [
            (header::CONTENT_TYPE, "font/woff2"),
            (header::CACHE_CONTROL, "public, max-age=31536000, immutable"),
        ],
        bytes,
    )
        .into_response()
}

async fn options(State(state): State<Shared>) -> WebResult<Json<Value>> {
    let paths = &state.paths;
    let workers = std::thread::available_parallelism().map_or(1, usize::from);
    let device = match model::weights::device("auto")? {
        tch::Device::Cuda(index) => format!("cuda:{index}"),
        tch::Device::Mps => "mps".to_owned(),
        _ => "cpu".to_owned(),
    };
    let presets: Vec<Value> = separation::PRESETS
        .iter()
        .map(|preset| {
            let mut value = json!(preset);
            value["installed"] = json!(separation::installed(&paths.root, preset));
            value
        })
        .collect();
    // Checkpoints download on first use; the configs ship with the project.
    let configs = separation::weights_directory(&paths.root);
    let cover = COVER_PRESETS.iter().all(|id| {
        separation::PRESETS
            .iter()
            .any(|preset| preset.id == *id && configs.join(preset.config).is_file())
    });
    let embedders: Vec<Value> = EMBEDDERS
        .iter()
        .map(|embedder| json!({ "name": embedder.name(), "installed": embedder.directory(paths).is_dir() }))
        .collect();
    let mut nvc2_vocoders = Vec::new();
    if paths.vocoders.is_dir() {
        for entry in walkdir::WalkDir::new(&paths.vocoders)
            .follow_links(true)
            .max_depth(2)
            .into_iter()
            .filter_map(std::result::Result::ok)
        {
            let dir = entry.path();
            if dir.join("config.json").is_file() && dir.join("model.ckpt").is_file() {
                let rel = dir.strip_prefix(&paths.root).unwrap_or(dir);
                nvc2_vocoders.push(rel.to_string_lossy().into_owned());
            }
        }
        nvc2_vocoders.sort();
    }
    Ok(Json(json!({
        "workspace": paths.root,
        "device": device,
        "models": paths.models()?,
        "presets": presets,
        "cover": cover,
        "embedders": embedders,
        "nvc2_pretrains": library::pretrains(paths),
        "nvc2_vocoders": nvc2_vocoders,
        "workers": workers.clamp(1, 8),
        "pitch": {
            "rmvpe": true,
            "fcpe": true,
            "rmcpe": true,
        },
        "ode_methods": ["midpoint", "euler", "heun"],
        "formats": ["wav", "flac", "mp3", "m4a"],
    })))
}

#[derive(Deserialize)]
struct SpeakerQuery {
    speaker: Option<i64>,
}

async fn voice(
    State(state): State<Shared>,
    RoutePath(name): RoutePath<String>,
    Query(query): Query<SpeakerQuery>,
) -> WebResult<Json<Value>> {
    let result = tokio::task::spawn_blocking(move || -> Result<Value> {
        let paths = &state.paths;
        let path = installed_model(paths, &name)?;
        let info = ModelInfo::read(&path)?;
        let speaker = info.speaker(query.speaker)?;
        Ok(json!({
            "info": info,
            "speaker": speaker,
            "is_nvc2": true,
            "embedded_index": info.embedded_index,
        }))
    })
    .await
    .map_err(anyhow::Error::from)??;
    Ok(Json(result))
}

async fn delete_voice(
    State(state): State<Shared>,
    RoutePath(name): RoutePath<String>,
) -> WebResult<Json<Value>> {
    let models = tokio::task::spawn_blocking(move || -> Result<Vec<String>> {
        let _permit = compute(&state)?;
        let path = installed_model(&state.paths, &name)?;
        *lock(&state.voice)? = None;
        fs::remove_file(&path)?;
        state.paths.models()
    })
    .await
    .map_err(anyhow::Error::from)??;
    Ok(Json(json!({ "models": models })))
}

/// Download an installed voice checkpoint directly as an attachment.
async fn export_voice(
    State(state): State<Shared>,
    RoutePath(name): RoutePath<String>,
) -> WebResult<Response> {
    let (file, length, file_name) = tokio::task::spawn_blocking(move || -> Result<_> {
        let model = installed_model(&state.paths, &name)?;
        let file = fs::File::open(&model)?;
        let length = file.metadata()?.len();
        let file_name = model
            .file_name()
            .and_then(|s| s.to_str())
            .context("invalid model filename")?
            .to_owned();
        Ok((file, length, file_name))
    })
    .await
    .map_err(anyhow::Error::from)??;
    let ascii: String = file_name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || "._-".contains(c) {
                c
            } else {
                '_'
            }
        })
        .collect();
    let encoded: String = file_name
        .bytes()
        .map(|byte| {
            if byte.is_ascii_alphanumeric() || b"._-".contains(&byte) {
                (byte as char).to_string()
            } else {
                format!("%{byte:02X}")
            }
        })
        .collect();
    Response::builder()
        .header(header::CONTENT_TYPE, "application/octet-stream")
        .header(header::CACHE_CONTROL, "no-store")
        .header(header::CONTENT_LENGTH, length)
        .header(
            header::CONTENT_DISPOSITION,
            format!("attachment; filename=\"{ascii}\"; filename*=UTF-8''{encoded}"),
        )
        .body(axum::body::Body::from_stream(ReaderStream::new(
            tokio::fs::File::from_std(file),
        )))
        .map_err(|error| anyhow::Error::from(error).into())
}

#[derive(Deserialize)]
struct InspectQuery {
    path: PathBuf,
}

async fn inspect(
    State(state): State<Shared>,
    Query(query): Query<InspectQuery>,
) -> WebResult<Json<Value>> {
    let info = tokio::task::spawn_blocking(move || {
        let path = checkpoint_model(
            &state.paths,
            query.path.to_str().context("invalid model name")?,
        )?;
        ModelInfo::read(&path)
    })
    .await
    .map_err(anyhow::Error::from)??;
    Ok(Json(json!(info)))
}

#[derive(Deserialize)]
#[serde(tag = "operation", rename_all = "snake_case")]
enum Extra {
    Single {
        #[serde(flatten)]
        request: Convert,
    },
    Import {
        #[serde(flatten)]
        request: library::Import,
    },
    InstallEmbedder {
        embedder: Embedder,
    },
    Cover {
        #[serde(flatten)]
        request: CoverJob,
    },
    FinetuneNvc2 {
        pretrain: PathBuf,
        #[serde(default)]
        input: Option<PathBuf>,
        name: String,
        #[serde(default = "default_nvc2_steps")]
        steps: usize,
        #[serde(default = "default_nvc2_batch")]
        batch_size: usize,
        #[serde(default = "default_nvc2_save_every")]
        save_every: usize,
        #[serde(default)]
        heldout_tail_sec: f64,
        #[serde(default = "default_nvc2_lr")]
        lr: f64,
        #[serde(default = "automatic")]
        device: String,
        #[serde(default)]
        f0_method: PitchMethod,
        #[serde(default = "default_nvc2_seed")]
        seed: u64,
        #[serde(default)]
        no_v3_ft: bool,
        #[serde(default)]
        auto_steps: bool,
        #[serde(default)]
        l2sp_weight: Option<f64>,
        #[serde(default)]
        null_cfg_prob: Option<f64>,
        #[serde(default)]
        pitch_perturb: Option<f64>,
        #[serde(default)]
        degrade_prob: Option<f64>,
    },
}

impl Extra {
    fn run(
        self,
        state: &StateData,
        uploads: files::Uploads,
        cancelled: &AtomicBool,
    ) -> Result<Value> {
        let report = |message: &str| job_progress(state, cancelled, message);
        let paths = &state.paths;
        match self {
            Self::Single { request } => {
                let mut prepare = |message: &str| job_progress(state, cancelled, message);
                let model = installed_model(paths, &request.model)?;
                crate::assets::voice(paths, &model, request.settings.f0_method, &mut prepare)?;
                ensure!(
                    report("Converting audio").is_continue(),
                    "conversion cancelled"
                );
                let file = uploads.one()?;
                let result = super::convert_voice(state, &request, file)?;
                ensure!(
                    report("Saving converted audio").is_continue(),
                    "conversion cancelled"
                );
                let output = tempfile::TempDir::new_in(state.studio.workspace.path())?;
                let out_path = output.path().join("converted.wav");
                audio::write_audio(&out_path, &result.samples, result.rate, Format::Wav, false)?;
                let media = state.studio.publish("single", [out_path], Some(output))?;
                Ok(json!(media[0]))
            }
            Self::Import { request } => library::import(paths, request, &uploads, report),
            Self::InstallEmbedder { embedder } => {
                ensure!(uploads.files.is_empty(), "unexpected uploaded files");
                Ok(json!({ "path": embedder.install(paths, report)? }))
            }
            Self::Cover { request } => request.run(state, uploads, report),
            Self::FinetuneNvc2 {
                pretrain,
                input,
                name,
                steps,
                batch_size,
                save_every,
                heldout_tail_sec,
                lr,
                device,
                f0_method,
                seed,
                no_v3_ft,
                auto_steps,
                l2sp_weight,
                null_cfg_prob,
                pitch_perturb,
                degrade_prob,
            } => {
                let clean_name = files::filename(&name)?.to_string_lossy().into_owned();
                let mut prepare = |message: &str| job_progress(state, cancelled, message);
                let pretrain = crate::assets::pretrain_if_known(paths, &pretrain, &mut prepare)?;
                ensure!(
                    pretrain.is_file(),
                    "NVC v2 pretrain checkpoint not found: {}",
                    pretrain.display()
                );
                let (_staging, input) = match nonempty(&input) {
                    Some(path) => {
                        ensure!(
                            uploads.files.is_empty(),
                            "use a training folder path or uploads, not both"
                        );
                        (None, paths.root.join(path))
                    }
                    None => {
                        let (guard, dir) = uploads.into_audio_dir(state.studio.workspace.path())?;
                        (Some(guard), dir)
                    }
                };
                ensure!(
                    matches!(f0_method, PitchMethod::Rmvpe | PitchMethod::Rmcpe),
                    "NVC training supports only rmvpe or rmcpe pitch extraction"
                );
                crate::assets::pitch(paths, f0_method, &mut prepare)?;
                *lock(&state.voice)? = None;
                let request = model::nvc2::finetune::Request {
                    pretrain,
                    input,
                    output: None,
                    name: Some(clean_name),
                    steps,
                    batch_size,
                    save_every,
                    heldout_tail_sec,
                    lr,
                    device,
                    f0_method,
                    seed,
                    no_v3_ft,
                    auto_steps,
                    l2sp_weight,
                    null_cfg_prob,
                    pitch_perturb,
                    degrade_prob,
                    ..Default::default()
                };
                Ok(json!(model::nvc2::finetune::run(paths, request, report)?))
            }
        }
    }
}

fn default_nvc2_steps() -> usize {
    2500
}

fn default_nvc2_batch() -> usize {
    16
}

fn default_nvc2_save_every() -> usize {
    1250
}

fn default_nvc2_lr() -> f64 {
    1.5e-4
}

fn default_nvc2_seed() -> u64 {
    2026
}

fn enabled() -> bool {
    true
}

fn nonempty(path: &Option<PathBuf>) -> Option<&PathBuf> {
    path.as_ref().filter(|path| !path.as_os_str().is_empty())
}

/// A song (or vocal stem) converted layer by layer, see [`cover`].
#[derive(Deserialize)]
struct CoverJob {
    model: String,
    speaker_id: Option<i64>,
    #[serde(default = "default_cover_index_rate")]
    index_rate: f32,
    #[serde(default)]
    pitch: f32,
    #[serde(default)]
    f0_method: PitchMethod,
    /// A song or a folder of songs on the server; uploads are used when empty.
    #[serde(default)]
    input: Option<PathBuf>,
    /// Folder for the results; a temporary folder when empty.
    #[serde(default)]
    output: Option<PathBuf>,
    #[serde(default)]
    vocals_only: bool,
    /// Instrumental on the server for a single vocal stem.
    #[serde(default)]
    instrumental: Option<PathBuf>,
    /// The second uploaded file is the instrumental of the first.
    #[serde(default)]
    instrumental_upload: bool,
    backing: cover::Backing,
    #[serde(default)]
    dry: bool,
    #[serde(default)]
    vocal_gain: f32,
    format: Format,
    #[serde(default = "enabled")]
    use_cache: bool,
    #[serde(default = "automatic")]
    device: String,
    #[serde(default)]
    precision: model::Precision,
    #[serde(default = "default_nvc2_infer_steps")]
    nvc2_steps: u16,
    #[serde(default)]
    nvc2_ode_method: model::nvc2::config::OdeMethod,
    #[serde(default)]
    nvc2_cfg: Option<f32>,
    #[serde(default)]
    nvc2_vocoder: Option<PathBuf>,
    #[serde(default)]
    nvc2_ref_pretrain: Option<PathBuf>,
}

fn default_cover_index_rate() -> f32 {
    0.5
}

fn default_nvc2_infer_steps() -> u16 {
    12
}

impl CoverJob {
    fn run(
        self,
        state: &StateData,
        uploads: files::Uploads,
        report: impl FnMut(&str) -> std::ops::ControlFlow<()>,
    ) -> Result<Value> {
        let paths = &state.paths;
        let model = installed_model(paths, &self.model)?;
        let server_instrumental = nonempty(&self.instrumental).map(|path| paths.root.join(path));
        let (inputs, instrumental) = if let Some(input) = nonempty(&self.input) {
            ensure!(
                uploads.files.is_empty(),
                "use an input path or uploads, not both"
            );
            let input = paths.root.join(input);
            let inputs = if input.is_dir() {
                audio::files(&input, false)?
                    .into_iter()
                    .filter(|file| audio::is_audio(file))
                    .collect()
            } else {
                vec![input]
            };
            (inputs, server_instrumental)
        } else {
            let mut inputs = uploads.files.clone();
            let instrumental = if self.instrumental_upload {
                ensure!(
                    inputs.len() == 2,
                    "upload one vocal stem and its instrumental"
                );
                inputs.pop()
            } else {
                server_instrumental
            };
            (inputs, instrumental)
        };
        ensure!(!inputs.is_empty(), "supply a song path or upload audio");
        ensure!(
            inputs.iter().all(|file| audio::is_audio(file)),
            "unsupported audio file extension"
        );
        if instrumental.is_some() {
            ensure!(self.vocals_only, "an instrumental goes with vocal stems");
            ensure!(
                inputs.len() == 1,
                "an instrumental goes with one vocal stem"
            );
        }
        let (output, staging) = match nonempty(&self.output) {
            Some(path) => (paths.root.join(path), None),
            None => {
                let staging = tempfile::TempDir::new_in(state.studio.workspace.path())?;
                (staging.path().to_owned(), Some(staging))
            }
        };
        fs::create_dir_all(&output)?;
        *lock(&state.voice)? = None;
        let request = cover::Request {
            input: inputs,
            output,
            model,
            index_rate: self.index_rate,
            pitch: self.pitch,
            f0_method: self.f0_method,
            speaker_id: self.speaker_id,
            vocals_only: self.vocals_only,
            instrumental: instrumental.into_iter().collect(),
            backing: self.backing,
            dry: self.dry,
            vocal_gain: self.vocal_gain,
            device: self.device,
            precision: self.precision,
            nvc2_steps: self.nvc2_steps,
            nvc2_ode_method: self.nvc2_ode_method,
            nvc2_cfg: self.nvc2_cfg,
            nvc2_vocoder: self.nvc2_vocoder,
            nvc2_ref_pretrain: self.nvc2_ref_pretrain,
            format: self.format,
            use_cache: Some(self.use_cache),
        };
        let rendered = cover::render(paths, &request, report)?;
        let media = state.studio.publish(
            "cover",
            rendered
                .iter()
                .flat_map(|item| item.files.iter().map(|(_, path)| path.clone())),
            staging,
        )?;
        let mut media = media.into_iter();
        let groups: Vec<Value> = rendered
            .iter()
            .map(|item| {
                let tracks: Vec<_> = media.by_ref().take(item.files.len()).collect();
                let kinds: Vec<_> = item.files.iter().map(|(kind, _)| *kind).collect();
                let name = item.input.file_name().map(|name| name.to_string_lossy());
                json!({ "name": name, "tracks": tracks, "suffixes": kinds })
            })
            .collect();
        Ok(json!(groups))
    }
}

fn native(
    mut action: Action,
    state: &StateData,
    uploads: files::Uploads,
    cancelled: &AtomicBool,
) -> Result<Value> {
    let report = |message: &str| job_progress(state, cancelled, message);
    match &mut action {
        Action::Batch { input, .. } | Action::Separate { input, .. }
            if input.as_os_str().is_empty() =>
        {
            ensure!(
                !uploads.files.is_empty(),
                "supply an input path or upload audio"
            );
            ensure!(
                uploads.files.iter().all(|file| audio::is_audio(file)),
                "unsupported audio file extension"
            );
            *input = uploads.directory.path().to_owned();
        }
        _ => ensure!(uploads.files.is_empty(), "unexpected uploaded files"),
    }
    let preset = match &action {
        Action::Separate { preset, .. } => {
            separation::PRESETS.iter().find(|item| item.id == preset)
        }
        _ => None,
    };
    let is_batch = matches!(action, Action::Batch { .. });
    if !is_batch {
        *lock(&state.voice)? = None;
    }
    let result = action.run(state, cancelled, report)?;
    if let Some(preset) = preset {
        let stems: Vec<StemFiles> = serde_json::from_value(result)?;
        let paths = stems
            .iter()
            .flat_map(|file| [file.primary.clone(), file.secondary.clone()]);
        let media = state.studio.publish("separate", paths, None)?;
        let results: Vec<_> = stems
            .iter()
            .zip(media.as_chunks::<2>().0)
            .map(|(file, tracks)| {
                let name = file.input.file_name().map(|name| name.to_string_lossy());
                json!({"name": name, "tracks": tracks, "suffixes": preset.suffixes})
            })
            .collect();
        Ok(json!(results))
    } else if is_batch {
        let paths: Vec<PathBuf> = serde_json::from_value(result)?;
        Ok(json!(state.studio.publish("batch", paths, None)?))
    } else {
        Ok(result)
    }
}

async fn start(
    State(state): State<Shared>,
    Query(query): Query<transfers::Query>,
    form: Multipart,
) -> WebResult<Response> {
    let Some(transfers::Received {
        settings,
        uploads,
        transfer,
    }) = transfers::receive(&state, form, query.ticket).await?
    else {
        return Ok(StatusCode::GONE.into_response());
    };
    let operation = settings["operation"]
        .as_str()
        .context("job operation is required")?
        .to_owned();
    let meta = jobs::Metadata::from_settings(&operation, &settings)?;
    let accepted = transfers::handoff(transfer, || match operation.as_str() {
        "single" | "import" | "install_embedder" | "cover" | "finetune_nvc2" => {
            let action: Extra = serde_json::from_value(settings).map_err(anyhow::Error::from)?;
            launch_job_with_id(
                state,
                &operation,
                Some(meta),
                query.ticket,
                move |state, cancelled| action.run(state, uploads, cancelled),
            )
        }
        _ => {
            let action: Action = serde_json::from_value(settings).map_err(anyhow::Error::from)?;
            launch_job_with_id(
                state,
                &operation,
                Some(meta),
                query.ticket,
                move |state, cancelled| native(action, state, uploads, cancelled),
            )
        }
    })?;
    Ok(match accepted {
        None => StatusCode::GONE.into_response(),
        Some(Some(id)) => (StatusCode::ACCEPTED, Json(json!({ "id": id }))).into_response(),
        Some(None) => (
            StatusCode::CONFLICT,
            Json(json!({ "error": "Wait for the current task to finish." })),
        )
            .into_response(),
    })
}

async fn cancel(
    State(state): State<Shared>,
    RoutePath(id): RoutePath<Uuid>,
) -> WebResult<Response> {
    if state.studio.tickets.revoke(id)? {
        return Ok(Json(json!({ "upload_cancelled": true })).into_response());
    }
    let job = lock(&state.job)?;
    if job.id != id {
        return Ok(StatusCode::NOT_FOUND.into_response());
    }
    if job.status == JobState::Running {
        job.cancelled.store(true, Ordering::Relaxed);
    }
    Ok(StatusCode::NO_CONTENT.into_response())
}
