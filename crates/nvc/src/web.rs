use std::collections::VecDeque;
use std::io::{BufWriter, Seek};
use std::net::{IpAddr, SocketAddr};
use std::ops::ControlFlow;
use std::path::{Component, Path, PathBuf};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
};

use anyhow::{Context, Result, bail, ensure};
use axum::body::Body;
use axum::extract::connect_info::{ConnectInfo, Connected};
use axum::extract::{DefaultBodyLimit, Multipart, Path as RoutePath, State};
use axum::http::uri::Authority;
use axum::http::{StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::serve::IncomingStream;
use axum::{Json, Router};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::io::AsyncWriteExt;
use tokio::net::TcpListener;
use tokio_util::io::ReaderStream;

use crate::audio::{self, Format, conversion_jobs};
use crate::catalog::{ModelInfo, Paths};
use crate::model::{self, ConversionSettings, Nvc2Engine, Nvc2Options};
use crate::separation;

mod share;
mod studio;

pub use share::share_client;

#[derive(Clone, Copy, clap::ValueEnum)]
pub enum Panel {
    Convert,
    Cover,
    Separate,
    Training,
    Library,
}

impl Panel {
    fn path(self) -> &'static str {
        match self {
            Self::Convert => "",
            Self::Cover => "?panel=cover",
            Self::Separate => "?panel=separate",
            Self::Training => "?panel=train",
            Self::Library => "?panel=library",
        }
    }
}

struct StateData {
    paths: Paths,
    job: Mutex<Job>,
    recent_jobs: Mutex<VecDeque<Job>>,
    voice: Arc<Mutex<Option<CachedVoice>>>,
    computing: Arc<AtomicBool>,
    studio: studio::Files,
}

type Shared = Arc<StateData>;

#[derive(Default, Serialize)]
struct Job {
    id: uuid::Uuid,
    operation: String,
    status: JobState,
    message: String,
    log: VecDeque<String>,
    #[serde(serialize_with = "serialize_job_result")]
    result: Option<Arc<Value>>,
    #[serde(skip)]
    studio: Option<studio::jobs::Journal>,
    #[serde(skip)]
    cancelled: Arc<AtomicBool>,
}

fn serialize_job_result<S: serde::Serializer>(
    result: &Option<Arc<Value>>,
    serializer: S,
) -> std::result::Result<S::Ok, S::Error> {
    result.as_deref().serialize(serializer)
}

#[derive(Clone, Copy, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum JobState {
    #[default]
    Idle,
    Running,
    Complete,
    Failed,
    Cancelled,
}

#[derive(Deserialize)]
struct Convert {
    model: String,
    speaker_id: Option<i64>,
    #[serde(default = "automatic")]
    device: String,
    #[serde(default)]
    settings: ConversionSettings,
    #[serde(default)]
    auto_register: bool,
    #[serde(default, alias = "vocoder")]
    nvc2_vocoder: Option<PathBuf>,
    #[serde(default, alias = "ref_pretrain")]
    nvc2_ref_pretrain: Option<PathBuf>,
}

fn automatic() -> String {
    "auto".to_owned()
}

#[derive(Deserialize)]
#[serde(tag = "operation", rename_all = "snake_case")]
enum Action {
    Batch {
        #[serde(flatten)]
        conversion: Convert,
        input: PathBuf,
        output: PathBuf,
        format: Format,
        recursive: bool,
        overwrite: bool,
    },
    Separate {
        input: PathBuf,
        output: PathBuf,
        preset: String,
        format: Format,
        secondary_output: Option<PathBuf>,
        overwrite: bool,
        #[serde(default = "automatic")]
        device: String,
    },
}

impl Action {
    fn name(&self) -> &'static str {
        match self {
            Self::Batch { .. } => "batch",
            Self::Separate { .. } => "separate",
        }
    }

    fn run(
        self,
        state: &StateData,
        cancelled: &AtomicBool,
        mut report: impl FnMut(&str) -> ControlFlow<()>,
    ) -> Result<Value> {
        let paths = &state.paths;
        match self {
            Self::Batch {
                conversion,
                input,
                output,
                format,
                recursive,
                overwrite,
            } => {
                conversion.settings.validate()?;
                let model = installed_model(paths, &conversion.model)?;
                crate::assets::voice(paths, &model, conversion.settings.f0_method, &mut report)?;
                let jobs = conversion_jobs(
                    paths.root.join(input),
                    paths.root.join(output),
                    Some(format),
                    recursive,
                )?;
                let mut outputs = Vec::new();
                let mut unique_outputs = std::collections::HashSet::new();
                for (_, file, _) in &jobs {
                    ensure!(
                        unique_outputs.insert(file),
                        "multiple inputs would write to {}",
                        file.display()
                    );
                    ensure!(
                        overwrite || !file.exists(),
                        "output file already exists: {}",
                        file.display()
                    );
                }
                for (i, (file, output, format)) in jobs.iter().enumerate() {
                    if report(&format!("{} / {} · {}", i + 1, jobs.len(), file.display()))
                        .is_break()
                        || cancelled.load(Ordering::Relaxed)
                    {
                        bail!("batch conversion cancelled");
                    }
                    let converted = convert_voice(state, &conversion, file)?;
                    audio::write_audio(
                        output,
                        &converted.samples,
                        converted.rate,
                        *format,
                        overwrite,
                    )?;
                    outputs.push(output);
                }
                Ok(json!(outputs))
            }
            Self::Separate {
                input,
                output,
                preset,
                format,
                secondary_output,
                overwrite,
                device,
            } => {
                crate::assets::separation(paths, &preset, &mut report)?;
                let secondary_output = secondary_output.map(|path| paths.root.join(path));
                let options = separation::Options {
                    preset: &preset,
                    device: separation::device(&device)?,
                    format,
                    secondary_output: secondary_output.as_deref(),
                    overwrite,
                };
                let outputs = separation::separate(
                    &paths.root,
                    &paths.root.join(input),
                    &paths.root.join(output),
                    options,
                    |progress| {
                        report(&format!(
                            "{} / {} · {} / {}",
                            progress.file_index,
                            progress.file_count,
                            progress.chunks_done,
                            progress.chunks_total
                        ))
                    },
                )?;
                Ok(json!(outputs))
            }
        }
    }
}

/// How the WebUI is reached from outside the machine.
pub enum Share {
    /// Through a Colab/frpc tunnel, with the given frpc client.
    Relay(PathBuf),
    /// Through a tunnel the user started, at this https:// origin.
    Url(String),
}

pub fn serve(
    paths: Paths,
    listen: IpAddr,
    port: u16,
    open: bool,
    panel: Option<Panel>,
    share: Option<Share>,
) -> Result<()> {
    let external = match &share {
        Some(Share::Url(url)) => Some(share::External::new(url)?),
        _ => None,
    };
    let share_client = match share {
        Some(Share::Relay(client)) => Some(client),
        _ => None,
    };
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    runtime.block_on(async {
        let state = Arc::new(StateData {
            paths,
            job: Mutex::default(),
            recent_jobs: Mutex::default(),
            voice: Arc::default(),
            computing: Arc::default(),
            studio: studio::Files::new()?,
        });
        let router = Router::new()
            .route(
                "/",
                get(|| async {
                    (
                        [
                            (header::CONTENT_TYPE, "text/html; charset=utf-8"),
                            (header::CACHE_CONTROL, "no-cache"),
                        ],
                        include_str!("../web/index.html"),
                    )
                }),
            )
            .route(
                "/app.css",
                get(|| async {
                    (
                        [
                            (header::CONTENT_TYPE, "text/css; charset=utf-8"),
                            (header::CACHE_CONTROL, "no-cache"),
                        ],
                        include_str!("../web/app.css"),
                    )
                }),
            )
            .route("/api/options", get(options))
            .route("/api/model/{name}", get(model_info))
            .route("/api/voice", axum::routing::delete(release_voice))
            .route(
                "/api/convert",
                post(convert).layer(DefaultBodyLimit::max(128 * 1024 * 1024)),
            )
            .route(
                "/api/job",
                get(job_status).post(start_job).delete(cancel_job),
            );
        let listener = bind_webui(listen, port).await?;
        let bound = listener.local_addr()?;
        let address = browser_address(bound);
        let mut shutdown = Box::pin(shutdown_signal());
        let mut tunnel = if let Some(client) = share_client.as_deref() {
            tokio::select! {
                biased;
                () = &mut shutdown => return Ok(()),
                tunnel = share::Tunnel::connect(client, address) => Some(tunnel?),
            }
        } else {
            None
        };
        let access = tunnel
            .as_ref()
            .map(share::Tunnel::access)
            .or_else(|| external.as_ref().map(share::External::access));
        let shutdown_state = Arc::clone(&state);
        let app = router
            .merge(studio::routes())
            .layer(middleware::from_fn_with_state(access, local_requests))
            .with_state(state);
        let url = format!(
            "http://{}/{}",
            address,
            panel.map(Panel::path).unwrap_or("")
        );
        println!("{url}");
        if let Some(tunnel) = &tunnel {
            tunnel.announce(panel.map(Panel::path).unwrap_or(""));
        }
        if let Some(external) = &external {
            external.announce(panel.map(Panel::path).unwrap_or(""));
        }
        if open && let Err(error) = open_browser(&url) {
            eprintln!("Could not open {url}: {error}");
        }
        axum::serve(
            listener,
            app.into_make_service_with_connect_info::<LocalEndpoint>(),
        )
        .with_graceful_shutdown(async move {
            if let Some(tunnel) = &mut tunnel {
                tokio::select! {
                    () = &mut shutdown => {},
                    () = tunnel.wait_for_exit() => {},
                }
                tunnel.stop().await;
            } else {
                shutdown.await;
            }
            if let Ok(job) = shutdown_state.job.lock() {
                job.cancelled.store(true, Ordering::Relaxed);
            }
        })
        .await?;
        Ok(())
    })
}

fn browser_address(bound: SocketAddr) -> SocketAddr {
    let ip = match bound.ip() {
        IpAddr::V4(ip) if ip.is_unspecified() => IpAddr::V4(std::net::Ipv4Addr::LOCALHOST),
        IpAddr::V6(ip) if ip.is_unspecified() => IpAddr::V6(std::net::Ipv6Addr::LOCALHOST),
        _ => return bound,
    };
    SocketAddr::new(ip, bound.port())
}

async fn shutdown_signal() {
    let ctrl_c = tokio::signal::ctrl_c();
    #[cfg(unix)]
    if let Ok(mut terminate) =
        tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
    {
        tokio::select! {
            _ = ctrl_c => {},
            _ = terminate.recv() => {},
        }
        return;
    }
    let _ = ctrl_c.await;
}

async fn bind_webui(listen: IpAddr, mut port: u16) -> std::io::Result<TcpListener> {
    loop {
        match TcpListener::bind((listen, port)).await {
            Err(error) if error.kind() == std::io::ErrorKind::AddrInUse && port != u16::MAX => {
                port += 1;
            }
            result => return result,
        }
    }
}

fn open_browser(url: &str) -> std::io::Result<()> {
    use std::process::Command;
    let mut browser = if cfg!(target_os = "windows") {
        let mut browser = Command::new("rundll32.exe");
        browser.arg("url.dll,FileProtocolHandler");
        browser
    } else if cfg!(target_os = "macos") {
        Command::new("open")
    } else {
        Command::new("xdg-open")
    };
    let mut child = browser.arg(url).spawn()?;
    std::thread::spawn(move || {
        let _ = child.wait();
    });
    Ok(())
}

fn asset(mime: &'static str, contents: &'static str) -> impl IntoResponse {
    ([(header::CONTENT_TYPE, mime)], contents)
}

#[derive(Clone, Copy)]
struct LocalEndpoint(Option<SocketAddr>);

impl Connected<IncomingStream<'_, TcpListener>> for LocalEndpoint {
    fn connect_info(stream: IncomingStream<'_, TcpListener>) -> Self {
        Self(stream.io().local_addr().ok())
    }
}

impl LocalEndpoint {
    fn permits(self, authority: &Authority) -> bool {
        let Some(endpoint) = self.0.filter(|_| !authority.as_str().contains('@')) else {
            return false;
        };
        let host = authority.host();
        let local = endpoint.ip().to_canonical();
        let ip = host.trim_matches(['[', ']']).parse::<IpAddr>();
        if local.is_loopback() {
            return host.eq_ignore_ascii_case("localhost")
                || ip.is_ok_and(|ip| ip.to_canonical().is_loopback());
        }
        // A wildcard listener accepts each local interface. The accepted socket
        // supplies its actual address without trusting arbitrary host names.
        let port = authority
            .port_u16()
            .or_else(|| (authority.as_str() == host).then_some(80));
        ip.is_ok_and(|ip| ip.to_canonical() == local) && port == Some(endpoint.port())
    }
}

async fn local_requests(
    State(share): State<Option<share::Access>>,
    ConnectInfo(endpoint): ConnectInfo<LocalEndpoint>,
    request: axum::extract::Request,
    next: Next,
) -> Response {
    let fields = request.headers();
    let host = fields
        .get(header::HOST)
        .and_then(|v| v.to_str().ok())
        .and_then(|name| name.parse::<Authority>().ok());
    let local = host
        .as_ref()
        .is_some_and(|authority| endpoint.permits(authority));
    let public = share
        .as_ref()
        .is_some_and(|share| host.as_ref() == Some(share.authority()));
    let valid_origin = fields.get(header::ORIGIN).is_none_or(|origin| {
        host.as_ref().is_some_and(|host| {
            let scheme = if public { "https://" } else { "http://" };
            origin
                .to_str()
                .is_ok_and(|origin| origin.strip_prefix(scheme) == Some(host.as_str()))
        })
    });
    let cross_site = fields
        .get("sec-fetch-site")
        .is_some_and(|site| site == "cross-site");
    let public_landing =
        public && request.method() == axum::http::Method::GET && request.uri().path() == "/";
    if !(local || public) || !valid_origin || (cross_site && !public_landing) {
        return (
            StatusCode::FORBIDDEN,
            "use the WebUI from its announced URL",
        )
            .into_response();
    }
    if let Some(share) = share
        && !share.authorized(fields.get(header::AUTHORIZATION))
    {
        return (
            StatusCode::UNAUTHORIZED,
            [(
                header::WWW_AUTHENTICATE,
                "Basic realm=\"NVC Studio\", charset=\"UTF-8\"",
            )],
            "NVC sharing requires a password",
        )
            .into_response();
    }
    next.run(request).await
}

#[cfg(test)]
mod listen_tests {
    use super::*;
    use tokio::io::AsyncReadExt;
    use tokio::net::TcpStream;

    #[test]
    fn direct_hosts_match_the_connection_endpoint() {
        for (endpoint, host, permitted) in [
            ("192.0.2.5:7865", "192.0.2.5:7865", true),
            ("192.0.2.5:7865", "192.0.2.5:7866", false),
            ("192.0.2.5:7865", "192.0.2.6:7865", false),
            ("192.0.2.5:7865", "localhost:7865", false),
            ("192.0.2.5:7865", "nvc.attacker.example:7865", false),
            ("192.0.2.5:80", "192.0.2.5", true),
            ("[2001:db8::5]:7865", "[2001:db8::5]:7865", true),
            ("[::ffff:192.0.2.5]:7865", "192.0.2.5:7865", true),
        ] {
            let local = LocalEndpoint(Some(endpoint.parse().unwrap()));
            assert_eq!(local.permits(&host.parse().unwrap()), permitted, "{host}");
        }
    }

    #[tokio::test]
    async fn loopback_keeps_host_and_origin_checks() {
        let listener = bind_webui("127.0.0.1".parse().unwrap(), 0).await.unwrap();
        let address = listener.local_addr().unwrap();
        let app = Router::new()
            .route("/", get(|| async { StatusCode::NO_CONTENT }))
            .layer(middleware::from_fn_with_state(None, local_requests));
        let server = tokio::spawn(async move {
            axum::serve(
                listener,
                app.into_make_service_with_connect_info::<LocalEndpoint>(),
            )
            .await
            .unwrap();
        });
        let local = format!("localhost:{}", address.port());
        for (host, origin, status) in [
            (local.as_str(), local.as_str(), 204),
            (local.as_str(), "other.example", 403),
            ("other.example", "other.example", 403),
        ] {
            let mut stream = TcpStream::connect(address).await.unwrap();
            let request = format!(
                "GET / HTTP/1.1\r\nHost: {host}\r\nOrigin: http://{origin}\r\nConnection: close\r\n\r\n"
            );
            stream.write_all(request.as_bytes()).await.unwrap();
            let mut response = String::new();
            tokio::time::timeout(
                std::time::Duration::from_secs(3),
                stream.read_to_string(&mut response),
            )
            .await
            .unwrap()
            .unwrap();
            assert!(response.starts_with(&format!("HTTP/1.1 {status} ")));
        }
        server.abort();
    }
}

async fn options(State(state): State<Shared>) -> WebResult<Json<Value>> {
    Ok(Json(json!({
        "models": state.paths.models()?,
        "presets": separation::PRESETS,
    })))
}

async fn model_info(
    State(state): State<Shared>,
    RoutePath(name): RoutePath<String>,
) -> WebResult<Json<Value>> {
    let model = installed_model(&state.paths, &name)?;
    Ok(Json(
        tokio::task::spawn_blocking(move || -> Result<Value> {
            let info = ModelInfo::read(&model)?;
            Ok(json!(info))
        })
        .await
        .map_err(anyhow::Error::from)??,
    ))
}

fn installed_model(paths: &Paths, name: &str) -> Result<PathBuf> {
    let path = model_output(paths, name)?;
    ensure!(path.is_file(), "model is not installed");
    Ok(path)
}

fn checkpoint_model(paths: &Paths, name: &str) -> Result<PathBuf> {
    let path = Path::new(name);
    if path.components().count() == 1 {
        installed_model(paths, name)
    } else {
        paths.model(path)
    }
}

fn model_output(paths: &Paths, name: &str) -> Result<PathBuf> {
    let path = Path::new(name);
    let mut parts = path.components();
    ensure!(
        matches!(parts.next(), Some(Component::Normal(_))) && parts.next().is_none(),
        "select an installed model"
    );
    let path = paths.weights.join(path);
    ensure!(
        crate::catalog::is_model_file(&path),
        "model filename must end in .pth or .pt"
    );
    Ok(path)
}

#[derive(PartialEq, Eq)]
struct VoiceKey {
    model: FileVersion,
    speaker: i64,
    vocoder: PathBuf,
    ref_pretrain: Option<PathBuf>,
    device: tch::Device,
    precision: model::Precision,
}

#[derive(PartialEq, Eq)]
struct FileVersion {
    path: PathBuf,
    bytes: u64,
    modified: Option<std::time::SystemTime>,
}

impl FileVersion {
    fn read(path: PathBuf) -> Result<Self> {
        let file =
            std::fs::metadata(&path).with_context(|| format!("checking {}", path.display()))?;
        Ok(Self {
            path,
            bytes: file.len(),
            modified: file.modified().ok(),
        })
    }
}

struct CachedVoice {
    key: VoiceKey,
    engine: Nvc2Engine,
}

fn convert_voice(state: &StateData, request: &Convert, source: &Path) -> Result<model::Audio> {
    request.settings.validate()?;
    let paths = &state.paths;
    let model = installed_model(paths, &request.model)?;
    let info = ModelInfo::read(&model)?;
    let speaker = info.speaker(request.speaker_id)?;
    let vocoder = paths.resolve_nvc2_vocoder(request.nvc2_vocoder.as_deref())?;
    let key = VoiceKey {
        model: FileVersion::read(model)?,
        speaker,
        vocoder,
        ref_pretrain: request.nvc2_ref_pretrain.clone(),
        device: model::weights::device(&request.device)?,
        precision: request.settings.precision,
    };
    let options = Nvc2Options {
        vocoder: request.nvc2_vocoder.clone(),
        ref_pretrain: request.nvc2_ref_pretrain.clone(),
    };
    let mut current = lock(&state.voice)?;
    if current.as_ref().is_none_or(|cached| cached.key != key) {
        *current = None;
        let engine = Nvc2Engine::load(
            paths,
            &key.model.path,
            Some(key.speaker),
            request.settings,
            key.device,
            &options,
        )?;
        *current = Some(CachedVoice { key, engine });
    }
    let engine = &current
        .as_ref()
        .context("voice engine was not loaded")?
        .engine;
    let rate = engine.rate();
    let samples = audio::read_mono(source, rate)?;
    engine.convert(&samples, rate, request.settings, request.auto_register)
}

struct ComputePermit {
    busy: Arc<AtomicBool>,
    voice: Arc<Mutex<Option<CachedVoice>>>,
}

impl Drop for ComputePermit {
    fn drop(&mut self) {
        if let Ok(mut voice) = self.voice.lock()
            && voice
                .as_ref()
                .is_some_and(|cached| cached.key.device != tch::Device::Cpu)
        {
            *voice = None;
        }
        self.busy.store(false, Ordering::Release);
    }
}

fn compute(state: &StateData) -> Result<ComputePermit> {
    state
        .computing
        .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
        .map_err(|_| anyhow::anyhow!("Wait for the current task to finish."))?;
    Ok(ComputePermit {
        busy: Arc::clone(&state.computing),
        voice: Arc::clone(&state.voice),
    })
}

async fn release_voice(State(state): State<Shared>) -> WebResult<StatusCode> {
    tokio::task::spawn_blocking(move || -> Result<()> {
        *lock(&state.voice)? = None;
        Ok(())
    })
    .await
    .map_err(anyhow::Error::from)??;
    Ok(StatusCode::NO_CONTENT)
}

async fn convert(State(state): State<Shared>, mut form: Multipart) -> WebResult<Response> {
    let mut request = None;
    let mut input = None;
    while let Some(mut field) = form.next_field().await.map_err(anyhow::Error::from)? {
        match field.name() {
            Some("settings") if request.is_none() => {
                request = Some(
                    serde_json::from_str::<Convert>(
                        &field.text().await.map_err(anyhow::Error::from)?,
                    )
                    .map_err(anyhow::Error::from)?,
                );
            }
            Some("audio") if input.is_none() => {
                let (staging, path) = tempfile::NamedTempFile::new()
                    .map_err(anyhow::Error::from)?
                    .into_parts();
                let mut staging = tokio::fs::File::from_std(staging);
                while let Some(chunk) = field.chunk().await.map_err(anyhow::Error::from)? {
                    staging
                        .write_all(&chunk)
                        .await
                        .map_err(anyhow::Error::from)?;
                }
                staging.flush().await.map_err(anyhow::Error::from)?;
                input = Some(path);
            }
            _ => return Err(anyhow::anyhow!("unexpected conversion form field").into()),
        }
    }
    let request = request.context("settings are required")?;
    let input = input.context("an audio file is required")?;
    let permit = compute(&state)?;
    let (wav, length) = tokio::task::spawn_blocking(move || -> Result<_> {
        let _permit = permit;
        let result = convert_voice(&state, &request, &input)?;
        let mut wav = tempfile::tempfile()?;
        audio::write_wav(
            BufWriter::new(&mut wav),
            &result.samples,
            result.rate,
            1,
            false,
        )?;
        let length = wav.metadata()?.len();
        wav.rewind()?;
        Ok((wav, length))
    })
    .await
    .map_err(anyhow::Error::from)??;
    Response::builder()
        .header(header::CONTENT_TYPE, "audio/wav")
        .header(header::CACHE_CONTROL, "no-store")
        .header(header::CONTENT_LENGTH, length)
        .body(Body::from_stream(ReaderStream::new(
            tokio::fs::File::from_std(wav),
        )))
        .map_err(|error| anyhow::Error::from(error).into())
}

async fn start_job(
    State(state): State<Shared>,
    Json(action): Json<Action>,
) -> WebResult<StatusCode> {
    let operation = action.name();
    let id = launch_job(state, operation, None, move |state, cancelled| {
        action.run(state, cancelled, |message| {
            job_progress(state, cancelled, message)
        })
    })?;
    Ok(if id.is_some() {
        StatusCode::ACCEPTED
    } else {
        StatusCode::CONFLICT
    })
}

fn launch_job(
    state: Shared,
    operation: &str,
    studio: Option<studio::jobs::Metadata>,
    run: impl FnOnce(&StateData, &AtomicBool) -> Result<Value> + Send + 'static,
) -> Result<Option<uuid::Uuid>> {
    launch_job_with_id(state, operation, studio, None, run)
}

fn launch_job_with_id(
    state: Shared,
    operation: &str,
    studio: Option<studio::jobs::Metadata>,
    id: Option<uuid::Uuid>,
    run: impl FnOnce(&StateData, &AtomicBool) -> Result<Value> + Send + 'static,
) -> Result<Option<uuid::Uuid>> {
    let Ok(permit) = compute(&state) else {
        return Ok(None);
    };
    let cancelled = Arc::new(AtomicBool::new(false));
    let Some(id) = reserve_job_for(&state, operation, &cancelled, studio, id)? else {
        return Ok(None);
    };
    tokio::spawn(async move {
        let work_state = Arc::clone(&state);
        let work_cancelled = Arc::clone(&cancelled);
        let result = tokio::task::spawn_blocking(move || run(&work_state, &work_cancelled))
            .await
            .map_err(anyhow::Error::from)
            .and_then(|result| result);
        let mut job = state.job.lock().unwrap_or_else(|error| error.into_inner());
        finish_job(&mut job, &cancelled, result);
        drop(permit);
    });
    Ok(Some(id))
}

fn reserve_job_for(
    state: &StateData,
    operation: &str,
    cancelled: &Arc<AtomicBool>,
    studio: Option<studio::jobs::Metadata>,
    id: Option<uuid::Uuid>,
) -> Result<Option<uuid::Uuid>> {
    let mut job = lock(&state.job)?;
    if job.status == JobState::Running {
        return Ok(None);
    }
    let mut recent = lock(&state.recent_jobs)?;
    let journal = studio
        .map(|meta| studio::jobs::Journal::new(meta, &state.studio))
        .transpose()?;
    let id = id.unwrap_or_else(uuid::Uuid::new_v4);
    let previous = std::mem::replace(
        &mut *job,
        Job {
            id,
            operation: operation.to_owned(),
            status: JobState::Running,
            studio: journal,
            cancelled: Arc::clone(cancelled),
            ..Default::default()
        },
    );
    if previous.status != JobState::Idle {
        recent.push_back(previous);
        studio::jobs::retain_recent(&mut recent, &job);
    }
    Ok(Some(id))
}

fn job_progress(state: &StateData, cancelled: &AtomicBool, message: &str) -> ControlFlow<()> {
    let mut job = state.job.lock().unwrap_or_else(|error| error.into_inner());
    if cancelled.load(Ordering::Relaxed)
        || job.status != JobState::Running
        || !std::ptr::eq(job.cancelled.as_ref(), cancelled)
    {
        return ControlFlow::Break(());
    }
    if let Some(journal) = &mut job.studio
        && let Err(error) = journal.append(message)
    {
        journal.error = Some(format!("{error:#}"));
        cancelled.store(true, Ordering::Relaxed);
        return ControlFlow::Break(());
    }
    if job.message != message {
        job.message = message.to_owned();
        if job.log.len() == 40 {
            job.log.pop_front();
        }
        job.log.push_back(message.to_owned());
    }
    ControlFlow::Continue(())
}

fn finish_job(job: &mut Job, cancelled: &AtomicBool, result: Result<Value>) {
    if let Some(error) = job.studio.as_mut().and_then(|journal| journal.error.take()) {
        job.status = JobState::Failed;
        job.message = error;
        return;
    }
    match result {
        Ok(result) => {
            job.status = JobState::Complete;
            job.result = Some(Arc::new(result));
        }
        Err(error) => {
            job.status = if cancelled.load(Ordering::Relaxed) {
                JobState::Cancelled
            } else {
                JobState::Failed
            };
            job.message = format!("{error:#}");
        }
    }
}

async fn job_status(State(state): State<Shared>) -> WebResult<Json<Value>> {
    Ok(Json(json!(*lock(&state.job)?)))
}

async fn cancel_job(State(state): State<Shared>) -> WebResult<StatusCode> {
    let job = lock(&state.job)?;
    if job.status == JobState::Running {
        job.cancelled.store(true, Ordering::Relaxed);
    }
    Ok(StatusCode::NO_CONTENT)
}

type WebResult<T> = std::result::Result<T, WebError>;

struct WebError(anyhow::Error);

impl From<anyhow::Error> for WebError {
    fn from(error: anyhow::Error) -> Self {
        Self(error)
    }
}

impl IntoResponse for WebError {
    fn into_response(self) -> Response {
        (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": format!("{:#}", self.0) })),
        )
            .into_response()
    }
}

fn lock<T>(guard: &Mutex<T>) -> Result<std::sync::MutexGuard<'_, T>> {
    guard
        .lock()
        .map_err(|_| anyhow::anyhow!("WebUI state unavailable"))
}
