#[cfg(feature = "inference")]
mod pymss;

use std::path::PathBuf;

use anyhow::Result;
#[cfg(feature = "inference")]
use anyhow::ensure;
use clap::{Parser, Subcommand};

use nvc::catalog::{ModelInfo, Paths};
#[cfg(feature = "inference")]
use nvc::{audio, catalog, model, separation, web};

#[derive(Parser)]
#[command(version, about = "NVC v2 Voice Conversion & PyMSS Audio Separation")]
struct Cli {
    #[arg(long, global = true, default_value = ".")]
    root: PathBuf,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Serve the NVC Studio WebUI.
    #[cfg(feature = "inference")]
    Serve {
        #[arg(long, default_value = "127.0.0.1")]
        listen: std::net::IpAddr,
        #[arg(long, default_value_t = 7865)]
        port: u16,
        #[arg(long)]
        open: bool,
        #[arg(long, value_enum)]
        panel: Option<web::Panel>,
        /// Share NVC Studio through a remote tunnel with an access password.
        #[arg(long)]
        colab: bool,
        /// Path to the frpc executable used by `--colab`.
        #[arg(long, requires = "colab")]
        share_client: Option<PathBuf>,
        /// Accept requests from an external tunnel (cloudflared, localtunnel) at this
        /// https:// address behind the same login protection as `--colab`.
        #[arg(long, conflicts_with = "colab")]
        public_url: Option<String>,
    },
    /// Convert one file or a directory of recordings with an NVC v2 voice model.
    Infer {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        list_speakers: bool,
        #[cfg(feature = "inference")]
        #[command(flatten)]
        options: InferOptions,
    },
    /// Show the metadata of an NVC v2 checkpoint.
    ModelInfo { model: PathBuf },
    /// Finetune a single-artist NVC v2 checkpoint without a discriminator in <= 8 GB VRAM.
    #[cfg(feature = "inference")]
    #[command(visible_alias = "finetune-nvc2")]
    Train(model::nvc2::finetune::Request),
    /// Convert a song layer by layer: split lead, backing and reverb, convert each dry
    /// layer on its own and rebuild the mix.
    #[cfg(feature = "inference")]
    Cover(nvc::cover::Request),
    /// Install a supported content embedder under assets.
    #[cfg(feature = "inference")]
    InstallEmbedder {
        #[arg(value_enum)]
        embedder: catalog::Embedder,
    },
    /// Separate vocals or remove reverb with the PyMSS presets.
    #[cfg(feature = "inference")]
    Separate {
        #[arg(long)]
        list_presets: bool,
        #[arg(long, required_unless_present = "list_presets")]
        input: Option<PathBuf>,
        #[arg(long, required_unless_present = "list_presets")]
        output: Option<PathBuf>,
        #[arg(long)]
        secondary_output: Option<PathBuf>,
        #[arg(long, default_value = "vocals-bs-roformer-368")]
        preset: String,
        #[arg(long, default_value = "auto")]
        device: String,
        #[arg(long, value_enum, default_value = "wav")]
        format: audio::Format,
        #[arg(long)]
        overwrite: bool,
    },
    /// PyMSS model catalog and configurable separation.
    #[cfg(feature = "inference")]
    Pymss(pymss::Cli),
}

#[cfg(feature = "inference")]
#[derive(clap::Args)]
struct InferOptions {
    #[arg(long)]
    input: Option<PathBuf>,
    #[arg(long)]
    output: Option<PathBuf>,
    /// Reset the synthesis noise seed for each input file for repeatable comparisons.
    #[arg(long)]
    seed: Option<i64>,
    #[arg(long)]
    speaker_id: Option<i64>,
    #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
    pitch: f32,
    #[arg(long, value_enum, default_value = "rmvpe")]
    f0_method: model::PitchMethod,
    #[arg(long, default_value_t = 0.75)]
    index_rate: f32,
    #[arg(long, default_value_t = 0.8)]
    protect: f32,
    #[arg(long, default_value_t = 0)]
    resample_sr: u32,
    #[arg(long, value_enum)]
    format: Option<audio::Format>,
    #[arg(long)]
    recursive: bool,
    #[arg(long)]
    overwrite: bool,
    #[arg(long, default_value = "auto")]
    device: String,
    #[arg(long, value_enum, default_value = "auto")]
    precision: model::Precision,
    /// Number of NVC v2 ODE integration steps.
    #[arg(long, default_value_t = 12)]
    nvc2_steps: u16,
    /// NVC v2 ODE integration method (midpoint or euler).
    #[arg(long, value_enum, default_value_t = model::nvc2::config::OdeMethod::Midpoint)]
    nvc2_ode_method: model::nvc2::config::OdeMethod,
    /// NVC v2 pretrain-reference CFG scale.
    #[arg(long)]
    nvc2_cfg: Option<f32>,
    /// Override NVC v2 44.1 kHz vocoder directory containing config.json and model.ckpt.
    #[arg(long)]
    nvc2_vocoder: Option<PathBuf>,
    /// Reference multi-speaker NVC v2 pretrain checkpoint for CFG during conversion.
    #[arg(long)]
    nvc2_ref_pretrain: Option<PathBuf>,
    /// Automatically match source median F0 to the target artist median register.
    #[arg(long)]
    auto_register: bool,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let paths = Paths::new(&cli.root)?;
    match cli.command {
        #[cfg(feature = "inference")]
        Command::Serve {
            listen,
            port,
            open,
            panel,
            colab,
            share_client,
            public_url,
        } => web::serve(
            paths,
            listen,
            port,
            open,
            panel,
            match (colab, public_url) {
                (true, _) => Some(web::Share::Relay(share_client.unwrap_or_else(web::share_client))),
                (false, Some(url)) => Some(web::Share::Url(url)),
                (false, None) => None,
            },
        )?,
        #[cfg(feature = "inference")]
        Command::Pymss(cli) => pymss::run(&paths, cli)?,
        Command::Infer {
            model,
            list_speakers,
            #[cfg(feature = "inference")]
            options,
        } => {
            let model = paths.model(&model)?;
            if list_speakers {
                let info = ModelInfo::read(&model)?;
                if info.speakers.is_empty() {
                    println!("0-{}", info.speaker_count - 1);
                } else {
                    for (id, name) in info.speakers {
                        println!("{id}\t{name}");
                    }
                }
            } else {
                #[cfg(feature = "inference")]
                infer(&paths, &model, options)?;
                #[cfg(not(feature = "inference"))]
                anyhow::bail!("voice conversion requires the inference build feature");
            }
        }
        Command::ModelInfo { model } => {
            let info = ModelInfo::read(&paths.model(&model)?)?;
            println!("{}", serde_json::to_string_pretty(&info)?);
        }
        #[cfg(feature = "inference")]
        Command::Train(request) => {
            let (_runtime, cancelled) = spawn_ctrl_c_listener()?;
            nvc::assets::pitch(&paths, model::PitchMethod::Rmvpe, &mut nvc::assets::stderr())?;
            let report = model::nvc2::finetune::run(&paths, request, |line| {
                eprintln!("{line}");
                if cancelled.load(std::sync::atomic::Ordering::Relaxed) {
                    std::ops::ControlFlow::Break(())
                } else {
                    std::ops::ControlFlow::Continue(())
                }
            })?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        #[cfg(feature = "inference")]
        Command::Cover(request) => {
            for path in nvc::cover::run(&paths, &request)? {
                println!("{}", path.display());
            }
        }
        #[cfg(feature = "inference")]
        Command::InstallEmbedder { embedder } => {
            let directory = embedder.install(&paths, |line| {
                eprintln!("{line}");
                std::ops::ControlFlow::Continue(())
            })?;
            println!("{}", directory.display());
        }
        #[cfg(feature = "inference")]
        Command::Separate {
            list_presets,
            input,
            output,
            secondary_output,
            preset,
            device,
            format,
            overwrite,
        } => {
            if list_presets {
                println!("{}", serde_json::to_string_pretty(&separation::PRESETS)?);
            } else {
                nvc::assets::separation(&paths, &preset, &mut nvc::assets::stderr())?;
                let options = separation::Options {
                    preset: &preset,
                    device: separation::device(&device)?,
                    format,
                    secondary_output: secondary_output.as_deref(),
                    overwrite,
                };
                let input = input.ok_or_else(|| anyhow::anyhow!("--input is required"))?;
                let output = output.ok_or_else(|| anyhow::anyhow!("--output is required"))?;
                let stems =
                    separation::separate(&paths.root, &input, &output, options, |progress| {
                        eprintln!(
                            "[{}/{}] separation {}/{}",
                            progress.file_index,
                            progress.file_count,
                            progress.chunks_done,
                            progress.chunks_total
                        );
                        std::ops::ControlFlow::Continue(())
                    })?;
                println!("{}", serde_json::to_string_pretty(&stems)?);
            }
        }
    }
    Ok(())
}

#[cfg(feature = "inference")]
fn infer(paths: &Paths, model: &std::path::Path, args: InferOptions) -> Result<()> {
    use anyhow::Context;

    let input = paths.root.join(
        args.input
            .context("--input is required unless --list-speakers is used")?,
    );
    let output = paths.root.join(
        args.output
            .context("--output is required unless --list-speakers is used")?,
    );
    let settings = model::ConversionSettings {
        pitch: args.pitch,
        f0_method: args.f0_method,
        index_rate: args.index_rate,
        protect: args.protect,
        resample_sr: args.resample_sr,
        precision: args.precision,
        nvc2_steps: args.nvc2_steps,
        nvc2_ode_method: args.nvc2_ode_method,
        nvc2_cfg: args.nvc2_cfg,
    };
    settings.validate()?;
    let info = ModelInfo::read(model)?;
    let speaker = info.speaker(args.speaker_id)?;
    nvc::assets::voice(paths, model, args.f0_method, &mut nvc::assets::stderr())?;
    let jobs = audio::conversion_jobs(input, output, args.format, args.recursive)?;
    let mut targets = std::collections::HashSet::new();
    for (_, path, _) in &jobs {
        ensure!(
            targets.insert(path),
            "multiple inputs would write to {}",
            path.display()
        );
        ensure!(
            args.overwrite || !path.exists(),
            "Output already exists; use --overwrite: {}",
            path.display()
        );
    }
    let options = model::Nvc2Options {
        vocoder: args.nvc2_vocoder,
        ref_pretrain: args.nvc2_ref_pretrain,
    };
    let engine = model::Nvc2Engine::load(
        paths,
        model,
        Some(speaker),
        settings,
        model::weights::device(&args.device)?,
        &options,
    )?;
    let mut failed = 0;
    for (source, target, format) in jobs {
        let result = (|| -> Result<()> {
            if let Some(seed) = args.seed {
                tch::manual_seed(seed);
            }
            let rate = engine.rate();
            let samples = audio::read_mono(&source, rate)?;
            let converted = engine.convert(&samples, rate, settings, args.auto_register)?;
            audio::write_audio(
                &target,
                &converted.samples,
                converted.rate,
                format,
                args.overwrite,
            )
        })();
        if let Err(error) = result {
            eprintln!("{}: {error:#}", source.display());
            failed += 1;
        } else {
            println!("{}", target.display());
        }
    }
    ensure!(failed == 0, "{failed} conversion(s) failed");
    Ok(())
}

#[cfg(feature = "inference")]
fn spawn_ctrl_c_listener() -> Result<(
    tokio::runtime::Runtime,
    std::sync::Arc<std::sync::atomic::AtomicBool>,
)> {
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .enable_all()
        .build()?;
    let cancelled = Arc::new(AtomicBool::new(false));
    let signal = Arc::clone(&cancelled);
    runtime.spawn(async move {
        if tokio::signal::ctrl_c().await.is_ok() {
            signal.store(true, Ordering::Relaxed);
        }
    });
    Ok((runtime, cancelled))
}
