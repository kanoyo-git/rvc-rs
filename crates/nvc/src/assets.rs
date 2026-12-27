//! Weights fetched on first use.
//!
//! Studio, the CLI and the Colab notebook start without model files. Before a task loads a
//! model, it asks this module for the files it needs: a missing file is downloaded from its
//! known source with progress (`Downloading <file> · <percent>% · <done> / <total> MiB`),
//! checked against its SHA-256 and moved into place. Files the user already has are never
//! touched.

use std::fs::{self, File};
use std::io;
use std::ops::ControlFlow;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use sha2::{Digest, Sha256};
use tempfile::NamedTempFile;

use crate::catalog::{ModelInfo, Paths};
use crate::model::PitchMethod;
use crate::separation;

struct Remote {
    url: &'static str,
    size: u64,
    sha256: &'static str,
}

const RMVPE: Remote = Remote {
    url: "https://huggingface.co/Politrees/RVC_resources/resolve/main/predictors/rmvpe.pt",
    size: 181184272,
    sha256: "6d62215f4306e3ca278246188607209f09af3dc77ed4232efdd069798c4ec193",
};
/// FCPE ships inside the torchfcpe 0.0.4 wheel (MIT) on PyPI; the checkpoint is taken out of it.
const FCPE_WHEEL: Remote = Remote {
    url: "https://files.pythonhosted.org/packages/15/98/66da447498a2835b01cb3ae851e1333035a9fbf228e5c6f3e3c4351c06b6/torchfcpe-0.0.4-py3-none-any.whl",
    size: 40222012,
    sha256: "f042c463d850d76c6f4899a0b84f0b694bb560adf05f4de951097a756d17472d",
};
const FCPE_MEMBER: &str = "torchfcpe/assets/fcpe_c_v001.pt";
const FCPE_SHA256: &str = "b9aeaeb673436eeda50ceafd632aa681aa63417e52eae4207503d180c9b10015";
const FCPE_PATH: &str = "assets/fcpe/fcpe_c_v001.pt";

const NVC2_VOCODER_CONFIG: Remote = Remote {
    url: "https://github.com/kanoyo-git/rvc-rs/releases/download/resources/pc_nsf_hifigan_2025_config.json",
    size: 607,
    sha256: "983bb78f45f6790e573033bfab46163743e0182d564fc5eca6938743cca6a2ea",
};
const NVC2_VOCODER_MODEL: Remote = Remote {
    url: "https://github.com/kanoyo-git/rvc-rs/releases/download/resources/pc_nsf_hifigan_2025_model.ckpt",
    size: 56_663_267,
    sha256: "d6dd28909d2a1a2dcf74b3e3aa0b82b48695b87979fdf41561940aeecd85c67f",
};
const NVC2_PRETRAINS: &[(&str, Remote)] = &[
    (
        "nvc_v3.pt",
        Remote {
            url: "https://github.com/kanoyo-git/rvc-rs/releases/download/resources/nvc_v3.pt",
            size: 209_543_566,
            sha256: "5c9c2eaa57e0adb9b428a459a642701d01833c0b9686d3c83063230b23ea001e",
        },
    ),
    (
        "nvc_v2.pt",
        Remote {
            url: "https://huggingface.co/kanoyo/NVC-Pretrained/resolve/main/nvc_v2.pt",
            size: 149_036_179,
            sha256: "84c5396fd996a333eaa36729e4685be2d4b66df7af53fe60de6fe6ee2ec21880",
        },
    ),
    (
        "nvc_v2_5.pt",
        Remote {
            url: "https://huggingface.co/kanoyo/NVC-Pretrained/resolve/main/nvc_v2_5.pt",
            size: 149_036_243,
            sha256: "e04e21899354ac19aba137327ffd5e2869fa4966ef5b4cdefe10a803e813fb31",
        },
    ),
];

/// Separation checkpoints by file name.
const SEPARATION: &[(&str, Remote)] = &[
    (
        "dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt",
        Remote {
            url: "https://github.com/kanoyo-git/rvc-rs/releases/download/resources/dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt",
            size: 456706759,
            sha256: "4fcbfc9d419abfd1f07a24f920d83f80d51727ca3cde3e9d84c99398418d35f3",
        },
    ),
    (
        "dereverb_mel_band_roformer_less_aggressive_anvuew_sdr_18.8050.ckpt",
        Remote {
            url: "https://github.com/kanoyo-git/rvc-rs/releases/download/resources/dereverb_mel_band_roformer_less_aggressive_anvuew_sdr_18.8050.ckpt",
            size: 456754215,
            sha256: "9399701da33d179e328a436e882fe2c79ae2f118a3d49603dbc7210bfeb428ea",
        },
    ),
    (
        "model_bs_roformer_ep_317_sdr_12.9755.ckpt",
        Remote {
            url: "https://github.com/kanoyo-git/rvc-rs/releases/download/resources/model_bs_roformer_ep_317_sdr_12.9755.ckpt",
            size: 319821424,
            sha256: "4deed31719b7b92195530a9d0e86ea1c8d5c4aa9f0e2dd967c1f05419ebf96d5",
        },
    ),
    (
        "model_bs_roformer_ep_368_sdr_12.9628.ckpt",
        Remote {
            url: "https://github.com/kanoyo-git/rvc-rs/releases/download/resources/model_bs_roformer_ep_368_sdr_12.9628.ckpt",
            size: 319821424,
            sha256: "97c9e1011924ff647d147b474638c161b80586fd5b9e83fab59cbbb70014bf62",
        },
    ),
    (
        "model_mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt",
        Remote {
            url: "https://github.com/kanoyo-git/rvc-rs/releases/download/resources/model_mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt",
            size: 456715871,
            sha256: "6603c56e16e85f0eab78d471e43341b789ddc654230b9bcc81a25a8d1457a8c1",
        },
    ),
    (
        "bs_roformer_ft1_anvuew_sdr_12.55.ckpt",
        Remote {
            url: "https://huggingface.co/anvuew/BS-RoFormer/resolve/main/bs_roformer_ft1_anvuew_sdr_12.55.ckpt",
            size: 204493312,
            sha256: "60347271e8493fdff28ef558c3b2297afb869a1f4462594ed548038264bec395",
        },
    ),
    (
        "karaoke_bs_roformer_anvuew.ckpt",
        Remote {
            url: "https://huggingface.co/anvuew/karaoke_bs_roformer/resolve/main/karaoke_bs_roformer_anvuew.ckpt",
            size: 204486925,
            sha256: "206d04757cb5f75ca3b55f8a0a48f5c26aa2351d4ff3c7adbfc9affa30ea3ae4",
        },
    ),
    (
        "dereverb_bs_roformer_anvuew_sdr_22.5050.ckpt",
        Remote {
            url: "https://huggingface.co/anvuew/dereverb_bs_roformer/resolve/main/dereverb_bs_roformer_anvuew_sdr_22.5050.ckpt",
            size: 204496717,
            sha256: "b4dfa4c4aa251c0afc303e5d512d904a1c2255e51d8d0dbfbddb18d740563d42",
        },
    ),
];

/// Separation configs that are not shipped with the project.
const SEPARATION_CONFIGS: &[&str] = &[
    "config_mel_band_roformer_karaoke.yaml",
    "dereverb_mel_band_roformer_anvuew.yaml",
    "model_bs_roformer_ep_317_sdr_12.9755.yaml",
    "model_bs_roformer_ep_368_sdr_12.9628.yaml",
];

/// A file a task needs and does not have yet, for the download prompt.
#[derive(serde::Serialize)]
pub struct Missing {
    pub name: String,
    /// Bytes to download, when known.
    pub size: Option<u64>,
    /// No public source: the user has to place it.
    pub manual: bool,
}

impl Missing {
    fn remote(name: &str, remote: &Remote) -> Self {
        Self {
            name: name.to_owned(),
            size: Some(remote.size),
            manual: false,
        }
    }
}

/// What a task needs, as Studio describes it before starting the task.
#[derive(serde::Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Need {
    /// A voice model's embedder and pitch weights.
    Voice {
        model: std::path::PathBuf,
        f0_method: PitchMethod,
    },
    Pitch {
        method: PitchMethod,
    },
    Embedder {
        embedder: crate::catalog::Embedder,
    },
    Separation {
        preset: String,
    },
}

/// Sizes of embedders whose files are known.
fn embedder_size(embedder: crate::catalog::Embedder) -> Option<u64> {
    use crate::catalog::Embedder;
    match embedder {
        Embedder::HubertBase => Some(189_206_711),
        Embedder::Mhubert147 => Some(377_510_584),
        _ => None,
    }
}

fn plan_pitch(paths: &Paths, method: PitchMethod, out: &mut Vec<Missing>) {
    if method.available(paths) {
        return;
    }
    match method {
        PitchMethod::Rmvpe => out.push(Missing::remote("rmvpe.pt", &RMVPE)),
        PitchMethod::Fcpe => out.push(Missing::remote("fcpe_c_v001.pt", &FCPE_WHEEL)),
        PitchMethod::Rmcpe => {
            plan_pitch(paths, PitchMethod::Rmvpe, out);
            plan_pitch(paths, PitchMethod::Fcpe, out);
        }
    }
}

fn plan_embedder(paths: &Paths, embedder: crate::catalog::Embedder, out: &mut Vec<Missing>) {
    if !embedder.available(paths) {
        out.push(Missing {
            name: embedder.name().to_owned(),
            size: embedder_size(embedder),
            manual: false,
        });
    }
}

fn plan_vocoder(paths: &Paths, out: &mut Vec<Missing>) {
    if paths.resolve_nvc2_vocoder(None).is_ok() {
        return;
    }
    out.push(Missing::remote("pc_nsf_hifigan_2025/config.json", &NVC2_VOCODER_CONFIG));
    out.push(Missing::remote("pc_nsf_hifigan_2025/model.ckpt", &NVC2_VOCODER_MODEL));
}

fn plan_separation(paths: &Paths, preset: &str, out: &mut Vec<Missing>) -> Result<()> {
    let preset = separation::PRESETS
        .iter()
        .find(|item| item.id == preset || item.label == preset)
        .with_context(|| format!("unknown separation preset {preset}"))?;
    let directory = separation::weights_directory(&paths.root);
    if !directory.join(preset.checkpoint).is_file() {
        out.push(
            match SEPARATION
                .iter()
                .find(|(name, _)| *name == preset.checkpoint)
            {
                Some((name, remote)) => Missing::remote(name, remote),
                None => Missing {
                    name: preset.checkpoint.into(),
                    size: None,
                    manual: true,
                },
            },
        );
    }
    if !directory.join(preset.config).is_file() {
        out.push(Missing {
            name: preset.config.into(),
            size: None,
            manual: !SEPARATION_CONFIGS.contains(&preset.config),
        });
    }
    Ok(())
}

/// Files the given needs lack. Unknown custom files are left to the task to report.
pub fn missing(paths: &Paths, needs: &[Need]) -> Result<Vec<Missing>> {
    let mut out = Vec::new();
    for need in needs {
        match need {
            Need::Voice { model, f0_method } => {
                let info = ModelInfo::read(model)?;
                plan_embedder(paths, info.embedder, &mut out);
                plan_pitch(paths, PitchMethod::Rmvpe, &mut out);
                if matches!(f0_method, PitchMethod::Fcpe | PitchMethod::Rmcpe) {
                    plan_pitch(paths, *f0_method, &mut out);
                }
                plan_vocoder(paths, &mut out);
            }
            Need::Pitch { method } => plan_pitch(paths, *method, &mut out),
            Need::Embedder { embedder } => plan_embedder(paths, *embedder, &mut out),
            Need::Separation { preset } => plan_separation(paths, preset, &mut out)?,
        }
    }
    let mut seen = std::collections::HashSet::new();
    out.retain(|item| seen.insert(item.name.clone()));
    Ok(out)
}

/// Download everything `needs` lacks.
pub fn fetch_all(
    paths: &Paths,
    needs: &[Need],
    report: &mut impl FnMut(&str) -> ControlFlow<()>,
) -> Result<()> {
    for need in needs {
        match need {
            Need::Voice { model, f0_method } => voice(paths, model, *f0_method, report)?,
            Need::Pitch { method } => pitch(paths, *method, report)?,
            Need::Embedder { embedder } => {
                embedder.install(paths, &mut *report)?;
            }
            Need::Separation { preset } => separation(paths, preset, report)?,
        }
    }
    Ok(())
}

fn label(path: &Path) -> String {
    path.file_name()
        .map_or_else(String::new, |name| name.to_string_lossy().into_owned())
}

/// Download `remote` into a temporary file next to `directory` and check its digest.
fn download(
    directory: &Path,
    name: &str,
    remote: &Remote,
    report: &mut impl FnMut(&str) -> ControlFlow<()>,
) -> Result<NamedTempFile> {
    fs::create_dir_all(directory)?;
    let partial = NamedTempFile::new_in(directory)?;
    crate::download::download(remote.url, partial.path(), name, Some(remote.size), report)?;
    ensure!(
        report(&format!("Checking {name}")).is_continue(),
        "download cancelled"
    );
    let mut hasher = Sha256::new();
    io::copy(&mut File::open(partial.path())?, &mut hasher)?;
    let digest = format!("{:x}", hasher.finalize());
    ensure!(
        digest == remote.sha256,
        "{name} arrived damaged (SHA-256 mismatch), run the task again to retry"
    );
    Ok(partial)
}

fn fetch(
    path: &Path,
    remote: &Remote,
    report: &mut impl FnMut(&str) -> ControlFlow<()>,
) -> Result<()> {
    if path.is_file() {
        return Ok(());
    }
    let directory = path.parent().context("model path has no folder")?;
    let partial = download(directory, &label(path), remote, report)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(partial.path(), fs::Permissions::from_mode(0o644))?;
    }
    match partial.persist_noclobber(path) {
        Ok(_) => Ok(()),
        // Another task finished the same file first.
        Err(_) if path.is_file() => Ok(()),
        Err(error) => Err(error.error).with_context(|| format!("installing {}", path.display())),
    }
}

/// Weights of a pitch method.
pub fn pitch(
    paths: &Paths,
    method: PitchMethod,
    report: &mut impl FnMut(&str) -> ControlFlow<()>,
) -> Result<()> {
    if method.available(paths) {
        return Ok(());
    }
    match method {
        PitchMethod::Rmvpe => fetch(&paths.rmvpe.join("rmvpe.pt"), &RMVPE, report),
        PitchMethod::Fcpe => fcpe(paths, report),
        PitchMethod::Rmcpe => {
            pitch(paths, PitchMethod::Rmvpe, report)?;
            pitch(paths, PitchMethod::Fcpe, report)
        }
    }
}

/// `fcpe_c_v001.pt`, unpacked from the torchfcpe wheel and checked.
fn fcpe(paths: &Paths, report: &mut impl FnMut(&str) -> ControlFlow<()>) -> Result<()> {
    let target = paths.root.join(FCPE_PATH);
    if target.is_file() {
        return Ok(());
    }
    let directory = target.parent().context("FCPE path has no folder")?;
    let wheel = download(directory, "torchfcpe-0.0.4.whl", &FCPE_WHEEL, report)?;
    let mut archive =
        zip::ZipArchive::new(File::open(wheel.path())?).context("opening the torchfcpe wheel")?;
    let mut member = archive
        .by_name(FCPE_MEMBER)
        .context("the torchfcpe wheel has no fcpe_c_v001.pt")?;
    let partial = NamedTempFile::new_in(directory)?;
    let mut hasher = Sha256::new();
    {
        let mut output = io::BufWriter::new(File::create(partial.path())?);
        let mut buffer = vec![0; 1 << 20];
        loop {
            let read = io::Read::read(&mut member, &mut buffer)?;
            if read == 0 {
                break;
            }
            hasher.update(&buffer[..read]);
            io::Write::write_all(&mut output, &buffer[..read])?;
        }
        io::Write::flush(&mut output)?;
    }
    ensure!(
        format!("{:x}", hasher.finalize()) == FCPE_SHA256,
        "fcpe_c_v001.pt from the torchfcpe wheel does not match its checksum"
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(partial.path(), fs::Permissions::from_mode(0o644))?;
    }
    match partial.persist_noclobber(&target) {
        Ok(_) => Ok(()),
        Err(_) if target.is_file() => Ok(()),
        Err(error) => Err(error.error).with_context(|| format!("installing {}", target.display())),
    }
}

/// Everything converting with `model` needs: its content embedder, pitch weights, and 44.1 kHz vocoder.
pub fn voice(
    paths: &Paths,
    model: &Path,
    method: PitchMethod,
    report: &mut impl FnMut(&str) -> ControlFlow<()>,
) -> Result<()> {
    let info = ModelInfo::read(model)?;
    info.embedder.install(paths, &mut *report)?;
    pitch(paths, PitchMethod::Rmvpe, &mut *report)?;
    if matches!(method, PitchMethod::Fcpe | PitchMethod::Rmcpe) {
        pitch(paths, method, &mut *report)?;
    }
    vocoder(paths, report)?;
    Ok(())
}

/// Download the 44.1 kHz PC-NSF-HiFiGAN vocoder for NVC v2/v3 if no vocoder is installed locally.
pub fn vocoder(paths: &Paths, report: &mut impl FnMut(&str) -> ControlFlow<()>) -> Result<()> {
    if paths.resolve_nvc2_vocoder(None).is_ok() {
        return Ok(());
    }
    let directory = paths.vocoders.join("pc_nsf_hifigan_2025");
    fetch(&directory.join("config.json"), &NVC2_VOCODER_CONFIG, report)?;
    fetch(&directory.join("model.ckpt"), &NVC2_VOCODER_MODEL, report)?;
    Ok(())
}

/// Resolve an NVC v2/v3 pretrain path, downloading built-in `NVC V3` / `NVC V2.5` / `NVC V2` pretrains when absent.
pub fn pretrain_if_known(
    paths: &Paths,
    requested: &Path,
    report: &mut impl FnMut(&str) -> ControlFlow<()>,
) -> Result<PathBuf> {
    if requested.is_file() {
        return Ok(requested.to_path_buf());
    }
    let joined = paths.root.join(requested);
    if joined.is_file() {
        return Ok(joined);
    }
    let canonical = match requested.file_name().and_then(|s| s.to_str()) {
        Some("nvc_v3.pt" | "ckpt_100000.pt") => Some("nvc_v3.pt"),
        Some("nvc_v2.pt" | "ckpt_60000.pt") => Some("nvc_v2.pt"),
        Some("nvc_v2_5.pt" | "ckpt_15000.pt") => Some("nvc_v2_5.pt"),
        _ => None,
    };
    if let Some(name) = canonical
        && let Some((_, remote)) = NVC2_PRETRAINS.iter().find(|(k, _)| *k == name)
    {
        let target = paths.root.join("assets/pretrained_nvc2").join(name);
        fetch(&target, remote, report)?;
        return Ok(target);
    }
    Ok(joined)
}

/// Checkpoint and config of a separation preset.
pub fn separation(
    paths: &Paths,
    preset: &str,
    report: &mut impl FnMut(&str) -> ControlFlow<()>,
) -> Result<()> {
    let preset = separation::PRESETS
        .iter()
        .find(|item| item.id == preset || item.label == preset)
        .with_context(|| format!("unknown separation preset {preset}"))?;
    let directory = separation::weights_directory(&paths.root);
    let checkpoint = directory.join(preset.checkpoint);
    if !checkpoint.is_file() {
        let (_, remote) = SEPARATION
            .iter()
            .find(|(name, _)| *name == preset.checkpoint)
            .with_context(|| format!("place {} in {}", preset.checkpoint, directory.display()))?;
        fetch(&checkpoint, remote, report)?;
    }
    let config = directory.join(preset.config);
    if !config.is_file() {
        ensure!(
            SEPARATION_CONFIGS.contains(&preset.config),
            "place {} in {}",
            preset.config,
            directory.display()
        );
        let partial = NamedTempFile::new_in(&directory)?;
        let url = format!(
            "https://github.com/kanoyo-git/rvc-rs/releases/download/resources/{}",
            preset.config
        );
        crate::download::download(&url, partial.path(), preset.config, None, report)?;
        if partial.persist_noclobber(&config).is_err() && !config.is_file() {
            bail!("installing {}", config.display());
        }
    }
    Ok(())
}

/// Progress for the command line: one line per change of the whole percent.
pub fn stderr() -> impl FnMut(&str) -> ControlFlow<()> {
    let mut last = String::new();
    move |line: &str| {
        let shown = line.split(" · ").take(2).collect::<Vec<_>>().join(" · ");
        if shown != last {
            eprintln!("{line}");
            last = shown;
        }
        ControlFlow::Continue(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plan_vocoder_detects_missing_and_present_files() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let paths = Paths::new(dir.path())?;

        let mut planned = Vec::new();
        plan_vocoder(&paths, &mut planned);
        assert_eq!(planned.len(), 2);
        assert_eq!(planned[0].name, "pc_nsf_hifigan_2025/config.json");
        assert_eq!(planned[1].name, "pc_nsf_hifigan_2025/model.ckpt");

        let vdir = paths.vocoders.join("pc_nsf_hifigan_2025");
        fs::create_dir_all(&vdir)?;
        fs::write(vdir.join("config.json"), b"{}")?;
        fs::write(vdir.join("model.ckpt"), b"weights")?;

        let mut after = Vec::new();
        plan_vocoder(&paths, &mut after);
        assert!(after.is_empty());
        assert!(vocoder(&paths, &mut |_| ControlFlow::Continue(())).is_ok());
        Ok(())
    }

    #[test]
    fn pretrain_if_known_resolves_local_pretrains_and_aliases() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let paths = Paths::new(dir.path())?;
        let pre_dir = paths.root.join("assets/pretrained_nvc2");
        fs::create_dir_all(&pre_dir)?;
        let v3 = pre_dir.join("nvc_v3.pt");
        let v2 = pre_dir.join("nvc_v2.pt");
        let v25 = pre_dir.join("nvc_v2_5.pt");
        fs::write(&v3, b"v3")?;
        fs::write(&v2, b"v2")?;
        fs::write(&v25, b"v25")?;

        let mut noop = |_: &str| ControlFlow::Continue(());
        assert_eq!(
            pretrain_if_known(&paths, Path::new("assets/pretrained_nvc2/nvc_v3.pt"), &mut noop)?,
            v3
        );
        assert_eq!(pretrain_if_known(&paths, Path::new("ckpt_100000.pt"), &mut noop)?, v3);
        assert_eq!(
            pretrain_if_known(&paths, Path::new("assets/pretrained_nvc2/nvc_v2.pt"), &mut noop)?,
            v2
        );
        assert_eq!(pretrain_if_known(&paths, Path::new("ckpt_60000.pt"), &mut noop)?, v2);
        assert_eq!(pretrain_if_known(&paths, Path::new("ckpt_15000.pt"), &mut noop)?, v25);

        let custom = Path::new("assets/pretrained_nvc2/custom_missing.pt");
        assert_eq!(
            pretrain_if_known(&paths, custom, &mut noop)?,
            paths.root.join(custom)
        );
        Ok(())
    }
}
