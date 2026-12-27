use std::collections::BTreeMap;
#[cfg(feature = "inference")]
use std::ffi::OsStr;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use serde::Serialize;
use serde_json::Value;

use crate::checkpoint::Checkpoint;

mod embedder;
pub use embedder::Embedder;

#[derive(Clone)]
pub struct Paths {
    pub root: PathBuf,
    pub weights: PathBuf,
    #[cfg(feature = "inference")]
    pub rmvpe: PathBuf,
    #[cfg(feature = "inference")]
    pub vocoders: PathBuf,
}

impl Paths {
    pub fn new(root: &Path) -> Result<Self> {
        let root = std::path::absolute(root)?;
        let directory = |key, default: &str| {
            root.join(
                std::env::var_os(key)
                    .map(PathBuf::from)
                    .unwrap_or_else(|| PathBuf::from(default)),
            )
        };
        Ok(Self {
            weights: directory("weight_root", "assets/weights"),
            #[cfg(feature = "inference")]
            rmvpe: directory("rmvpe_root", "assets/rmvpe"),
            #[cfg(feature = "inference")]
            vocoders: directory("vocoder_root", "assets/vocoders"),
            root,
        })
    }

    pub fn model(&self, requested: &Path) -> Result<PathBuf> {
        let path = self.root.join(requested);
        let path = if path.is_file() {
            path
        } else {
            self.weights.join(requested)
        };
        ensure!(path.is_file(), "Model not found: {}", requested.display());
        ensure!(
            is_model_file(&path),
            "Model must be a .pth or .pt file: {}",
            path.display()
        );
        Ok(path)
    }

    pub fn models(&self) -> Result<Vec<String>> {
        if !self.weights.exists() {
            return Ok(Vec::new());
        }
        let mut found = Vec::new();
        for entry in std::fs::read_dir(&self.weights)? {
            let entry = entry?;
            if entry.path().is_file()
                && is_model_file(&entry.path())
                && let Ok(name) = entry.file_name().into_string()
            {
                found.push(name);
            }
        }
        found.sort();
        Ok(found)
    }

    #[cfg(feature = "inference")]
    pub fn resolve_nvc2_vocoder(&self, requested: Option<&Path>) -> Result<PathBuf> {
        if let Some(req) = requested {
            let path = if req.exists() {
                req.to_path_buf()
            } else {
                self.root.join(req)
            };
            return resolve_vocoder_dir(&path);
        }
        if let Some(env_path) = std::env::var_os("NVC_NVC2_VOCODER")
            .or_else(|| std::env::var_os("RVC_NVC2_VOCODER"))
            .map(PathBuf::from)
            .filter(|p| !p.as_os_str().is_empty())
        {
            let path = if env_path.exists() {
                env_path
            } else {
                self.root.join(env_path)
            };
            return resolve_vocoder_dir(&path);
        }
        for candidate in [
            self.vocoders.join("pc_nsf_hifigan_2025"),
            self.root.join("vocoders/pc_nsf_hifigan_2025"),
            self.vocoders.join("nsf_hifigan_2024"),
            self.root.join("vocoders/nsf_hifigan_2024"),
            self.vocoders.clone(),
            self.root.join("vocoders"),
        ] {
            if candidate.exists()
                && let Ok(dir) = resolve_vocoder_dir(&candidate)
            {
                return Ok(dir);
            }
        }
        bail!(
            "NVC v2 vocoder not found under {} (expected nsf_hifigan_2024 or pc_nsf_hifigan_2025 with config.json and model.ckpt; override with --nvc2-vocoder or NVC_NVC2_VOCODER)",
            self.vocoders.display()
        )
    }
}

#[derive(Debug, Serialize)]
pub struct ModelInfo {
    pub speaker_count: i64,
    pub speakers: BTreeMap<i64, String>,
    pub version: String,
    pub uses_f0: bool,
    pub sample_rate: Option<u32>,
    pub info: Option<String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub embedded_index: bool,
    pub embedder: Embedder,
    #[serde(skip)]
    pub normalize_input: bool,
}

pub(crate) fn is_model_file(path: &Path) -> bool {
    path.extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("pth") || ext.eq_ignore_ascii_case("pt"))
}

#[cfg(feature = "inference")]
fn resolve_vocoder_dir(path: &Path) -> Result<PathBuf> {
    if path.join("config.json").is_file() && path.join("model.ckpt").is_file() {
        return Ok(path.to_path_buf());
    }
    ensure!(path.exists(), "NVC v2 vocoder path does not exist: {}", path.display());
    let matches: Vec<PathBuf> = walkdir::WalkDir::new(path)
        .follow_links(true)
        .max_depth(4)
        .into_iter()
        .filter_map(std::result::Result::ok)
        .filter(|entry| {
            entry.file_type().is_file()
                && entry.file_name() == OsStr::new("config.json")
                && entry.path().with_file_name("model.ckpt").is_file()
        })
        .map(|entry| entry.path().parent().expect("config.json parent").to_path_buf())
        .collect();
    ensure!(
        matches.len() == 1,
        "Expected 1 NVC v2 vocoder config.json + model.ckpt under {}, found {}",
        path.display(),
        matches.len()
    );
    Ok(matches.into_iter().next().unwrap())
}

impl ModelInfo {
    pub fn is_nvc2(&self) -> bool {
        matches!(self.version.as_str(), "nvc2" | "nvc3")
    }

    pub fn read(path: &Path) -> Result<Self> {
        Self::from_checkpoint(&Checkpoint::open(path)?)
    }

    pub fn from_checkpoint(checkpoint: &Checkpoint) -> Result<Self> {
        ensure!(
            checkpoint.has("cfm")
                && checkpoint.has("bottleneck")
                && checkpoint.has("model_cfg")
                && checkpoint.has("audio_cfg"),
            "Unsupported checkpoint: expected an NVC v2 model (missing cfm, bottleneck, model_cfg, or audio_cfg)"
        );
        let model_cfg = checkpoint
            .metadata("model_cfg")?
            .context("NVC v2 checkpoint is missing model_cfg")?;
        let audio_cfg = checkpoint
            .metadata("audio_cfg")?
            .context("NVC v2 checkpoint is missing audio_cfg")?;
        let use_perceiver = model_cfg
            .get("use_timbre_perceiver")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let use_baked = model_cfg
            .get("use_baked_timbre_tokens")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let speaker_count = if use_perceiver {
            ensure!(
                !checkpoint
                    .tensor_shape(Some("cfm"), "null_timbre_tokens")?
                    .is_empty(),
                "NVC v2 perceiver checkpoint is missing cfm.null_timbre_tokens"
            );
            model_cfg
                .get("num_speakers")
                .and_then(integer)
                .unwrap_or(1)
                .max(1)
        } else if use_baked {
            let rows = *checkpoint
                .tensor_shape(Some("cfm"), "baked_timbre_tokens")?
                .first()
                .context("NVC v2 checkpoint is missing cfm.baked_timbre_tokens")?;
            let count = rows - 1;
            ensure!(
                count > 0,
                "NVC v2 model does not contain any baked speaker tokens"
            );
            if let Some(cfg_spk) = model_cfg.get("num_speakers").and_then(integer) {
                ensure!(
                    cfg_spk == count,
                    "NVC v2 baked_timbre_tokens rows ({count}) disagree with model_cfg.num_speakers ({cfg_spk})"
                );
            }
            count
        } else {
            let rows = *checkpoint
                .tensor_shape(Some("cfm"), "spk_emb.weight")?
                .first()
                .context("NVC v2 checkpoint is missing cfm.spk_emb.weight")?;
            let count = rows - 1;
            ensure!(
                count > 0,
                "NVC v2 model does not contain any speaker embeddings"
            );
            if let Some(cfg_spk) = model_cfg.get("num_speakers").and_then(integer) {
                ensure!(
                    cfg_spk == count,
                    "NVC v2 spk_emb rows ({count}) disagree with model_cfg.num_speakers ({cfg_spk})"
                );
            }
            count
        };
        let sample_rate = audio_cfg.get("sr").and_then(sample_rate);
        let embedder = model_cfg
            .get("encoder_name")
            .filter(|v| !v.is_null())
            .cloned()
            .map(serde_json::from_value::<Embedder>)
            .transpose()
            .context("unsupported NVC v2 embedder")?
            .unwrap_or(Embedder::Contentvec);
        let normalize_input = model_cfg
            .get("do_normalize")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let use_decoupled = model_cfg
            .get("use_decoupled_adaln")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let version = if use_perceiver
            || use_baked
            || use_decoupled
            || embedder == Embedder::Mhubert147
        {
            "nvc3"
        } else {
            "nvc2"
        };
        let info = checkpoint.metadata("info")?.as_ref().map(python_string);
        Ok(Self {
            speaker_count,
            speakers: BTreeMap::new(),
            version: version.to_owned(),
            uses_f0: true,
            sample_rate,
            info,
            embedded_index: checkpoint.has("artist_index"),
            embedder,
            normalize_input,
        })
    }

    pub fn speaker(&self, requested: Option<i64>) -> Result<i64> {
        if self.speakers.is_empty() {
            let speaker = requested.unwrap_or(0);
            ensure!(
                (0..self.speaker_count).contains(&speaker),
                "Speaker ID must be between 0 and {} for this model",
                self.speaker_count - 1
            );
            return Ok(speaker);
        }
        let speaker = requested
            .or_else(|| self.speakers.keys().next().copied())
            .context("model has no speakers")?;
        if !self.speakers.contains_key(&speaker) {
            let available = self
                .speakers
                .keys()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(", ");
            bail!(
                "Speaker ID {speaker} is not declared by this multi-speaker model; available IDs: {available}"
            );
        }
        Ok(speaker)
    }
}

fn integer(value: &Value) -> Option<i64> {
    value.as_i64().or_else(|| match value {
        Value::Bool(value) => Some(i64::from(*value)),
        Value::Number(number) => number
            .as_f64()
            .filter(|value| value.abs() < i64::MAX as f64)
            .map(|value| value as i64),
        Value::String(text) => text.trim().parse().ok(),
        _ => None,
    })
}

fn python_string(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        Value::Null => "None".to_owned(),
        Value::Bool(v) => if *v { "True" } else { "False" }.to_owned(),
        _ => value.to_string(),
    }
}

pub fn sample_rate(value: &Value) -> Option<u32> {
    match value.as_str() {
        Some("32k") => Some(32000),
        Some("40k") => Some(40000),
        Some("48k") => Some(48000),
        _ => integer(value).and_then(|value| value.try_into().ok()),
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use serde_json::json;

    use super::{is_model_file, sample_rate};

    #[test]
    fn recognizes_checkpoint_extensions() {
        assert!(is_model_file(Path::new("voice.pt")));
        assert!(is_model_file(Path::new("voice.PTH")));
        assert!(!is_model_file(Path::new("voice.index")));
    }

    #[test]
    fn parses_sample_rates() {
        assert_eq!(sample_rate(&json!("44100")), Some(44100));
        assert_eq!(sample_rate(&json!(44100)), Some(44100));
        assert_eq!(sample_rate(&json!("40k")), Some(40000));
    }
}
