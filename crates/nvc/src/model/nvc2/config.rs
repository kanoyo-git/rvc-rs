//! Configuration dataclasses and ODE options for NVC v2.

use anyhow::{Context, Result, bail, ensure};
use clap::ValueEnum;
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(default)]
pub struct AudioConfig {
    pub sr: u32,
    pub analysis_sr: u32,
    pub n_fft: i64,
    pub win_size: i64,
    pub hop_size: i64,
    pub n_mels: i64,
    pub fmin: f64,
    pub fmax: f64,
    pub mel_mean: f64,
    pub mel_std: f64,
    pub mel_mean_128: Vec<f64>,
    pub mel_std_128: Vec<f64>,
    pub crop_frames: i64,
    pub vocoder_type: String,
}

impl Default for AudioConfig {
    fn default() -> Self {
        Self {
            sr: 44_100,
            analysis_sr: 16_000,
            n_fft: 2048,
            win_size: 2048,
            hop_size: 512,
            n_mels: 128,
            fmin: 40.0,
            fmax: 16_000.0,
            mel_mean: -6.0,
            mel_std: 2.5,
            mel_mean_128: Vec::new(),
            mel_std_128: Vec::new(),
            crop_frames: 301,
            vocoder_type: "pc_nsf_hifigan".to_owned(),
        }
    }
}

impl AudioConfig {
    pub fn from_json(value: &Value) -> Result<Self> {
        let mut cfg: Self =
            serde_json::from_value(value.clone()).context("parsing NVC v2 audio_cfg")?;
        if value.get("vocoder_type").is_none() && cfg.fmax > 20_000.0 {
            cfg.vocoder_type = "bigvgan".to_owned();
        }
        ensure!(cfg.sr > 0 && cfg.analysis_sr > 0, "invalid NVC v2 sample rate");
        ensure!(
            cfg.n_fft > 1 && cfg.win_size > 0 && cfg.hop_size > 0 && cfg.n_mels > 0,
            "invalid NVC v2 STFT geometry"
        );
        Ok(cfg)
    }

    pub fn crop_samples(&self) -> i64 {
        self.crop_frames * self.hop_size
    }
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(default)]
pub struct ModelConfig {
    pub encoder_name: String,
    pub encoder_layer: usize,
    pub do_normalize: bool,
    pub use_active_in: bool,
    pub content_norm: String,
    pub active_in_rms_db: f64,
    pub content_in_dim: i64,
    pub bottleneck_dim: i64,
    pub content_dim: i64,
    pub use_bn_bottleneck: bool,
    pub use_harm_comb: bool,
    pub f0_harmonics: i64,
    pub f0_embed_dim: i64,
    pub rms_embed_dim: i64,
    pub model_dim: i64,
    pub num_heads: i64,
    pub convnext_layers: usize,
    pub convnext_kernel: i64,
    pub convnext_mult: i64,
    pub dit_layers: usize,
    pub ffn_hidden: i64,
    pub adaln_bottleneck: i64,
    pub n_mels: i64,
    pub num_speakers: i64,
    pub spk_dropout_prob: f64,
    pub use_spk_norm: bool,
    pub use_cond_film: bool,
    pub use_decoupled_adaln: bool,
    pub use_timbre_xattn: bool,
    pub timbre_tokens: i64,
    pub timbre_xattn_every: usize,
    pub use_timbre_perceiver: bool,
    pub use_baked_timbre_tokens: bool,
    pub grad_checkpoint: bool,
}

impl Default for ModelConfig {
    fn default() -> Self {
        Self {
            encoder_name: "contentvec".to_owned(),
            encoder_layer: 7,
            do_normalize: false,
            use_active_in: false,
            content_norm: "frame_ln".to_owned(),
            active_in_rms_db: -45.0,
            content_in_dim: 768,
            bottleneck_dim: 256,
            content_dim: 512,
            use_bn_bottleneck: true,
            use_harm_comb: true,
            f0_harmonics: 8,
            f0_embed_dim: 128,
            rms_embed_dim: 64,
            model_dim: 512,
            num_heads: 8,
            convnext_layers: 4,
            convnext_kernel: 7,
            convnext_mult: 2,
            dit_layers: 8,
            ffn_hidden: 1024,
            adaln_bottleneck: 256,
            n_mels: 128,
            num_speakers: 56,
            spk_dropout_prob: 0.10,
            use_spk_norm: false,
            use_cond_film: false,
            use_decoupled_adaln: false,
            use_timbre_xattn: false,
            timbre_tokens: 16,
            timbre_xattn_every: 1,
            use_timbre_perceiver: false,
            use_baked_timbre_tokens: false,
            grad_checkpoint: false,
        }
    }
}

impl ModelConfig {
    pub fn has_timbre_xattn(&self) -> bool {
        self.use_timbre_xattn || self.use_timbre_perceiver || self.use_baked_timbre_tokens
    }

    pub fn block_has_xattn(&self, layer_idx: usize) -> bool {
        self.has_timbre_xattn() && layer_idx.is_multiple_of(self.timbre_xattn_every.max(1))
    }
    pub fn from_json(value: &Value) -> Result<Self> {
        let mut cfg: Self =
            serde_json::from_value(value.clone()).context("parsing NVC v2 model_cfg")?;
        if value.get("content_norm").is_none() {
            cfg.content_norm = if cfg.use_active_in {
                "active_in".to_owned()
            } else {
                "none".to_owned()
            };
        }
        if value.get("use_bn_bottleneck").is_none() {
            cfg.use_bn_bottleneck = false;
        }
        ensure!(
            cfg.num_heads > 0 && cfg.model_dim % cfg.num_heads == 0,
            "invalid NVC v2 attention heads/dim"
        );
        ensure!(
            cfg.dit_layers > 0 && cfg.dit_layers.is_multiple_of(2),
            "dit_layers must be positive even"
        );
        ensure!(
            !cfg.use_spk_norm,
            "experimental use_spk_norm checkpoints are not supported"
        );
        Ok(cfg)
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Deserialize, Serialize, ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum SpectralMode {
    #[default]
    V2,
    V25,
    V3,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Deserialize, Serialize, ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum OdeSchedule {
    #[default]
    FineEnd,
    CosEarly,
    Linear,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Deserialize, Serialize, ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum OdeMethod {
    #[default]
    Midpoint,
    Euler,
    Heun,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Deserialize, Serialize, ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum CfgMode {
    #[default]
    Std,
    Apg,
}

impl CfgMode {
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "std" => Ok(Self::Std),
            "apg" => Ok(Self::Apg),
            _ => bail!("unknown NVC v2 CFG mode {s:?}"),
        }
    }
}

impl OdeSchedule {
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "fine_end" => Ok(Self::FineEnd),
            "cos_early" => Ok(Self::CosEarly),
            "linear" => Ok(Self::Linear),
            _ => bail!("unknown NVC v2 ODE schedule {s:?}"),
        }
    }
}

impl OdeMethod {
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "midpoint" => Ok(Self::Midpoint),
            "euler" => Ok(Self::Euler),
            "heun" => Ok(Self::Heun),
            _ => bail!("unknown NVC v2 ODE method {s:?}"),
        }
    }
}
