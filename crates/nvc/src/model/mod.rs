mod ema;
mod fcpe;
mod hubert;
pub mod nvc2;
#[cfg(feature = "onnx")]
pub(crate) mod onnx;
mod optimizer;
mod precision;
mod rmcpe;
mod rmvpe;
pub mod weights;

use anyhow::{Result, ensure};
use clap::ValueEnum;
use serde::{Deserialize, Serialize};

use crate::catalog::Paths;
pub use nvc2::{Nvc2Engine, Nvc2Options};

pub(crate) const FCPE_CHECKPOINT: &str = "assets/fcpe/fcpe_c_v001.pt";

#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize, ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum PitchMethod {
    #[default]
    Rmvpe,
    Fcpe,
    Rmcpe,
}

impl PitchMethod {
    pub(crate) fn available(self, paths: &Paths) -> bool {
        match self {
            Self::Rmvpe => paths.rmvpe.join("rmvpe.pt").is_file(),
            Self::Fcpe => paths.root.join(FCPE_CHECKPOINT).is_file(),
            Self::Rmcpe => Self::Rmvpe.available(paths) && Self::Fcpe.available(paths),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize, ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum Precision {
    #[default]
    Auto,
    Fp32,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(default)]
pub struct ConversionSettings {
    pub pitch: f32,
    pub f0_method: PitchMethod,
    pub index_rate: f32,
    /// Consonant/unvoiced protection factor in `[0, 1]` for retrieval mixing.
    #[serde(default = "default_protect")]
    pub protect: f32,
    pub resample_sr: u32,
    pub precision: Precision,
    /// Number of ODE integration steps for NVC v2 models.
    #[serde(default = "default_nvc2_steps")]
    pub nvc2_steps: u16,
    /// ODE integration solver for NVC v2 models (`midpoint` default or `euler`).
    #[serde(default)]
    pub nvc2_ode_method: nvc2::config::OdeMethod,
    /// Classifier-free guidance scale for NVC v2 models (`None` picks model default).
    #[serde(default)]
    pub nvc2_cfg: Option<f32>,
}

fn default_nvc2_steps() -> u16 {
    12
}

fn default_protect() -> f32 {
    0.8
}

impl Default for ConversionSettings {
    fn default() -> Self {
        Self {
            pitch: 0.0,
            f0_method: PitchMethod::Rmvpe,
            index_rate: 0.75,
            protect: default_protect(),
            resample_sr: 0,
            precision: Precision::Auto,
            nvc2_steps: default_nvc2_steps(),
            nvc2_ode_method: nvc2::config::OdeMethod::default(),
            nvc2_cfg: None,
        }
    }
}

impl ConversionSettings {
    pub fn validate(self) -> Result<()> {
        ensure!(
            (0.0..=1.0).contains(&self.index_rate),
            "--index-rate must be between 0 and 1"
        );
        ensure!(
            (0.0..=1.0).contains(&self.protect),
            "--protect must be between 0 and 1"
        );
        ensure!(
            (1..=64).contains(&self.nvc2_steps),
            "--nvc2-steps must be between 1 and 64"
        );
        ensure!(
            self.nvc2_cfg.is_none_or(|cfg| (0.0..=5.0).contains(&cfg)),
            "--nvc2-cfg must be between 0 and 5"
        );
        ensure!(
            self.resample_sr == 0 || (16_000..=192_000).contains(&self.resample_sr),
            "--resample-sr must be 0 or between 16000 and 192000"
        );
        ensure!(
            (-48.0..=48.0).contains(&self.pitch),
            "pitch must be between -48 and 48 semitones"
        );
        Ok(())
    }
}

pub struct Audio {
    pub samples: Vec<f32>,
    pub rate: u32,
}

#[cfg(test)]
mod tests {
    use super::{ConversionSettings, PitchMethod, Precision};

    #[test]
    fn defaults_and_validation_match_nvc2_bounds() {
        let settings: ConversionSettings = serde_json::from_str("{}").unwrap();
        assert_eq!(settings.f0_method, PitchMethod::Rmvpe);
        assert_eq!(settings.precision, Precision::Auto);
        assert_eq!(settings.nvc2_steps, 12);
        assert!((settings.protect - 0.8).abs() < 1e-6);
        assert!(settings.validate().is_ok());

        let invalid_protect = ConversionSettings {
            protect: 1.5,
            ..settings
        };
        assert!(invalid_protect.validate().is_err());

        let invalid_steps = ConversionSettings {
            nvc2_steps: 0,
            ..settings
        };
        assert!(invalid_steps.validate().is_err());

        let invalid_cfg = ConversionSettings {
            nvc2_cfg: Some(6.0),
            ..settings
        };
        assert!(invalid_cfg.validate().is_err());
    }
}
