//! Continuous invariance bottleneck (768 -> 256 -> 512) with eval MaskedBatchNorm1d.

use anyhow::Result;
use tch::{Device, Kind, Tensor};

use super::config::ModelConfig;
use crate::model::weights::Weights;

pub fn rms_norm(x: &Tensor, weight: &Tensor, eps: f64) -> Result<Tensor> {
    let kind = x.kind();
    let x_f = x.f_to_kind(Kind::Float)?;
    let rms = (x_f
        .f_square()?
        .f_mean_dim(&[-1_i64][..], true, Kind::Float)?
        + eps)
        .f_rsqrt()?;
    let normed = (&x_f * &rms).f_to_kind(kind)?;
    Ok(normed * weight.f_to_device(x.device())?.f_to_kind(kind)?)
}

pub struct InvBottleneck {
    weights: Weights,
    bn_eps: f64,
    use_bn: bool,
}

impl InvBottleneck {
    pub fn from_weights(mut weights: Weights, cfg: &ModelConfig, device: Device) -> Result<Self> {
        weights.move_to(device, Kind::Float)?;
        let use_bn = cfg.use_bn_bottleneck && weights.contains("bn_pre.running_mean");
        Ok(Self {
            weights,
            bn_eps: 1e-4,
            use_bn,
        })
    }

    /// Returns `(c50 [B, T, 512], rep [B, T, 256], z [B, T, 256])` in eval mode.
    pub fn forward(&self, h: &Tensor, act_mask: Option<&Tensor>) -> Result<(Tensor, Tensor, Tensor)> {
        let h_f = h.f_to_kind(Kind::Float)?;
        let x0 = self.weights.linear(&h_f, "proj_in.0")?;
        let x1 = rms_norm(&x0, self.weights.get("proj_in.1.weight")?, 1e-6)?;
        let raw = self.weights.linear(&x1.f_silu()?, "proj_in.3")?;

        let mut rep = if self.use_bn {
            let mu = self.weights.get("bn_pre.running_mean")?;
            let var = self.weights.get("bn_pre.running_var")?;
            (&raw - mu) * (var + self.bn_eps).f_rsqrt()?
        } else {
            raw
        };
        let norm = rep
            .f_square()?
            .f_sum_dim_intlist(&[-1_i64][..], true, Kind::Float)?
            .f_sqrt()?
            .f_clamp_min(1e-12)?;
        let mut z = &rep / &norm;
        let mut c50 = self.weights.linear(&z, "proj_out")?;
        if let Some(mask) = act_mask {
            let m = mask.f_unsqueeze(-1)?.f_to_kind(Kind::Float)?;
            rep = &rep * &m;
            z = &z * &m;
            c50 = &c50 * &m;
        }
        Ok((c50, rep, z))
    }
}
