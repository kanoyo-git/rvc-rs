//! ContentVec L7 extractor, active-frame normalization, 86 Hz grid alignment, and artist retrieval.

use std::path::Path;

use anyhow::{Result, bail, ensure};
use tch::{Device, Kind, Tensor};

use super::config::AudioConfig;
use crate::audio;
use crate::model::hubert;
use crate::model::weights::Weights;

const CONV_KERNEL_STRIDES: [(i64, i64); 7] =
    [(10, 5), (3, 2), (3, 2), (3, 2), (3, 2), (2, 2), (2, 2)];

pub struct ContentExtractor {
    weights: Weights,
    layer: usize,
    do_normalize: bool,
    device: Device,
    kind: Kind,
}

impl ContentExtractor {
    pub fn load(
        model_dir: &Path,
        layer: usize,
        do_normalize: Option<bool>,
        device: Device,
    ) -> Result<Self> {
        let kind = match device {
            Device::Cuda(idx)
                if crate::model::weights::cuda_profile(idx)
                    .is_some_and(|p| p.capability.0 >= 8) =>
            {
                Kind::BFloat16
            }
            _ => Kind::Float,
        };
        Self::load_with_kind(model_dir, layer, do_normalize, device, kind)
    }

    #[cfg(test)]
    pub(super) fn load_fp32(
        model_dir: &Path,
        layer: usize,
        do_normalize: Option<bool>,
        device: Device,
    ) -> Result<Self> {
        Self::load_with_kind(model_dir, layer, do_normalize, device, Kind::Float)
    }

    fn load_with_kind(
        model_dir: &Path,
        layer: usize,
        do_normalize: Option<bool>,
        device: Device,
        kind: Kind,
    ) -> Result<Self> {
        let binary = model_dir.join("pytorch_model.bin");
        let checkpoint = if binary.is_file() {
            binary
        } else {
            model_dir.join("model.safetensors")
        };
        ensure!(
            checkpoint.is_file(),
            "ContentVec checkpoint not found in {}",
            model_dir.display()
        );
        let do_normalize = match do_normalize {
            Some(flag) => flag,
            None => hubert::needs_normalization(model_dir)?,
        };
        let mut weights = hubert::load_weights(&checkpoint)?;
        weights.move_to(device, kind)?;
        weights.prepare_cpu_convolutions(device)?;
        Ok(Self {
            weights,
            layer,
            do_normalize,
            device,
            kind,
        })
    }

    fn masked_wave_norm(&self, wav_16k: &Tensor, valid_samples: &Tensor) -> Result<Tensor> {
        let (b, n) = wav_16k.size2()?;
        let dev = wav_16k.device();
        let idx = Tensor::f_arange(n, (Kind::Int64, dev))?.f_unsqueeze(0)?;
        let sample_mask = idx.f_lt_tensor(&valid_samples.f_to_device(dev)?.f_unsqueeze(1)?)?;
        let x = wav_16k.f_to_kind(Kind::Float)? * sample_mask.f_to_kind(Kind::Float)?;
        if !self.do_normalize {
            return Ok(x);
        }
        let denom = valid_samples
            .f_to_device(dev)?
            .f_clamp_min(1)?
            .f_to_kind(Kind::Float)?
            .f_unsqueeze(1)?;
        let mean = x.f_sum_dim_intlist(&[1_i64][..], true, Kind::Float)? / &denom;
        let var = ((&x - &mean) * sample_mask.f_to_kind(Kind::Float)?)
            .f_square()?
            .f_sum_dim_intlist(&[1_i64][..], true, Kind::Float)?
            / &denom;
        let normed = (&x - &mean) * (var + 1e-5).f_rsqrt()?;
        let zeros = Tensor::f_zeros([b, n], (Kind::Float, dev))?;
        Ok(normed.f_where_self(&sample_mask, &zeros)?)
    }

    /// Extract `[B, T50, 768]` FP32 ContentVec features and `[B, T50]` bool validity mask.
    pub fn forward(
        &self,
        wav_16k: &Tensor,
        valid_samples_16k: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor)> {
        let (b, n) = wav_16k.size2()?;
        let dev = wav_16k.device();
        let (valid_samples, all_full) = match valid_samples_16k {
            None => (Tensor::f_full([b], n.clamp(400, n.max(400)), (Kind::Int64, dev))?, true),
            Some(vs) => {
                let clamped = vs.f_to_device(dev)?.f_to_kind(Kind::Int64)?.f_clamp(400, n)?;
                let full = clamped.f_eq(n)?.f_all()?.f_int64_value(&[])? != 0;
                (clamped, full)
            }
        };
        let x_norm = self.masked_wave_norm(wav_16k, &valid_samples)?;
        if all_full {
            let hidden = hubert::encode(
                &self.weights,
                x_norm.f_unsqueeze(1)?.f_to_kind(self.kind)?,
                self.layer,
                |_, _| Ok(()),
            )?
            .f_to_kind(Kind::Float)?;
            let mask = Tensor::f_ones([b, hidden.size()[1]], (Kind::Bool, dev))?;
            return Ok((hidden, mask));
        }

        let w = &self.weights;
        let mut x = x_norm.f_unsqueeze(1)?.f_to_kind(self.kind)?;
        let mut cur_len = valid_samples;
        for (i, (k, s)) in CONV_KERNEL_STRIDES.into_iter().enumerate() {
            let layer_name = format!("feature_extractor.conv_layers.{i}");
            x = w.conv(&x, &format!("{layer_name}.conv"), s, 0, 1, 1)?;
            cur_len = cur_len
                .f_sub_scalar(k)?
                .f_div_scalar_mode(s, "floor")?
                .f_add_scalar(1)?;
            let t_x = x.size()[2];
            let m = Tensor::f_arange(t_x, (Kind::Int64, dev))?
                .f_unsqueeze(0)?
                .f_lt_tensor(&cur_len.f_unsqueeze(1)?)?
                .f_unsqueeze(1)?;
            let inv = m.f_logical_not()?;
            x = x.f_masked_fill(&inv, 0.0)?;
            if i == 0 {
                let ln_name = format!("{layer_name}.layer_norm");
                let denom = cur_len
                    .f_clamp_min(1)?
                    .f_to_kind(Kind::Float)?
                    .f_view([b, 1, 1])?;
                let x_f = x.f_to_kind(Kind::Float)?;
                let mu = x_f.f_sum_dim_intlist(&[-1_i64][..], true, Kind::Float)? / &denom;
                let ex2 = x_f
                    .f_square()?
                    .f_sum_dim_intlist(&[-1_i64][..], true, Kind::Float)?
                    / &denom;
                let inv_std = ((ex2 - mu.f_square()?).f_clamp_min(0.0)? + 1e-5).f_rsqrt()?;
                let weight = w
                    .get(&format!("{ln_name}.weight"))?
                    .f_to_kind(Kind::Float)?
                    .f_view([1, -1, 1])?;
                let bias = w
                    .get(&format!("{ln_name}.bias"))?
                    .f_to_kind(Kind::Float)?
                    .f_view([1, -1, 1])?;
                let scale = (&inv_std * &weight).f_to_kind(self.kind)?;
                let shift = (&bias - &mu * &inv_std * &weight).f_to_kind(self.kind)?;
                x = (&x * &scale + &shift).f_masked_fill(&inv, 0.0)?;
            }
            x = x.f_gelu("none")?;
        }

        let t50 = x.size()[2];
        let feat_mask = Tensor::f_arange(t50, (Kind::Int64, dev))?
            .f_unsqueeze(0)?
            .f_lt_tensor(&cur_len.f_unsqueeze(1)?)?;
        let feat_inv = feat_mask.f_unsqueeze(-1)?.f_logical_not()?;

        let mut hs = w.norm(&x.f_transpose(1, 2)?, "feature_projection.layer_norm", 1e-5)?;
        hs = w.linear(&hs, "feature_projection.projection")?;
        hs = hs.f_masked_fill(&feat_inv, 0.0)?;

        let pos = w
            .conv(&hs.f_transpose(1, 2)?, "encoder.pos_conv_embed.conv", 1, 64, 1, 16)?
            .f_narrow(2, 0, t50)?
            .f_transpose(1, 2)?
            .f_gelu("none")?;
        hs = w.norm(&(hs + pos), "encoder.layer_norm", 1e-5)?;

        let neg_inf = match self.kind {
            Kind::Half => -65504.0,
            _ => -1.0e9,
        };
        let attn_mask = feat_mask
            .f_logical_not()?
            .f_to_kind(self.kind)?
            .f_view([b, 1, 1, t50])?
            .f_mul_scalar(neg_inf)?;

        for i in 0..self.layer {
            let layer_name = format!("encoder.layers.{i}");
            let prefix = format!("{layer_name}.attention");
            let qkv = w
                .linear(&hs, &format!("{prefix}.qkv_proj"))?
                .f_view([b, t50, 3, 12, 64])?
                .f_permute([2, 0, 3, 1, 4])?;
            let qkv = qkv.f_unbind(0)?;
            let attn = Tensor::f_scaled_dot_product_attention(
                &qkv[0],
                &qkv[1],
                &qkv[2],
                Some(&attn_mask),
                0.0,
                false,
                None,
                false,
            )?
            .f_transpose(1, 2)?
            .f_reshape([b, t50, 768])?;
            let attn = w.linear(&attn, &format!("{prefix}.out_proj"))?;
            hs = w.norm(&(hs + attn), &format!("{layer_name}.layer_norm"), 1e-5)?;
            let hidden = w
                .linear(&hs, &format!("{layer_name}.feed_forward.intermediate_dense"))?
                .f_gelu("none")?;
            let hidden = w.linear(&hidden, &format!("{layer_name}.feed_forward.output_dense"))?;
            hs = w.norm(&(hs + hidden), &format!("{layer_name}.final_layer_norm"), 1e-5)?;
        }

        let out_h = hs.f_to_kind(Kind::Float)?.f_masked_fill(&feat_inv, 0.0)?;
        Ok((out_h, feat_mask))
    }

    pub fn device(&self) -> Device {
        self.device
    }
}

pub fn compute_active_mask(
    wav_16k: &Tensor,
    valid_samples_16k: Option<&Tensor>,
    m50: &Tensor,
    rms_db_thr: f64,
) -> Result<Tensor> {
    let (_b, t50) = m50.size2()?;
    let dev = m50.device();
    let mut padded = wav_16k.f_to_kind(Kind::Float)?;
    let cur_len = padded.size()[1];
    if cur_len < 400 {
        padded = padded.f_constant_pad_nd([0, 400 - cur_len])?;
    }
    if let Some(vs) = valid_samples_16k {
        let s_idx = Tensor::f_arange(padded.size()[1], (Kind::Int64, dev))?.f_unsqueeze(0)?;
        let s_mask = s_idx
            .f_lt_tensor(&vs.f_to_device(dev)?.f_unsqueeze(1)?)?
            .f_to_kind(Kind::Float)?;
        padded = &padded * s_mask;
    }
    let frames = padded.f_unfold(1, 400, 320)?;
    let t_avail = t50.min(frames.size()[1]);
    let seg = frames.f_narrow(1, 0, t_avail)?;
    // 160-4000 Hz voice-band energy (40 Hz/bin -> bins 4..=100) with RMS-normalized Hann window
    // so DC and 60 Hz 808 sub-bass bleed do not falsely open the active gate.
    let hann = Tensor::f_hann_window_periodic(400, true, (Kind::Float, dev))?;
    let w_norm = &hann * hann.f_square()?.f_mean(Kind::Float)?.f_rsqrt()?;
    let spec = (&seg * w_norm).f_fft_rfft(None, -1, "backward")?;
    let bp = spec.f_narrow(-1, 4, 97)?;
    let mean_sq = (bp.f_real()?.f_square()? + bp.f_imag()?.f_square()?)
        .f_sum_dim_intlist(&[-1_i64][..], false, Kind::Float)?
        * (2.0 / (400.0 * 400.0));
    let thr_sq = 10.0_f64.powf(rms_db_thr / 10.0);

    let act_prefix = m50
        .f_narrow(1, 0, t_avail)?
        .f_logical_and(&mean_sq.f_gt(thr_sq)?)?;
    let act_mask = if t_avail == t50 {
        act_prefix
    } else {
        let pad_false = Tensor::f_zeros([m50.size()[0], t50 - t_avail], (Kind::Bool, dev))?;
        Tensor::f_cat(&[act_prefix, pad_false], 1)?
    };
    let enough = act_mask.f_sum_dim_intlist(&[1_i64][..], true, Kind::Int64)?.f_ge(5)?;
    Ok(act_mask.f_logical_and(&enough)?)
}

pub fn normalize_content(
    h50: &Tensor,
    wav_16k: &Tensor,
    valid_samples_16k: Option<&Tensor>,
    m50: &Tensor,
    content_norm: &str,
    rms_db_thr: f64,
) -> Result<(Tensor, Tensor)> {
    let act_mask = compute_active_mask(wav_16k, valid_samples_16k, m50, rms_db_thr)?;
    let h_f = h50.f_to_kind(Kind::Float)?;
    match content_norm {
        "frame_ln" => {
            let d = h_f.size()[2];
            let normed = h_f.f_layer_norm([d], None::<&Tensor>, None::<&Tensor>, 1e-5, true)?;
            let zeros = normed.f_zeros_like()?;
            let out = normed.f_where_self(&act_mask.f_unsqueeze(-1)?, &zeros)?;
            Ok((out, act_mask))
        }
        "active_in" => {
            let (b, _t, d) = h_f.size3()?;
            let out = Tensor::f_zeros([b, h_f.size()[1], d], (Kind::Float, h_f.device()))?;
            for idx in 0..b {
                let m_b = act_mask.f_select(0, idx)?;
                if m_b.f_any()?.f_int64_value(&[])? == 0 {
                    continue;
                }
                let active_idx = m_b.f_nonzero()?.f_squeeze_dim(-1)?;
                let vals = h_f.f_select(0, idx)?.f_index_select(0, &active_idx)?;
                let mu = vals.f_mean_dim(&[0_i64][..], true, Kind::Float)?;
                let std = vals
                    .f_std_dim(&[0_i64][..], false, true)?
                    .f_clamp_min(1e-3)?;
                let normed = (&vals - &mu) / &std;
                let mut row = out.f_select(0, idx)?;
                let _ = row.f_index_copy_(0, &active_idx, &normed)?;
            }
            Ok((out, act_mask))
        }
        "none" => Ok((h_f, m50.shallow_clone())),
        other => bail!("unknown content_norm {other:?}; expected frame_ln, active_in, or none"),
    }
}

pub fn resample_content_to_mel(
    feat_50: &Tensor,
    feat_mask_50: &Tensor,
    target_mel_frames: i64,
    valid_mel_frames: Option<&Tensor>,
) -> Result<(Tensor, Tensor)> {
    let (b, t50, d) = feat_50.size3()?;
    let dev = feat_50.device();
    let Some(vm_raw) = valid_mel_frames else {
        let out = feat_50
            .f_transpose(1, 2)?
            .f_upsample_linear1d([target_mel_frames], false, None)?
            .f_transpose(1, 2)?;
        let mask = Tensor::f_ones([b, target_mel_frames], (Kind::Bool, dev))?;
        return Ok((out, mask));
    };

    let valid_50 = feat_mask_50
        .f_sum_dim_intlist(&[1_i64][..], false, Kind::Int64)?
        .f_clamp(1, t50)?;
    let vm = vm_raw
        .f_to_device(dev)?
        .f_to_kind(Kind::Int64)?
        .f_clamp(1, target_mel_frames)?;
    let t_idx = Tensor::f_arange(target_mel_frames, (Kind::Float, dev))?.f_unsqueeze(0)?;
    let mask = t_idx.f_lt_tensor(&vm.f_to_kind(Kind::Float)?.f_unsqueeze(1)?)?;
    let ratio = valid_50.f_to_kind(Kind::Float)?.f_unsqueeze(1)?
        / vm.f_to_kind(Kind::Float)?.f_unsqueeze(1)?;
    let max_pos = (&valid_50 - 1).f_to_kind(Kind::Float)?.f_unsqueeze(1)?;
    let src_pos = ((&t_idx + 0.5) * &ratio - 0.5)
        .f_clamp_min(0.0)?
        .f_minimum(&max_pos)?;
    let i0 = src_pos.f_to_kind(Kind::Int64)?;
    let i1 = (&i0 + 1).f_minimum(&(&valid_50 - 1).f_unsqueeze(1)?)?;
    let w1 = (&src_pos - i0.f_to_kind(Kind::Float)?)
        .f_to_kind(feat_50.kind())?
        .f_unsqueeze(-1)?;
    let b_idx = Tensor::f_arange(b, (Kind::Int64, dev))?.f_unsqueeze(1)?;
    let flat_feats = feat_50.f_reshape([b * t50, d])?;
    let idx0 = (&b_idx * t50 + &i0).f_view([-1])?;
    let idx1 = (&b_idx * t50 + &i1).f_view([-1])?;
    let f0 = flat_feats
        .f_index_select(0, &idx0)?
        .f_view([b, target_mel_frames, d])?;
    let f1 = flat_feats
        .f_index_select(0, &idx1)?
        .f_view([b, target_mel_frames, d])?;
    let out = (&f0 * (1.0 - &w1) + &f1 * &w1) * mask.f_unsqueeze(-1)?.f_to_kind(feat_50.kind())?;
    Ok((out, mask))
}

/// Top-8 inverse-distance cosine retrieval strictly on active frames.
pub struct ArtistIndex {
    values: Tensor,
    keys_t: Tensor,
}

impl ArtistIndex {
    pub fn from_tensor(features: &Tensor, dim: i64, device: Device) -> Result<Self> {
        let size = features.size();
        ensure!(
            size.len() == 2 && size[1] == dim && size[0] >= 8,
            "Invalid artist_index dimensions: {:?}",
            size
        );
        ensure!(
            features.is_floating_point()
                && features.f_isfinite()?.f_all()?.f_int64_value(&[])? != 0,
            "Expected finite artist_index features"
        );
        let dtype = match device {
            Device::Cuda(_) => Kind::Half,
            _ => Kind::Float,
        };
        let values = features.f_to_device(device)?.f_to_kind(dtype)?;
        let vals_f = values.f_to_kind(Kind::Float)?;
        let norm = vals_f
            .f_square()?
            .f_sum_dim_intlist(&[1_i64][..], true, Kind::Float)?
            .f_sqrt()?
            .f_clamp_min(1e-12)?;
        let keys_t = (vals_f / norm)
            .f_to_kind(dtype)?
            .f_transpose(0, 1)?
            .f_contiguous()?;
        Ok(Self { values, keys_t })
    }

    pub fn build_from_wav_44(
        wav_44: &[f32],
        extractor: &ContentExtractor,
        cfg: &AudioConfig,
        rms_db_thr: f64,
        content_norm: &str,
        device: Device,
    ) -> Result<Tensor> {
        let win_samples_44 = 6 * cfg.sr as usize;
        let n_wins = wav_44.len() / win_samples_44;
        ensure!(
            n_wins >= 1,
            "Need at least 6 training seconds to build artist_index"
        );
        let trimmed = &wav_44[..n_wins * win_samples_44];
        let wav_16 = audio::resample(trimmed, cfg.sr, cfg.analysis_sr);
        let win_16 = 6 * cfg.analysis_sr as usize;
        let n_16 = wav_16.len() / win_16;
        let windows = Tensor::f_from_slice(&wav_16[..n_16 * win_16])?.f_view([n_16 as i64, win_16 as i64])?;
        let mut rows = Vec::new();
        for batch in windows.f_split(8, 0)? {
            let wb = batch.f_to_device(device)?;
            let (h50, m50) = extractor.forward(&wb, None)?;
            let (h_in, act50) = normalize_content(&h50, &wb, None, &m50, content_norm, rms_db_thr)?;
            let active_flat = act50.f_reshape([-1])?;
            if active_flat.f_any()?.f_int64_value(&[])? != 0 {
                let d = h_in.size()[2];
                let idx = active_flat.f_nonzero()?.f_squeeze_dim(-1)?;
                let selected = h_in
                    .f_reshape([-1, d])?
                    .f_index_select(0, &idx)?
                    .f_to_kind(Kind::Half)?
                    .f_to_device(Device::Cpu)?;
                rows.push(selected);
            }
        }
        ensure!(!rows.is_empty(), "artist_index found zero active frames in training audio");
        Ok(Tensor::f_cat(&rows, 0)?)
    }

    pub fn mix(
        &self,
        features: &Tensor,
        rate: f64,
        act_mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        self.mix_with(features, rate, act_mask, None, 0.0, 0.0, 0.0)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mix_with(
        &self,
        features: &Tensor,
        rate: f64,
        act_mask: Option<&Tensor>,
        vuv_mask: Option<&Tensor>,
        protect: f64,
        ood_sim_lo: f64,
        ood_sim_hi: f64,
    ) -> Result<Tensor> {
        ensure!((0.0..=1.0).contains(&rate), "Retrieval rate must be in [0, 1]");
        ensure!((0.0..=1.0).contains(&protect), "Protect must be in [0, 1]");
        if rate == 0.0 {
            return Ok(features.shallow_clone());
        }
        let shape = features.size();
        let spatial = &shape[..shape.len() - 1];
        let flat_feat = features.f_flatten(0, 1)?;
        let n_rows = flat_feat.size()[0];
        let mut chunks = Vec::new();
        let mut top1_chunks = Vec::new();
        let key_kind = self.keys_t.kind();
        let mut start = 0;
        while start < n_rows {
            let take = (n_rows - start).min(256);
            let batch = flat_feat.f_narrow(0, start, take)?.f_to_kind(Kind::Float)?;
            let norm = batch
                .f_square()?
                .f_sum_dim_intlist(&[1_i64][..], true, Kind::Float)?
                .f_sqrt()?
                .f_clamp_min(1e-12)?;
            let q = (batch / norm).f_to_kind(key_kind)?;
            let scores = q.f_matmul(&self.keys_t)?;
            let (sim, ids) = scores.f_topk(8, 1, true, true)?;
            top1_chunks.push(sim.f_select(1, 0)?.f_to_kind(Kind::Float)?);
            let dist = sim
                .f_to_kind(Kind::Float)?
                .f_neg()?
                .f_add_scalar(1.0001)?
                .f_clamp_min(1e-4)?;
            let w_raw = dist.f_pow_tensor_scalar(-2.0)?;
            let w_sum = w_raw.f_sum_dim_intlist(&[1_i64][..], true, Kind::Float)?;
            let weight = (w_raw / w_sum).f_unsqueeze(-1)?;
            let fetched = self
                .values
                .f_index_select(0, &ids.f_reshape([-1])?)?
                .f_view([take, 8, -1])?;
            let blended = (fetched.f_to_kind(Kind::Float)? * weight).f_sum_dim_intlist(
                &[1_i64][..],
                false,
                Kind::Float,
            )?;
            chunks.push(blended);
            start += take;
        }
        let retrieved = Tensor::f_cat(&chunks, 0)?
            .f_reshape(&shape)?
            .f_to_kind(Kind::Float)?;
        let dev = features.device();
        let mut eff_rate = Tensor::f_full(spatial, rate, (Kind::Float, dev))?;
        if let Some(vuv) = vuv_mask
            && protect > 0.0
        {
            let vp = vuv.f_to_device(dev)?.f_to_kind(Kind::Float)?.f_clamp(0.0, 1.0)?;
            let gate = &vp + (1.0 - &vp) * (1.0 - protect);
            eff_rate = &eff_rate * gate;
        }
        if ood_sim_hi > ood_sim_lo {
            let top1_sim = Tensor::f_cat(&top1_chunks, 0)?.f_reshape(spatial)?;
            let sim_gate = ((top1_sim - ood_sim_lo) / (ood_sim_hi - ood_sim_lo)).f_clamp(0.0, 1.0)?;
            eff_rate = &eff_rate * sim_gate;
        }
        let mixed = features
            .f_to_kind(Kind::Float)?
            .f_lerp_tensor(&retrieved, &eff_rate.f_unsqueeze(-1)?)?
            .f_to_kind(features.kind())?;
        if let Some(mask) = act_mask {
            Ok(mixed.f_where_self(&mask.f_unsqueeze(-1)?, features)?)
        } else {
            Ok(mixed)
        }
    }
}
