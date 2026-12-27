//! OpenVPI NSF-HiFiGAN (2024) / PC-NSF-HiFiGAN (2025) vocoder and context-trimmed decoder.

use std::fs;
use std::path::Path;

use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use tch::{Device, Kind, Tensor};

use crate::checkpoint::Checkpoint;
use crate::model::weights::{Weights, leaky};

const LRELU_SLOPE: f64 = 0.1;

#[derive(Clone, Debug, Deserialize)]
pub struct VocoderConfig {
    pub resblock: String,
    pub resblock_kernel_sizes: Vec<i64>,
    pub resblock_dilation_sizes: Vec<Vec<i64>>,
    pub upsample_rates: Vec<i64>,
    pub upsample_kernel_sizes: Vec<i64>,
    pub upsample_initial_channel: i64,
    pub sampling_rate: u32,
    pub num_mels: i64,
    pub hop_size: i64,
    #[serde(default)]
    pub mini_nsf: bool,
    #[serde(default)]
    pub noise_sigma: f64,
}

pub struct PcNsfHifiganGenerator {
    pub cfg: VocoderConfig,
    weights: Weights,
    upp: i64,
    source_sr: f64,
    device: Device,
}

impl PcNsfHifiganGenerator {
    pub fn load(vocoder_dir: &Path, device: Device) -> Result<Self> {
        let cfg_text = fs::read_to_string(vocoder_dir.join("config.json"))
            .with_context(|| format!("reading vocoder config in {}", vocoder_dir.display()))?;
        let cfg: VocoderConfig = serde_json::from_str(&cfg_text)?;
        ensure!(
            cfg.upsample_rates.len() == cfg.upsample_kernel_sizes.len()
                && !cfg.upsample_rates.is_empty(),
            "invalid NVC v2 vocoder upsample config"
        );
        ensure!(
            cfg.resblock_kernel_sizes.len() == cfg.resblock_dilation_sizes.len()
                && !cfg.resblock_kernel_sizes.is_empty(),
            "invalid NVC v2 vocoder resblock config"
        );

        let ckpt_path = vocoder_dir.join("model.ckpt");
        let mut ckpt = Checkpoint::open(&ckpt_path)?;
        let mut weights = Weights::new(ckpt.weights(Some("generator"), Device::Cpu)?);
        weights.remove_weight_norm(0)?;
        weights.move_to(device, Kind::Float)?;
        weights.prepare_cpu_convolutions(device)?;

        let (upp, source_sr) = if cfg.mini_nsf {
            let tail: i64 = cfg.upsample_rates.iter().skip(2).product();
            let head: i64 = cfg.upsample_rates.iter().take(2).product();
            (head, f64::from(cfg.sampling_rate) / tail as f64)
        } else {
            (
                cfg.upsample_rates.iter().product(),
                f64::from(cfg.sampling_rate),
            )
        };

        Ok(Self {
            cfg,
            weights,
            upp,
            source_sr,
            device,
        })
    }

    fn fastsinegen(&self, f0: &Tensor, phase_init: f64) -> Result<Tensor> {
        let dev = f0.device();
        let b = f0.size()[0];
        let t = f0.size()[1];
        let n = Tensor::f_arange(self.upp, (Kind::Float, dev))? + 1.0;
        let s0 = f0.f_to_kind(Kind::Float)?.f_unsqueeze(-1)? / self.source_sr;
        let ds0 = if t > 1 {
            (s0.f_narrow(1, 1, t - 1)? - s0.f_narrow(1, 0, t - 1)?)
                .f_constant_pad_nd([0, 0, 0, 1])?
        } else {
            s0.f_zeros_like()?
        };
        let n_slope = (&n * (&n - 1.0)) * (0.5 / self.upp as f64);
        let mut rad = &s0 * &n + &ds0 * &n_slope;
        let last_rad = rad.f_select(-1, self.upp - 1)?.f_unsqueeze(-1)?;
        let rad2 = (last_rad + 0.5).f_fmod(1.0)? - 0.5;
        let rad_acc = rad2.f_cumsum(1, Kind::Float)?.f_fmod(1.0)?;
        if t > 1 {
            let prev = rad_acc
                .f_narrow(1, 0, t - 1)?
                .f_constant_pad_nd([0, 0, 1, 0])?;
            rad = &rad + prev;
        }
        if phase_init.abs() > 0.0 {
            rad = rad.f_add_scalar(phase_init)?;
        }
        let rad = rad.f_reshape([b, 1, -1])?;
        Ok((rad * (2.0 * std::f64::consts::PI)).f_sin()?)
    }

    fn m_source(
        &self,
        f0: &Tensor,
        phase_init: f64,
        rand_ini_opt: Option<&Tensor>,
    ) -> Result<Tensor> {
        let dev = f0.device();
        let f0_col = f0.f_to_kind(Kind::Float)?.f_unsqueeze(-1)?;
        let (b, t, _) = f0_col.size3()?;
        let dim = 9_i64; // harmonic_num = 8 -> dim = 9
        let sine_amp = 0.1_f64;
        let noise_std = 0.003_f64;

        let n = Tensor::f_arange(self.upp, (Kind::Float, dev))? + 1.0;
        let mut rad = (&f0_col / self.source_sr) * &n;
        let last_rad = rad.f_select(-1, self.upp - 1)?.f_unsqueeze(-1)?;
        let rad2 = (last_rad + 0.5).f_fmod(1.0)? - 0.5;
        let rad_acc = rad2.f_cumsum(1, Kind::Float)?.f_fmod(1.0)?;
        if t > 1 {
            let prev = rad_acc
                .f_narrow(1, 0, t - 1)?
                .f_constant_pad_nd([0, 0, 1, 0])?;
            rad = &rad + prev;
        }
        if phase_init.abs() > 0.0 {
            rad = rad.f_add_scalar(phase_init)?;
        }
        rad = rad.f_reshape([b, -1, 1])?;
        let harm = (Tensor::f_arange(dim, (Kind::Float, dev))? + 1.0).f_view([1, 1, dim])?;
        let rand_ini = match rand_ini_opt {
            Some(r) => r.f_to_device(dev)?.f_to_kind(Kind::Float)?,
            None => {
                let r = Tensor::f_rand([1, 1, dim], (Kind::Float, dev))?;
                let _ = r.f_narrow(2, 0, 1)?.zero_();
                r
            }
        };
        let rad = rad * harm + rand_ini;
        let sine_waves = (rad * (2.0 * std::f64::consts::PI)).f_sin()? * sine_amp;

        let uv = f0_col.f_gt(0.0)?.f_to_kind(Kind::Float)?;
        let uv = uv
            .f_transpose(1, 2)?
            .f_upsample_nearest1d([t * self.upp], None)?
            .f_transpose(1, 2)?;
        let noise_amp = &uv * noise_std + (1.0 - &uv) * (sine_amp / 3.0);
        let noise = noise_amp * sine_waves.f_randn_like()?;
        let source_waves = sine_waves * uv + noise;
        Ok(self
            .weights
            .linear(&source_waves, "m_source.l_linear")?
            .f_tanh()?
            .f_transpose(1, 2)?)
    }

    fn resblock(&self, mut x: Tensor, idx: usize) -> Result<Tensor> {
        let prefix = format!("resblocks.{idx}");
        if self.cfg.resblock == "1" {
            for (d_idx, _) in self.cfg.resblock_dilation_sizes[idx % self.cfg.resblock_kernel_sizes.len()]
                .iter()
                .enumerate()
            {
                let d = self.cfg.resblock_dilation_sizes[idx % self.cfg.resblock_kernel_sizes.len()][d_idx];
                let k = self.cfg.resblock_kernel_sizes[idx % self.cfg.resblock_kernel_sizes.len()];
                let pad_d = (k * d - d) / 2;
                let pad_1 = (k - 1) / 2;
                let mut xt = leaky(&x, LRELU_SLOPE);
                xt = self.weights.conv(&xt, &format!("{prefix}.convs1.{d_idx}"), 1, pad_d, d, 1)?;
                xt = leaky(&xt, LRELU_SLOPE);
                xt = self.weights.conv(&xt, &format!("{prefix}.convs2.{d_idx}"), 1, pad_1, 1, 1)?;
                x = xt + x;
            }
        } else {
            let k = self.cfg.resblock_kernel_sizes[idx % self.cfg.resblock_kernel_sizes.len()];
            for (d_idx, &d) in self.cfg.resblock_dilation_sizes[idx % self.cfg.resblock_kernel_sizes.len()]
                .iter()
                .enumerate()
            {
                let pad_d = (k * d - d) / 2;
                let xt = leaky(&x, LRELU_SLOPE);
                let xt = self.weights.conv(&xt, &format!("{prefix}.convs.{d_idx}"), 1, pad_d, d, 1)?;
                x = xt + x;
            }
        }
        Ok(x)
    }

    pub fn forward(&self, mel: &Tensor, f0: &Tensor) -> Result<Tensor> {
        self.forward_with_phase(mel, f0, 0.0, None)
    }

    pub fn forward_with_phase(
        &self,
        mel: &Tensor,
        f0: &Tensor,
        phase_init: f64,
        rand_ini: Option<&Tensor>,
    ) -> Result<Tensor> {
        let mel = mel.f_to_device(self.device)?.f_to_kind(Kind::Float)?;
        let f0 = f0.f_to_device(self.device)?.f_to_kind(Kind::Float)?;
        let har_source = if self.cfg.mini_nsf {
            self.fastsinegen(&f0, phase_init)?
        } else {
            self.m_source(&f0, phase_init, rand_ini)?
        };
        let mut x = self.weights.conv(&mel, "conv_pre", 1, 3, 1, 1)?;
        if self.cfg.noise_sigma > 0.0 {
            let eps = self.cfg.noise_sigma * x.f_randn_like()?;
            x = &x + eps;
        }
        let num_ups = self.cfg.upsample_rates.len();
        let num_kernels = self.cfg.resblock_kernel_sizes.len();
        for (i, (&u, &k)) in self
            .cfg
            .upsample_rates
            .iter()
            .zip(&self.cfg.upsample_kernel_sizes)
            .enumerate()
        {
            x = leaky(&x, LRELU_SLOPE);
            x = self.weights.deconv(&x, &format!("ups.{i}"), u, (k - u) / 2)?;
            if !self.cfg.mini_nsf {
                let (stride_f0, pad_f0) = if i + 1 < num_ups {
                    let s: i64 = self.cfg.upsample_rates[i + 1..].iter().product();
                    (s, s / 2)
                } else {
                    (1, 0)
                };
                x = &x
                    + self.weights.conv(
                        &har_source,
                        &format!("noise_convs.{i}"),
                        stride_f0,
                        pad_f0,
                        1,
                        1,
                    )?;
            } else if i == 1 {
                x = &x + self.weights.conv(&har_source, "source_conv", 1, 0, 1, 1)?;
            }
            let mut xs = self.resblock(x.shallow_clone(), i * num_kernels)?;
            for j in 1..num_kernels {
                xs = &xs + self.resblock(x.shallow_clone(), i * num_kernels + j)?;
            }
            x = xs / num_kernels as f64;
        }
        // PyTorch F.leaky_relu default negative_slope=0.01 (nvc2/vocoder.py:224).
        x = leaky(&x, 0.01);
        Ok(self.weights.conv(&x, "conv_post", 1, 3, 1, 1)?.f_tanh()?)
    }

    pub fn device(&self) -> Device {
        self.device
    }

    pub fn is_mini_nsf(&self) -> bool {
        self.cfg.mini_nsf
    }
}

pub const DEFAULT_MAX_UV_INTERP_FRAMES: i32 = 0;

/// Log2-interpolate unvoiced F0 gaps; `0` leaves raw 0.0, `>0` fills interior gaps `<= N` frames, `<0` fills all.
pub fn interp_f0_uv(f0: &[f32], max_uv_interp_frames: Option<i32>) -> Vec<f32> {
    let max_gap = max_uv_interp_frames.unwrap_or(DEFAULT_MAX_UV_INTERP_FRAMES);
    if max_gap == 0 {
        return f0.iter().map(|&hz| if hz > 0.0 { hz } else { 0.0 }).collect();
    }
    let voiced_indices: Vec<usize> = f0
        .iter()
        .enumerate()
        .filter_map(|(i, &hz)| (hz > 0.0).then_some(i))
        .collect();
    if voiced_indices.is_empty() || voiced_indices.len() == f0.len() {
        return f0.to_vec();
    }
    let mut out = f0.to_vec();
    if max_gap < 0 {
        let first = voiced_indices[0];
        let first_val = out[first];
        out[..first].fill(first_val);
        for pair in voiced_indices.windows(2) {
            let (a, b) = (pair[0], pair[1]);
            if b > a + 1 {
                let la = out[a].log2();
                let lb = out[b].log2();
                let span = (b - a) as f32;
                for (offset, slot) in out[(a + 1)..b].iter_mut().enumerate() {
                    let frac = (offset + 1) as f32 / span;
                    *slot = (la + (lb - la) * frac).exp2();
                }
            }
        }
        let last = *voiced_indices.last().unwrap();
        let last_val = out[last];
        out[last + 1..].fill(last_val);
        return out;
    }

    let max_gap_u = max_gap as usize;
    for pair in voiced_indices.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        let gap = b - a - 1;
        if gap > 0 && gap <= max_gap_u {
            let la = out[a].log2();
            let lb = out[b].log2();
            let span = (gap + 1) as f32;
            for (offset, slot) in out[(a + 1)..b].iter_mut().enumerate() {
                let frac = (offset + 1) as f32 / span;
                *slot = (la + (lb - la) * frac).exp2();
            }
        }
    }
    out
}

#[derive(Clone, Copy)]
pub struct DecodeWindow {
    pub sr: u32,
    pub hop_size: i64,
    pub core_sec: f64,
    pub ctx_frames: usize,
    pub xfade_ms: f64,
}

fn compute_phase_prefix(
    f0_interp: &Tensor,
    source_sr: f64,
    upp: i64,
    mini_nsf: bool,
) -> Result<Vec<f64>> {
    let f0_64 = f0_interp.f_reshape([-1])?.f_to_kind(Kind::Double)?;
    let t_all = f0_64.size()[0];
    if t_all <= 1 {
        return Ok(vec![0.0; t_all as usize]);
    }
    let s0 = &f0_64 / source_sr;
    let last_rad = if mini_nsf {
        let ds0 = (s0.f_narrow(0, 1, t_all - 1)? - s0.f_narrow(0, 0, t_all - 1)?)
            .f_constant_pad_nd([0, 1])?;
        s0 * upp as f64 + ds0 * (0.5 * (upp - 1) as f64)
    } else {
        s0 * upp as f64
    };
    let rad2 = (last_rad + 0.5).f_fmod(1.0)? - 0.5;
    let rad_acc = rad2.f_cumsum(0, Kind::Double)?.f_fmod(1.0)?;
    let prefix = rad_acc
        .f_narrow(0, 0, t_all - 1)?
        .f_constant_pad_nd([1, 0])?
        .f_to_device(Device::Cpu)?;
    Ok(Vec::<f64>::try_from(prefix)?)
}

/// Decode long `[128, T]` log-mel + `[T]` 86 Hz F0 with symmetric context padding, phase continuity, and 15 ms crossfade.
pub fn decode_context_trim(
    vocoder: &PcNsfHifiganGenerator,
    mel_full: &Tensor,
    f0_full: &Tensor,
    window: DecodeWindow,
) -> Result<Vec<f32>> {
    let DecodeWindow {
        sr,
        hop_size,
        core_sec,
        ctx_frames,
        xfade_ms,
    } = window;
    let t_all = mel_full.size()[1] as usize;
    let mut f0_vec = Vec::<f32>::try_from(
        f0_full
            .f_reshape([-1])?
            .f_to_kind(Kind::Float)?
            .f_to_device(Device::Cpu)?,
    )?;
    f0_vec.resize(t_all, 0.0);
    let f0_interp = Tensor::f_from_slice(&interp_f0_uv(&f0_vec, None))?
        .f_to_device(mel_full.device())?;

    let phase_prefix = compute_phase_prefix(
        &f0_interp,
        vocoder.source_sr,
        vocoder.upp,
        vocoder.is_mini_nsf(),
    )?;
    let rand_ini = if !vocoder.is_mini_nsf() {
        let r = Tensor::f_rand([1, 1, 9], (Kind::Float, mel_full.device()))?;
        let _ = r.f_narrow(2, 0, 1)?.zero_();
        Some(r)
    } else {
        None
    };

    let hop_u = hop_size as usize;
    let core_f = ((core_sec * f64::from(sr)) / hop_u as f64).round() as usize;
    let ov_samp = (xfade_ms * 1e-3 * f64::from(sr)).round() as usize;
    let ov_f_extra = ov_samp.div_ceil(hop_u);

    let mut out_wav = vec![0.0_f64; t_all * hop_u];
    let mut out_w = vec![0.0_f64; t_all * hop_u];
    let mut pos_f = 0usize;
    while pos_f < t_all {
        let core_end = t_all.min(pos_f + core_f);
        let right_extra = if core_end < t_all { ov_f_extra } else { 0 };
        let want_end = t_all.min(core_end + right_extra);
        let in_start = pos_f.saturating_sub(ctx_frames);
        let in_end = t_all.min(want_end + ctx_frames);

        let seg_mel = mel_full
            .f_narrow(1, in_start as i64, (in_end - in_start) as i64)?
            .f_unsqueeze(0)?;
        let seg_f0 = f0_interp
            .f_narrow(0, in_start as i64, (in_end - in_start) as i64)?
            .f_unsqueeze(0)?;
        let seg_wav = Vec::<f32>::try_from(
            vocoder
                .forward_with_phase(
                    &seg_mel,
                    &seg_f0,
                    phase_prefix[in_start],
                    rand_ini.as_ref(),
                )?
                .f_view([-1])?
                .f_to_device(Device::Cpu)?,
        )?;

        let left_trim = (pos_f - in_start) * hop_u;
        let need_samp = (want_end - pos_f) * hop_u;
        let seg_end = seg_wav.len().min(left_trim + need_samp);
        let seg_trimmed = &seg_wav[left_trim.min(seg_wav.len())..seg_end];
        let real_n = seg_trimmed.len();

        let mut win = vec![1.0_f64; real_n];
        if pos_f > 0 && ov_samp > 0 && real_n >= ov_samp {
            let denom = (ov_samp - 1).max(1) as f64;
            for (k, w) in win[..ov_samp].iter_mut().enumerate() {
                let phase = (k as f64 / denom) * 0.5 * std::f64::consts::PI;
                *w = phase.sin().powi(2);
            }
        }
        if core_end < t_all && ov_samp > 0 {
            let boundary_rel = (core_end - pos_f) * hop_u;
            let fade_end = real_n.min(boundary_rel + ov_samp);
            let fade_len = fade_end.saturating_sub(boundary_rel);
            if fade_len > 0 {
                let denom = (fade_len - 1).max(1) as f64;
                for (k, w) in win[boundary_rel..fade_end].iter_mut().enumerate() {
                    let phase = (k as f64 / denom) * 0.5 * std::f64::consts::PI;
                    *w = phase.cos().powi(2);
                }
                win[fade_end..].fill(0.0);
            }
        }

        let dst_start = pos_f * hop_u;
        for (k, (&s, &w)) in seg_trimmed.iter().zip(&win).enumerate() {
            out_wav[dst_start + k] += f64::from(s) * w;
            out_w[dst_start + k] += w;
        }
        pos_f = core_end;
    }

    Ok(out_wav
        .into_iter()
        .zip(out_w)
        .map(|(s, w)| (s / w.max(1e-8)) as f32)
        .collect())
}
