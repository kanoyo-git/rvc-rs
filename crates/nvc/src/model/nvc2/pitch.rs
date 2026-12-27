//! 100 Hz RMVPE extraction, 86.13 Hz mel-grid alignment, and sinusoidal F0 encoding.

use anyhow::{Result, ensure};
use tch::{Device, Kind, Tensor};

use crate::audio;
use crate::model::fcpe::Fcpe;
use crate::model::rmvpe::{Rmvpe, decode_with_salience};

const RMVPE_THRESHOLD: f32 = 0.03;
const FCPE_THRESHOLD: f32 = 0.006;

/// Extract 100 Hz `(f0_hz, salience)` from 44.1 kHz audio using windowed RMVPE for > 60s clips.
pub(super) fn extract_full_f0_vuv(
    rmvpe: &Rmvpe,
    wav_44: &[f32],
    sr_44: u32,
    device: Device,
) -> Result<(Tensor, Tensor)> {
    let wav_16 = audio::resample(wav_44, sr_44, audio::ANALYSIS_RATE);
    if wav_44.len() <= 60 * sr_44 as usize {
        let salience = rmvpe.infer_salience(&wav_16)?;
        let (f0, vuv) = decode_with_salience(&salience, RMVPE_THRESHOLD)?;
        return Ok((
            Tensor::f_from_slice(&f0)?.f_to_device(device)?,
            Tensor::f_from_slice(&vuv)?.f_to_device(device)?,
        ));
    }

    let hop_16 = audio::FRAME;
    let total_100 = wav_16.len() / hop_16 + 1;
    let mut f0_full = vec![0.0_f32; total_100];
    let mut vuv_full = vec![0.0_f32; total_100];
    let core_f = 1400; // 14.0s core within 15.0s window (0.5s ctx each side)
    let ctx_f = 50;
    let mut s_f = 0;
    while s_f < total_100 {
        let e_f = total_100.min(s_f + core_f);
        let pad_l = s_f.min(ctx_f);
        let w_start = (s_f - pad_l) * hop_16;
        let w_end = wav_16.len().min((e_f + ctx_f) * hop_16);
        let salience = rmvpe.infer_salience(&wav_16[w_start..w_end])?;
        let (f0_c, vuv_c) = decode_with_salience(&salience, RMVPE_THRESHOLD)?;
        let take = (e_f - s_f).min(f0_c.len().saturating_sub(pad_l));
        if take > 0 {
            f0_full[s_f..s_f + take].copy_from_slice(&f0_c[pad_l..pad_l + take]);
            vuv_full[s_f..s_f + take].copy_from_slice(&vuv_c[pad_l..pad_l + take]);
        }
        s_f += core_f;
    }
    Ok((
        Tensor::f_from_slice(&f0_full)?.f_to_device(device)?,
        Tensor::f_from_slice(&vuv_full)?.f_to_device(device)?,
    ))
}

/// Extract 100 Hz `(f0_hz, salience)` from 44.1 kHz audio using bundled FCPE.
pub(super) fn extract_full_f0_vuv_fcpe(
    fcpe: &Fcpe,
    wav_44: &[f32],
    sr_44: u32,
    device: Device,
) -> Result<(Tensor, Tensor)> {
    let wav_16 = audio::resample(wav_44, sr_44, audio::ANALYSIS_RATE);
    if wav_44.len() <= 60 * sr_44 as usize {
        let (f0, pmax) = fcpe.infer_with_salience(&wav_16, FCPE_THRESHOLD)?;
        return Ok((
            Tensor::f_from_slice(&f0)?.f_to_device(device)?,
            Tensor::f_from_slice(&pmax)?.f_to_device(device)?,
        ));
    }

    let hop_16 = audio::FRAME;
    let total_100 = wav_16.len() / hop_16 + 1;
    let mut f0_full = vec![0.0_f32; total_100];
    let mut pmax_full = vec![0.0_f32; total_100];
    let core_f = 1400;
    let ctx_f = 50;
    let mut s_f = 0;
    while s_f < total_100 {
        let e_f = total_100.min(s_f + core_f);
        let pad_l = s_f.min(ctx_f);
        let w_start = (s_f - pad_l) * hop_16;
        let w_end = wav_16.len().min((e_f + ctx_f) * hop_16);
        let (f0_c, pmax_c) = fcpe.infer_with_salience(&wav_16[w_start..w_end], FCPE_THRESHOLD)?;
        let take = (e_f - s_f).min(f0_c.len().saturating_sub(pad_l));
        if take > 0 {
            f0_full[s_f..s_f + take].copy_from_slice(&f0_c[pad_l..pad_l + take]);
            pmax_full[s_f..s_f + take].copy_from_slice(&pmax_c[pad_l..pad_l + take]);
        }
        s_f += core_f;
    }
    Ok((
        Tensor::f_from_slice(&f0_full)?.f_to_device(device)?,
        Tensor::f_from_slice(&pmax_full)?.f_to_device(device)?,
    ))
}

/// Extract 100 Hz `(f0_hz, salience)` from 44.1 kHz audio using RMCPE (RMVPE + FCPE).
pub(super) fn extract_full_f0_vuv_rmcpe(
    rmvpe: &Rmvpe,
    fcpe: &Fcpe,
    wav_44: &[f32],
    sr_44: u32,
    device: Device,
) -> Result<(Tensor, Tensor)> {
    let wav_16 = audio::resample(wav_44, sr_44, audio::ANALYSIS_RATE);
    let (f0_c, vuv_c) = crate::model::rmcpe::infer_with_salience(rmvpe, fcpe, &wav_16)?;
    Ok((
        Tensor::f_from_slice(&f0_c)?.f_to_device(device)?,
        Tensor::f_from_slice(&vuv_c)?.f_to_device(device)?,
    ))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum F0InterpMode {
    Loglin,
    Nearest,
}

/// Align 100 Hz `(f0, vuv)` onto 86.13 Hz mel grid (`hop=512 @ 44.1 kHz`) using default `(offset=0.0, Loglin)`.
pub fn align_f0_vuv_to_mel(
    f0_100: &Tensor,
    vuv_100: &Tensor,
    target_frames: i64,
    valid_mel_frames: Option<&Tensor>,
    centered: bool,
) -> Result<(Tensor, Tensor)> {
    align_f0_vuv_to_mel_with(
        f0_100,
        vuv_100,
        target_frames,
        valid_mel_frames,
        centered,
        0.0,
        F0InterpMode::Loglin,
    )
}

/// Align 100 Hz `(f0, vuv)` onto 86.13 Hz mel grid with explicit sub-frame offset and interpolation mode.
pub fn align_f0_vuv_to_mel_with(
    f0_100: &Tensor,
    vuv_100: &Tensor,
    target_frames: i64,
    valid_mel_frames: Option<&Tensor>,
    centered: bool,
    offset: f64,
    mode: F0InterpMode,
) -> Result<(Tensor, Tensor)> {
    let single = f0_100.dim() == 1;
    let f0 = if single {
        f0_100.f_unsqueeze(0)?
    } else {
        f0_100.shallow_clone()
    };
    let vuv = if vuv_100.dim() == 1 {
        vuv_100.f_unsqueeze(0)?
    } else {
        vuv_100.shallow_clone()
    };
    let dev = f0.device();
    let max_pos = (*f0.size().last().unwrap_or(&1) - 1).max(0) as f64;

    let (mut f0_86, mut vuv_86) = if centered {
        let pos = ((Tensor::f_arange(target_frames, (Kind::Float, dev))? + offset)
            * (512.0 * 100.0 / 44_100.0))
            .f_clamp(0.0, max_pos)?;
        let idx_round = pos.f_round()?.f_clamp_max(max_pos)?.f_to_kind(Kind::Int64)?;
        let idx_floor = pos.f_floor()?.f_to_kind(Kind::Int64)?;
        let idx_ceil = pos.f_ceil()?.f_clamp_max(max_pos)?.f_to_kind(Kind::Int64)?;
        let frac = &pos - idx_floor.f_to_kind(Kind::Float)?;
        let near = f0.f_index_select(1, &idx_round)?.f_to_kind(Kind::Float)?;
        let f0_86 = match mode {
            F0InterpMode::Nearest => near,
            F0InterpMode::Loglin => {
                let f0_a = f0.f_index_select(1, &idx_floor)?.f_to_kind(Kind::Float)?;
                let f0_b = f0.f_index_select(1, &idx_ceil)?.f_to_kind(Kind::Float)?;
                let both_v = f0_a.f_gt(30.0)?.f_logical_and(&f0_b.f_gt(30.0)?)?;
                let lin = f0_a
                    .f_clamp_min(30.0)?
                    .f_log2()?
                    .f_lerp_tensor(
                        &f0_b.f_clamp_min(30.0)?.f_log2()?,
                        &frac.f_unsqueeze(0)?,
                    )?
                    .f_exp2()?;
                lin.f_where_self(&both_v, &near)?
            }
        };
        let v0 = vuv.f_index_select(1, &idx_floor)?.f_to_kind(Kind::Float)?;
        let v1 = vuv.f_index_select(1, &idx_ceil)?.f_to_kind(Kind::Float)?;
        let vuv_86 = v0.f_lerp_tensor(&v1, &frac.f_unsqueeze(0)?)?;
        if let Some(vm) = valid_mel_frames {
            let mask = Tensor::f_arange(target_frames, (Kind::Int64, dev))?
                .f_unsqueeze(0)?
                .f_lt_tensor(&vm.f_to_device(dev)?.f_unsqueeze(1)?)?;
            let inv = mask.f_logical_not()?;
            (
                f0_86.f_masked_fill(&inv, 0.0)?,
                vuv_86.f_masked_fill(&inv, 0.0)?,
            )
        } else {
            (f0_86, vuv_86)
        }
    } else {
        let vuv_86 = vuv
            .f_unsqueeze(1)?
            .f_to_kind(Kind::Float)?
            .f_upsample_linear1d([target_frames], false, None)?
            .f_squeeze_dim(1)?;
        let f0_86 = f0
            .f_unsqueeze(1)?
            .f_to_kind(Kind::Float)?
            .f_upsample_nearest1d([target_frames], None)?
            .f_squeeze_dim(1)?;
        (f0_86, vuv_86)
    };

    let mut voiced = f0_86.f_gt(30.0)?;
    if !centered {
        voiced = voiced.f_logical_and(&vuv_86.f_ge(0.35)?)?;
    }
    let zeros = f0_86.f_zeros_like()?;
    f0_86 = f0_86.f_where_self(&voiced, &zeros)?;
    if !centered && let Some(vm) = valid_mel_frames {
        let mask = Tensor::f_arange(target_frames, (Kind::Int64, dev))?
            .f_unsqueeze(0)?
            .f_lt_tensor(&vm.f_to_device(dev)?.f_unsqueeze(1)?)?;
        let inv = mask.f_logical_not()?;
        f0_86 = f0_86.f_masked_fill(&inv, 0.0)?;
        vuv_86 = vuv_86.f_masked_fill(&inv, 0.0)?;
    }
    Ok(if single {
        (f0_86.f_squeeze_dim(0)?, vuv_86.f_squeeze_dim(0)?)
    } else {
        (f0_86, vuv_86)
    })
}

/// Encode 86 Hz `(f0, vuv)` into `[B, T, 3 + 2 * harmonics]` Fourier log-F0 features.
pub fn encode_f0_features(f0_86: &Tensor, vuv_86: &Tensor, harmonics: i64) -> Result<Tensor> {
    ensure!(
        f0_86.dim() == 2 && vuv_86.dim() == 2 && f0_86.size() == vuv_86.size(),
        "encode_f0_features expects matching [B, T] tensors"
    );
    let dev = f0_86.device();
    let voiced = f0_86.f_gt(30.0)?.f_to_kind(Kind::Float)?;
    let log_f0 = (f0_86.f_to_kind(Kind::Float)?.f_clamp_min(30.0)? / 220.0).f_log2()? * &voiced;
    let freqs = Tensor::f_arange(harmonics, (Kind::Float, dev))?
        .f_exp2()?
        .f_view([1, 1, harmonics])?;
    let phases = log_f0.f_unsqueeze(-1)? * &freqs * std::f64::consts::PI;
    let voiced_e = voiced.f_unsqueeze(-1)?;
    let vuv_e = vuv_86.f_to_kind(Kind::Float)?.f_clamp(0.0, 1.0)?.f_unsqueeze(-1)?;
    let log_e = log_f0.f_unsqueeze(-1)?;
    let sin_e = phases.f_sin()? * &voiced_e;
    let cos_e = phases.f_cos()? * &voiced_e;
    Ok(Tensor::f_cat(&[voiced_e, vuv_e, log_e, sin_e, cos_e], -1)?)
}

/// Mask 1-2 short spans (3..10 frames) in `f0_86` / `vuv_86` to simulate tracker dropouts.
pub fn apply_f0_dropout<R: rand::Rng + ?Sized>(
    f0_86: &Tensor,
    vuv_86: &Tensor,
    prob: f64,
    rng: &mut R,
    min_span: i64,
    max_span: i64,
) -> Result<(Tensor, Tensor)> {
    ensure!(
        f0_86.dim() == 2 && vuv_86.dim() == 2 && f0_86.size() == vuv_86.size(),
        "apply_f0_dropout expects matching [B, T] tensors"
    );
    let f0_out = f0_86.f_detach_copy()?;
    let vuv_out = vuv_86.f_detach_copy()?;
    let (b, t) = f0_86.size2()?;
    if prob <= 0.0 || t < min_span {
        return Ok((f0_out, vuv_out));
    }
    let hi_span = max_span.min(t).max(min_span);
    for row in 0..b {
        if rng.random::<f64>() >= prob {
            continue;
        }
        let n_spans = if t >= 2 * hi_span && rng.random::<bool>() { 2 } else { 1 };
        for _ in 0..n_spans {
            let span = rng.random_range(min_span..=hi_span);
            let s0 = rng.random_range(0..=(t - span));
            let _ = f0_out.f_narrow(0, row, 1)?.f_narrow(1, s0, span)?.f_zero_()?;
            let _ = vuv_out.f_narrow(0, row, 1)?.f_narrow(1, s0, span)?.f_zero_()?;
        }
    }
    Ok((f0_out, vuv_out))
}
