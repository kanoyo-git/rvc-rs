//! Phase-preserving GPU formant warp, 6-band log-EQ, pitch shift, and acoustic degradation.

use std::f64::consts::PI;

use anyhow::Result;
use tch::{Kind, Tensor};

fn match_rms_and_mask(out: &Tensor, ref_x: &Tensor, valid_samples: &Tensor) -> Result<Tensor> {
    let n = ref_x.size()[1];
    let dev = ref_x.device();
    let s_mask = Tensor::f_arange(n, (Kind::Int64, dev))?
        .f_unsqueeze(0)?
        .f_lt_tensor(&valid_samples.f_unsqueeze(1)?)?
        .f_to_kind(Kind::Float)?;
    let denom = valid_samples
        .f_clamp_min(1)?
        .f_to_kind(Kind::Float)?
        .f_unsqueeze(1)?;
    let in_rms = ((ref_x * &s_mask)
        .f_square()?
        .f_sum_dim_intlist(&[1_i64][..], true, Kind::Float)?
        / &denom
        + 1e-12)
        .f_sqrt()?;
    let out_rms = ((out * &s_mask)
        .f_square()?
        .f_sum_dim_intlist(&[1_i64][..], true, Kind::Float)?
        / &denom
        + 1e-12)
        .f_sqrt()?;
    Ok(out * (in_rms / out_rms).f_clamp(0.5, 2.0)? * &s_mask)
}

/// Fast time-preserving batched phase-vocoder pitch shift for 16 kHz waveforms.
pub fn gpu_pitch_shift(
    wav_16k: &Tensor,
    shifts_st: &Tensor,
    valid_samples_16k: Option<&Tensor>,
) -> Result<Tensor> {
    let (b, n) = wav_16k.size2()?;
    let dev = wav_16k.device();
    let valid_samples = match valid_samples_16k {
        Some(vs) => vs.f_to_device(dev)?.f_to_kind(Kind::Int64)?,
        None => Tensor::f_full([b], n, (Kind::Int64, dev))?,
    };
    let shifts = shifts_st.f_to_device(dev)?.f_to_kind(Kind::Float)?;
    let active = shifts.f_abs()?.f_ge(0.15)?;
    if active.f_any()?.f_int64_value(&[])? == 0 || n <= 640 {
        return Ok(wav_16k.f_to_kind(Kind::Float)?);
    }

    let x = wav_16k.f_to_kind(Kind::Float)?;
    let (n_fft, hop) = (1024_i64, 256_i64);
    let half = n_fft / 2;
    let win = Tensor::f_hann_window_periodic(n_fft, true, (Kind::Float, dev))?;
    let x_padded = x
        .f_unsqueeze(1)?
        .f_reflection_pad1d([half, half])?
        .f_squeeze_dim(1)?;
    let stft = x_padded.f_stft(n_fft, hop, n_fft, Some(&win), false, true, true, false)?;
    let [_, f_bins, t_a] = stft.size().try_into().map_err(|_| anyhow::anyhow!("pitch stft rank"))?;

    let beta = (&shifts / 12.0).f_exp2()?.f_clamp(0.5, 2.0)?;
    let beta_max = beta.f_max()?.f_double_value(&[])?;
    let t_s = t_a.max((t_a as f64 * beta_max).ceil() as i64 + 2);
    let real = stft.f_real()?;
    let imag = stft.f_imag()?;
    let mag = real.f_square()?.f_add(&imag.f_square()?)?.f_sqrt()?;
    let ang = stft.f_angle()?;

    let d_phi_exp =
        Tensor::f_arange(f_bins, (Kind::Float, dev))?.f_view([1, f_bins, 1])?
            * (2.0 * PI * hop as f64 / n_fft as f64);
    let two_pi = 2.0 * PI;
    let mut d_ang = ang.f_zeros_like()?;
    if t_a > 1 {
        let diff_ang = ang.f_narrow(2, 1, t_a - 1)? - ang.f_narrow(2, 0, t_a - 1)? - &d_phi_exp;
        d_ang.f_narrow(2, 1, t_a - 1)?.f_copy_(&diff_ang)?;
    }
    d_ang = &d_ang - two_pi * (&d_ang / two_pi).f_round()?;
    let true_adv = &d_phi_exp + &d_ang;

    let t_src = (Tensor::f_arange(t_s, (Kind::Float, dev))?.f_view([1, t_s])?
        / beta.f_view([b, 1])?)
        .f_clamp(0.0, (t_a - 1) as f64 - 1e-4)?;
    let i0 = t_src.f_to_kind(Kind::Int64)?.f_clamp_max((t_a - 2).max(0))?;
    let i1 = (&i0 + 1).f_clamp_max((t_a - 1).max(0))?;
    let frac = (&t_src - i0.f_to_kind(Kind::Float)?).f_view([b, 1, t_s])?;
    let idx0 = i0.f_view([b, 1, t_s])?.f_expand([b, f_bins, t_s], false)?;
    let idx1 = i1.f_view([b, 1, t_s])?.f_expand([b, f_bins, t_s], false)?;
    let mag_s = (1.0 - &frac) * mag.f_gather(2, &idx0, false)? + &frac * mag.f_gather(2, &idx1, false)?;

    let bin_idx = Tensor::f_arange(f_bins, (Kind::Float, dev))?.f_view([1, f_bins, 1])?;
    let nyq_cut = (f_bins - 1) as f64 / beta.f_clamp_min(1.0)?.f_view([b, 1, 1])?;
    let mag_s = mag_s * bin_idx.f_le_tensor(&nyq_cut)?.f_to_kind(Kind::Float)?;

    let adv_s = true_adv.f_gather(2, &idx0, false)?;
    let phase_s = adv_s.f_zeros_like()?;
    let ang0 = ang.f_narrow(2, 0, 1)?;
    phase_s.f_narrow(2, 0, 1)?.f_copy_(&ang0)?;
    if t_s > 1 {
        let acc = &ang0 + adv_s.f_narrow(2, 1, t_s - 1)?.f_cumsum(2, Kind::Float)?;
        phase_s.f_narrow(2, 1, t_s - 1)?.f_copy_(&acc)?;
    }

    let y_st = Tensor::f_polar(&mag_s, &phase_s)?.f_istft(
        n_fft,
        hop,
        n_fft,
        Some(&win),
        true,
        false,
        true,
        Some((t_s - 1) * hop + 1),
        false,
    )?;
    let l_s = y_st.size()[1];
    let n_idx = Tensor::f_arange(n, (Kind::Float, dev))?.f_view([1, n])? * beta.f_view([b, 1])?;
    let norm_x = (n_idx / ((l_s - 1).max(1) as f64)) * 2.0 - 1.0;
    let grid = Tensor::f_stack(&[norm_x.shallow_clone(), norm_x.f_zeros_like()?], -1)?
        .f_view([b, 1, n, 2])?;
    let y_out = y_st
        .f_view([b, 1, 1, l_s])?
        .f_grid_sampler(&grid, 2, 0, true)?
        .f_view([b, n])?;
    let y_out = match_rms_and_mask(&y_out, &x, &valid_samples)?;
    Ok(y_out.f_where_self(&active.f_view([b, 1])?, &x)?)
}

fn log_mag_envelope(log_mag: &Tensor, rad: i64, sigma: f64) -> Result<Tensor> {
    let dev = log_mag.device();
    let (b, f_bins, t_stft) = log_mag.size3()?;
    let kx = Tensor::f_arange_start_step(-rad, rad + 1, 1, (Kind::Float, dev))?;
    let gauss_raw = (&kx / sigma).f_square()?.f_mul_scalar(-0.5)?.f_exp()?;
    let gauss = (&gauss_raw / gauss_raw.f_sum(Kind::Float)?).f_view([1, 1, -1])?;
    let bt = log_mag
        .f_permute([0, 2, 1])?
        .f_reshape([b * t_stft, 1, f_bins])?;
    Ok(bt
        .f_reflection_pad1d([rad, rad])?
        .f_conv1d(&gauss, None::<&Tensor>, [1], [0], [1], 1)?
        .f_view([b, t_stft, f_bins])?
        .f_permute([0, 2, 1])?)
}

/// Time-preserving GPU pitch shift that restores the source smooth spectral envelope (formants).
pub fn gpu_formant_preserving_pitch_shift(
    wav_16k: &Tensor,
    semitones: &Tensor,
    valid_samples_16k: Option<&Tensor>,
) -> Result<Tensor> {
    let (b, n) = wav_16k.size2()?;
    let dev = wav_16k.device();
    let valid_samples = match valid_samples_16k {
        Some(vs) => vs.f_to_device(dev)?.f_to_kind(Kind::Int64)?,
        None => Tensor::f_full([b], n, (Kind::Int64, dev))?,
    };
    let shifts = semitones.f_to_device(dev)?.f_to_kind(Kind::Float)?;
    let active = shifts.f_abs()?.f_ge(0.15)?;
    let x_orig = wav_16k.f_to_kind(Kind::Float)?;
    if active.f_any()?.f_int64_value(&[])? == 0 || n <= 640 {
        return Ok(x_orig);
    }

    let shifted = gpu_pitch_shift(&x_orig, &shifts, Some(&valid_samples))?;
    let (n_fft, hop) = (512_i64, 128_i64);
    let half = n_fft / 2;
    let win = Tensor::f_hann_window_periodic(n_fft, true, (Kind::Float, dev))?;

    let stft_of = |sig: &Tensor| -> Result<(Tensor, Tensor, Tensor)> {
        let padded = sig
            .f_unsqueeze(1)?
            .f_reflection_pad1d([half, half])?
            .f_squeeze_dim(1)?;
        let stft = padded.f_stft(n_fft, hop, n_fft, Some(&win), false, true, true, false)?;
        let re = stft.f_real()?;
        let im = stft.f_imag()?;
        let mag = re.f_square()?.f_add(&im.f_square()?)?.f_sqrt()?;
        let env = log_mag_envelope(&mag.f_clamp_min(1e-6)?.f_log()?, 10, 3.5)?;
        Ok((re, im, env))
    };

    let (_, _, env_orig) = stft_of(&x_orig)?;
    let (re_s, im_s, env_shift) = stft_of(&shifted)?;
    let gain = (env_orig - env_shift).f_clamp(-1.8, 1.8)?.f_exp()?;
    let modulated = Tensor::f_complex(&(re_s * &gain), &(im_s * &gain))?;
    let out = modulated.f_istft(n_fft, hop, n_fft, Some(&win), true, false, true, Some(n), false)?;
    let scaled = match_rms_and_mask(&out, &x_orig, &valid_samples)?;
    Ok(scaled.f_where_self(&active.f_view([b, 1])?, &x_orig)?)
}

fn active_sig_rms(x: &Tensor, valid_samples: &Tensor) -> Result<Tensor> {
    let n = x.size2()?.1;
    let dev = x.device();
    let s_m = Tensor::f_arange(n, (Kind::Int64, dev))?
        .f_unsqueeze(0)?
        .f_lt_tensor(&valid_samples.f_unsqueeze(1)?)?
        .f_to_kind(Kind::Float)?;
    let den = valid_samples.f_clamp_min(1)?.f_to_kind(Kind::Float)?.f_unsqueeze(1)?;
    Ok(((x * &s_m)
        .f_square()?
        .f_sum_dim_intlist(&[1_i64][..], true, Kind::Float)?
        / &den
        + 1e-10)
        .f_sqrt()?)
}

fn apply_clip_fresh_air(sig: &Tensor, drive_range: (f64, f64), boost_range: (f64, f64)) -> Result<Tensor> {
    let (k_rows, n) = sig.size2()?;
    let dev = sig.device();
    let rfft_bins = n / 2 + 1;
    let freqs = (Tensor::f_arange(rfft_bins, (Kind::Float, dev))? * (16_000.0 / n as f64))
        .f_view([1, rfft_bins])?;
    let hp = (((&freqs - 2600.0) / 1000.0).f_clamp(0.0, 1.0)? * (0.5 * PI)).f_sin()?;
    let hi = (sig.f_fft_rfft(None, -1, "backward")? * hp).f_fft_irfft(Some(n), -1, "backward")?;
    let pk_hi = (hi.f_square()?.f_mean_dim(&[1_i64][..], true, Kind::Float)?.f_sqrt()?
        .f_clamp_min(1e-4)?) * 3.0;
    let drive_hf = Tensor::f_empty([k_rows, 1], (Kind::Float, dev))?.f_uniform_(1.8, 3.2)?;
    let sat_hi = (drive_hf * (&hi / &pk_hi)).f_tanh()? * &pk_hi;
    let boost = Tensor::f_empty([k_rows, 1], (Kind::Float, dev))?.f_uniform_(boost_range.0, boost_range.1)?;
    let x_air = sig + boost * (&hi * 0.5 + &sat_hi * 0.5);
    let pk = x_air.f_abs()?.f_amax(&[1_i64][..], true)?.f_clamp_min(1e-5)?;
    let drive = Tensor::f_empty([k_rows, 1], (Kind::Float, dev))?.f_uniform_(drive_range.0, drive_range.1)?;
    let norm_x = drive * (&x_air / &pk);
    Ok((norm_x.f_clamp(-1.0, 1.0)? * 0.70 + norm_x.f_tanh()? * 0.30) * pk)
}

fn apply_micro_double(
    sig: &Tensor,
    gain_range: (f64, f64),
    min_delay: i64,
    max_delay: i64,
) -> Result<Tensor> {
    let (k_rows, n) = sig.size2()?;
    let dev = sig.device();
    let out_d = sig.f_detach_copy()?;
    let t = Tensor::f_arange(n, (Kind::Float, dev))? / 16_000.0;
    for r in 0..k_rows {
        let d = Tensor::f_randint_low(min_delay, max_delay + 1, [1], (Kind::Int64, dev))?
            .f_int64_value(&[0])?;
        if d < n {
            let g = Tensor::f_empty([1], (Kind::Float, dev))?
                .f_uniform_(gain_range.0, gain_range.1)?
                .f_double_value(&[0])?;
            let f_lfo = Tensor::f_empty([1], (Kind::Float, dev))?
                .f_uniform_(0.8, 2.2)?
                .f_double_value(&[0])?;
            let t_tail = t.f_narrow(0, d, n - d)?;
            let mod_v = (((t_tail * (2.0 * PI * f_lfo)).f_sin()? * 0.08 + 1.0) * g).f_unsqueeze(0)?;
            let dst = out_d.f_narrow(0, r, 1)?.f_narrow(1, d, n - d)?;
            let upd = &dst + &sig.f_narrow(0, r, 1)?.f_narrow(1, 0, n - d)? * mod_v;
            out_d.f_narrow(0, r, 1)?.f_narrow(1, d, n - d)?.f_copy_(&upd)?;
        }
    }
    Ok(out_d)
}

fn apply_slapback(sig: &Tensor, g1: f64, g2: f64, min_d1: i64, max_d1: i64) -> Result<Tensor> {
    let (k_rows, n) = sig.size2()?;
    let dev = sig.device();
    let rfft_bins = n / 2 + 1;
    let freqs = (Tensor::f_arange(rfft_bins, (Kind::Float, dev))? * (16_000.0 / n as f64))
        .f_view([1, rfft_bins])?;
    let lp = (((-&freqs + 4800.0) / 900.0).f_clamp(0.0, 1.0)? * (0.5 * PI)).f_sin()?;
    let x_lp = (sig.f_fft_rfft(None, -1, "backward")? * lp).f_fft_irfft(Some(n), -1, "backward")?;
    let out_s = sig.f_detach_copy()?;
    for r in 0..k_rows {
        let d1 = Tensor::f_randint_low(min_d1, max_d1 + 1, [1], (Kind::Int64, dev))?
            .f_int64_value(&[0])?;
        if d1 < n {
            let dst = out_s.f_narrow(0, r, 1)?.f_narrow(1, d1, n - d1)?;
            let upd = &dst + x_lp.f_narrow(0, r, 1)?.f_narrow(1, 0, n - d1)? * g1;
            out_s.f_narrow(0, r, 1)?.f_narrow(1, d1, n - d1)?.f_copy_(&upd)?;
        }
        let d2 = 2 * d1;
        if d2 < n {
            let dst = out_s.f_narrow(0, r, 1)?.f_narrow(1, d2, n - d2)?;
            let upd = &dst + x_lp.f_narrow(0, r, 1)?.f_narrow(1, 0, n - d2)? * g2;
            out_s.f_narrow(0, r, 1)?.f_narrow(1, d2, n - d2)?.f_copy_(&upd)?;
        }
    }
    Ok(out_s)
}

/// Apply 8 randomized acoustic/UVR/digicore degradations to encoder input.
pub fn gpu_acoustic_degrade_kinds(
    wav_16k: &Tensor,
    valid_samples_16k: Option<&Tensor>,
    apply_mask: Option<&Tensor>,
    kinds: Option<&Tensor>,
) -> Result<Tensor> {
    let (b, n) = wav_16k.size2()?;
    let dev = wav_16k.device();
    let valid_samples = match valid_samples_16k {
        Some(vs) => vs.f_to_device(dev)?.f_to_kind(Kind::Int64)?,
        None => Tensor::f_full([b], n, (Kind::Int64, dev))?,
    };
    let mask = match apply_mask {
        Some(m) => m.f_to_device(dev)?.f_to_kind(Kind::Bool)?,
        None => Tensor::f_ones([b], (Kind::Bool, dev))?,
    };
    if mask.f_any()?.f_int64_value(&[])? == 0 || n < 2 {
        return Ok(wav_16k.f_to_kind(Kind::Float)?);
    }

    let x = wav_16k.f_to_kind(Kind::Float)?;
    let mut out = x.f_detach_copy()?;
    let kinds = match kinds {
        Some(k) => k.f_to_device(dev)?.f_to_kind(Kind::Int64)?,
        None => Tensor::f_randint(8, [b], (Kind::Int64, dev))?,
    };
    let rfft_bins = n / 2 + 1;

    // 0: Bandlimit (80..320 Hz highpass + 2600..6200 Hz lowpass)
    let m0 = mask.f_logical_and(&kinds.f_eq(0)?)?;
    if m0.f_any()?.f_int64_value(&[])? != 0 {
        let idx = m0.f_nonzero()?.f_flatten(0, -1)?;
        let k_rows = idx.size()[0];
        let x0 = x.f_index_select(0, &idx)?;
        let freqs = (Tensor::f_arange(rfft_bins, (Kind::Float, dev))? * (16_000.0 / n as f64))
            .f_view([1, rfft_bins])?;
        let lo_cut = Tensor::f_empty([k_rows, 1], (Kind::Float, dev))?.f_uniform_(80.0, 320.0)?;
        let hi_cut = Tensor::f_empty([k_rows, 1], (Kind::Float, dev))?.f_uniform_(2600.0, 6200.0)?;
        let hp = ((&freqs - &lo_cut * 0.6) / (&lo_cut * 0.8 + 1.0)).f_clamp(0.0, 1.0)?;
        let lp = ((&hi_cut * 1.15 - &freqs) / (&hi_cut * 0.30 + 1.0)).f_clamp(0.0, 1.0)?;
        let filt = (hp * (0.5 * PI)).f_sin()? * (lp * (0.5 * PI)).f_sin()?;
        let y0 = (x0.f_fft_rfft(None, -1, "backward")? * filt).f_fft_irfft(Some(n), -1, "backward")?;
        let _ = out.f_index_copy_(0, &idx, &y0)?;
    }

    // 1: Synthetic room reverb (RT60 0.20..0.65s, wet 0.15..0.35)
    let m1 = mask.f_logical_and(&kinds.f_eq(1)?)?;
    if m1.f_any()?.f_int64_value(&[])? != 0 {
        let idx = m1.f_nonzero()?.f_flatten(0, -1)?;
        let k_rows = idx.size()[0];
        let x1 = x.f_index_select(0, &idx)?;
        let ir_len = n.min(6400);
        let pre = 96_i64.min((ir_len - 1).max(1));
        let tail_len = (ir_len - pre).max(1);
        let t_ir = (Tensor::f_arange(tail_len, (Kind::Float, dev))? / 16_000.0).f_view([1, tail_len])?;
        let rt60 = Tensor::f_empty([k_rows, 1], (Kind::Float, dev))?.f_uniform_(0.20, 0.65)?;
        let wet = Tensor::f_empty([k_rows, 1], (Kind::Float, dev))?.f_uniform_(0.15, 0.35)?;
        let tail = Tensor::f_randn([k_rows, tail_len], (Kind::Float, dev))?
            * (&t_ir * (-6.908) / &rt60).f_exp()?;
        let tail_norm = (tail
            .f_square()?
            .f_sum_dim_intlist(&[1_i64][..], true, Kind::Float)?
            + 1e-12)
            .f_sqrt()?;
        let tail = tail / tail_norm * wet;
        let ir = Tensor::f_zeros([k_rows, n], (Kind::Float, dev))?;
        let _ = ir.f_narrow(1, 0, 1)?.f_fill_(1.0)?;
        let use_tail = tail_len.min((n - pre).max(0));
        if use_tail > 0 {
            ir.f_narrow(1, pre, use_tail)?
                .f_copy_(&tail.f_narrow(1, 0, use_tail)?)?;
        }
        let y1 = (x1.f_fft_rfft(None, -1, "backward")? * ir.f_fft_rfft(None, -1, "backward")?)
            .f_fft_irfft(Some(n), -1, "backward")?;
        let _ = out.f_index_copy_(0, &idx, &y1)?;
    }

    // 2: Colored 1/f^p noise bleed (SNR 10..26 dB)
    let m2 = mask.f_logical_and(&kinds.f_eq(2)?)?;
    if m2.f_any()?.f_int64_value(&[])? != 0 {
        let idx = m2.f_nonzero()?.f_flatten(0, -1)?;
        let k_rows = idx.size()[0];
        let x2 = x.f_index_select(0, &idx)?;
        let rms_sig = active_sig_rms(&x2, &valid_samples.f_index_select(0, &idx)?)?;
        let freqs = (Tensor::f_arange(rfft_bins, (Kind::Float, dev))? * (16_000.0 / n as f64))
            .f_clamp_min(40.0)?
            .f_view([1, rfft_bins])?;
        let slope = Tensor::f_empty([k_rows, 1], (Kind::Float, dev))?.f_uniform_(0.0, 0.55)?;
        let white = Tensor::f_randn([k_rows, n], (Kind::Float, dev))?;
        let pow_neg_slope = (freqs.f_log()? * (-&slope)).f_exp()?;
        let colored = (white.f_fft_rfft(None, -1, "backward")? * pow_neg_slope)
            .f_fft_irfft(Some(n), -1, "backward")?;
        let c_rms = (colored
            .f_square()?
            .f_mean_dim(&[1_i64][..], true, Kind::Float)?
            + 1e-12)
            .f_sqrt()?;
        let colored = colored / c_rms;
        let snr_db = Tensor::f_empty([k_rows, 1], (Kind::Float, dev))?.f_uniform_(10.0, 26.0)?;
        let noise_amp = rms_sig * (&snr_db * (-10.0_f64.ln() / 20.0)).f_exp()?;
        let y2 = x2 + colored * noise_amp;
        let _ = out.f_index_copy_(0, &idx, &y2)?;
    }

    // 3: Hard-clip / DR1 + Fresh Air HF saturation
    let m3 = mask.f_logical_and(&kinds.f_eq(3)?)?;
    if m3.f_any()?.f_int64_value(&[])? != 0 {
        let idx = m3.f_nonzero()?.f_flatten(0, -1)?;
        let y3 = apply_clip_fresh_air(&x.f_index_select(0, &idx)?, (2.0, 5.5), (1.2, 2.6))?;
        let _ = out.f_index_copy_(0, &idx, &y3)?;
    }

    // 4: Micro-double / LFO comb (12..26 ms)
    let m4 = mask.f_logical_and(&kinds.f_eq(4)?)?;
    if m4.f_any()?.f_int64_value(&[])? != 0 {
        let idx = m4.f_nonzero()?.f_flatten(0, -1)?;
        let y4 = apply_micro_double(&x.f_index_select(0, &idx)?, (0.45, 0.80), 192, 416)?;
        let _ = out.f_index_copy_(0, &idx, &y4)?;
    }

    // 5: Slapback H-Delay (LP ~4.5 kHz, 120..210 ms + 2*d1)
    let m5 = mask.f_logical_and(&kinds.f_eq(5)?)?;
    if m5.f_any()?.f_int64_value(&[])? != 0 {
        let idx = m5.f_nonzero()?.f_flatten(0, -1)?;
        let y5 = apply_slapback(&x.f_index_select(0, &idx)?, 0.35, 0.18, 1920, 3360)?;
        let _ = out.f_index_copy_(0, &idx, &y5)?;
    }

    // 6: UVR spectral-notch holes (2..4 notches 400..4500 Hz) + sub-808 bleed (55..85 Hz)
    let m6 = mask.f_logical_and(&kinds.f_eq(6)?)?;
    if m6.f_any()?.f_int64_value(&[])? != 0 {
        let idx = m6.f_nonzero()?.f_flatten(0, -1)?;
        let k_rows = idx.size()[0];
        let x6 = x.f_index_select(0, &idx)?;
        let freqs = (Tensor::f_arange(rfft_bins, (Kind::Float, dev))? * (16_000.0 / n as f64))
            .f_view([1, rfft_bins])?;
        let n_notches = Tensor::f_randint_low(2, 5, [k_rows, 1], (Kind::Int64, dev))?;
        let mut filt = Tensor::f_ones([k_rows, rfft_bins], (Kind::Float, dev))?;
        for slot in 0_i64..4 {
            let act_slot = n_notches.f_gt(slot)?.f_to_kind(Kind::Float)?;
            let fc = Tensor::f_empty([k_rows, 1], (Kind::Float, dev))?.f_uniform_(400.0, 4500.0)?;
            let hw = Tensor::f_empty([k_rows, 1], (Kind::Float, dev))?.f_uniform_(75.0, 200.0)?;
            let depth_db = Tensor::f_empty([k_rows, 1], (Kind::Float, dev))?.f_uniform_(12.0, 24.0)?;
            let att = (&depth_db * (-10.0_f64.ln() / 20.0)).f_exp()?;
            let g_win = (((&freqs - &fc) / &hw).f_square()? * (-0.5)).f_exp()?;
            filt = filt * (1.0 - act_slot * (1.0 - att) * g_win);
        }
        let y_notch = (x6.f_fft_rfft(None, -1, "backward")? * filt)
            .f_fft_irfft(Some(n), -1, "backward")?;
        let rms_sig = active_sig_rms(&x6, &valid_samples.f_index_select(0, &idx)?)?;
        let f_sub = Tensor::f_empty([k_rows, 1], (Kind::Float, dev))?.f_uniform_(55.0, 85.0)?;
        let ph_sub = Tensor::f_empty([k_rows, 1], (Kind::Float, dev))?.f_uniform_(0.0, 2.0 * PI)?;
        let t = (Tensor::f_arange(n, (Kind::Float, dev))? / 16_000.0).f_view([1, n])?;
        let sub = ((2.0 * PI * &f_sub * &t + ph_sub).f_sin()?) * 2.0_f64.sqrt();
        let snr_db = Tensor::f_empty([k_rows, 1], (Kind::Float, dev))?.f_uniform_(12.0, 22.0)?;
        let y6 = y_notch + sub * (rms_sig * (&snr_db * (-10.0_f64.ln() / 20.0)).f_exp()?);
        let _ = out.f_index_copy_(0, &idx, &y6)?;
    }

    // 7: Digicore combo (micro-double + slapback + hard-clip/HF saturation)
    let m7 = mask.f_logical_and(&kinds.f_eq(7)?)?;
    if m7.f_any()?.f_int64_value(&[])? != 0 {
        let idx = m7.f_nonzero()?.f_flatten(0, -1)?;
        let y7 = apply_micro_double(&x.f_index_select(0, &idx)?, (0.35, 0.55), 224, 368)?;
        let y7 = apply_slapback(&y7, 0.25, 0.12, 2080, 3040)?;
        let y7 = apply_clip_fresh_air(&y7, (1.8, 3.2), (0.8, 1.8))?;
        let _ = out.f_index_copy_(0, &idx, &y7)?;
    }

    let out = match_rms_and_mask(&out, &x, &valid_samples)?;
    Ok(out.f_where_self(&mask.f_view([b, 1])?, &x)?)
}

pub fn gpu_acoustic_degrade(
    wav_16k: &Tensor,
    valid_samples_16k: Option<&Tensor>,
    apply_mask: Option<&Tensor>,
) -> Result<Tensor> {
    gpu_acoustic_degrade_kinds(wav_16k, valid_samples_16k, apply_mask, None)
}

pub fn gpu_timbre_perturb(
    wav_16k: &Tensor,
    valid_samples_16k: Option<&Tensor>,
    apply_mask: Option<&Tensor>,
    warp_range: (f64, f64),
    eq_db_range: f64,
) -> Result<Tensor> {
    gpu_timbre_perturb_with_degrade(
        wav_16k,
        valid_samples_16k,
        apply_mask,
        warp_range,
        eq_db_range,
        (0.0, 0.0),
        0.0,
        0.0,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_timbre_perturb_with_degrade(
    wav_16k: &Tensor,
    valid_samples_16k: Option<&Tensor>,
    apply_mask: Option<&Tensor>,
    warp_range: (f64, f64),
    eq_db_range: f64,
    pitch_shift_range: (f64, f64),
    pitch_shift_prob: f64,
    degrade_prob: f64,
) -> Result<Tensor> {
    let (b, n) = wav_16k.size2()?;
    let dev = wav_16k.device();
    let valid_samples = match valid_samples_16k {
        Some(vs) => vs.f_to_device(dev)?.f_to_kind(Kind::Int64)?,
        None => Tensor::f_full([b], n, (Kind::Int64, dev))?,
    };
    let mask = match apply_mask {
        Some(m) => m.f_to_device(dev)?.f_to_kind(Kind::Bool)?,
        None => Tensor::f_ones([b], (Kind::Bool, dev))?,
    };
    let x_orig = wav_16k.f_to_kind(Kind::Float)?;
    let mut x_base = x_orig.shallow_clone();
    let mut p_apply = Tensor::f_zeros([b], (Kind::Bool, dev))?;
    let mut shifts = Tensor::f_zeros([b], (Kind::Float, dev))?;

    if pitch_shift_prob > 0.0 && (pitch_shift_range.1 - pitch_shift_range.0).abs() > 1e-3 {
        p_apply = Tensor::f_rand([b], (Kind::Float, dev))?.f_lt(pitch_shift_prob)?;
        if p_apply.f_any()?.f_int64_value(&[])? != 0 {
            let sampled = Tensor::f_empty([b], (Kind::Float, dev))?
                .f_uniform_(pitch_shift_range.0, pitch_shift_range.1)?;
            shifts = sampled.f_where_self(&p_apply, &shifts)?;
            x_base = gpu_formant_preserving_pitch_shift(&x_base, &shifts, Some(&valid_samples))?;
        }
    }

    let s_mask = Tensor::f_arange(n, (Kind::Int64, dev))?
        .f_unsqueeze(0)?
        .f_lt_tensor(&valid_samples.f_unsqueeze(1)?)?
        .f_to_kind(Kind::Float)?;

    if mask.f_any()?.f_int64_value(&[])? != 0 {
        let (n_fft, hop) = (512_i64, 128_i64);
        let win = Tensor::f_hann_window_periodic(n_fft, true, (Kind::Float, dev))?;
        let half = n_fft / 2;
        let x_padded = x_base
            .f_unsqueeze(1)?
            .f_reflection_pad1d([half, half])?
            .f_squeeze_dim(1)?;
        let stft = x_padded.f_stft(n_fft, hop, n_fft, Some(&win), false, true, true, false)?;
        let [_, f_bins, t_stft] = stft.size().try_into().map_err(|_| anyhow::anyhow!("stft rank"))?;
        let real = stft.f_real()?;
        let imag = stft.f_imag()?;
        let mag = real.f_square()?.f_add(&imag.f_square()?)?.f_sqrt()?;
        let env = log_mag_envelope(&mag.f_clamp_min(1e-6)?.f_log()?, 10, 3.5)?;

        let alpha = Tensor::f_empty([b, 1], (Kind::Float, dev))?.f_uniform_(warp_range.0, warp_range.1)?;
        let f_idx = (Tensor::f_arange(f_bins, (Kind::Float, dev))?.f_unsqueeze(0)? / &alpha)
            .f_clamp(0.0, (f_bins - 1) as f64)?;
        let i0 = f_idx.f_to_kind(Kind::Int64)?.f_clamp_max(f_bins - 2)?;
        let frac = (&f_idx - i0.f_to_kind(Kind::Float)?).f_unsqueeze(-1)?;
        let i0_e = i0.f_unsqueeze(-1)?.f_expand([b, f_bins, t_stft], false)?;
        let g0 = env.f_gather(1, &i0_e, false)?;
        let g1 = env.f_gather(1, &(&i0_e + 1), false)?;
        let gain_warp: Tensor = frac.f_neg()?.f_add_scalar(1.0)? * g0 + &frac * g1 - env;

        let gain_eq = if eq_db_range > 0.0 {
            let anchors_hz = [80.0_f32, 250.0, 750.0, 2000.0, 4500.0, 7800.0];
            let anchors_log: Vec<f64> = anchors_hz.iter().map(|&f| f64::from(f).log2()).collect();
            let bin_log = (Tensor::f_arange(f_bins, (Kind::Float, dev))?
                * (16_000.0 / n_fft as f64))
                .f_clamp_min(40.0)?
                .f_log2()?;
            let knot_db = Tensor::f_empty([b, anchors_hz.len() as i64], (Kind::Float, dev))?
                .f_uniform_(-eq_db_range, eq_db_range)?;
            let mut eq_db = knot_db
                .f_narrow(1, 0, 1)?
                .f_expand([b, f_bins], false)?
                .f_where_self(
                    &bin_log.f_lt(anchors_log[0])?.f_unsqueeze(0)?,
                    &Tensor::f_zeros([b, f_bins], (Kind::Float, dev))?,
                )?;
            for k in 0..(anchors_hz.len() - 1) {
                let (l0, l1) = (anchors_log[k], anchors_log[k + 1]);
                let in_seg = if k + 2 < anchors_hz.len() {
                    bin_log.f_ge(l0)?.f_logical_and(&bin_log.f_le(l1)?)?
                } else {
                    bin_log.f_ge(l0)?
                };
                let w = ((&bin_log - l0) / (l1 - l0)).f_clamp(0.0, 1.0)?;
                let k0 = knot_db.f_narrow(1, k as i64, 1)?;
                let k1 = knot_db.f_narrow(1, (k + 1) as i64, 1)?;
                let seg_val = w.f_neg()?.f_add_scalar(1.0)?.f_unsqueeze(0)? * k0 + w.f_unsqueeze(0)? * k1;
                eq_db = seg_val.f_where_self(&in_seg.f_unsqueeze(0)?, &eq_db)?;
            }
            (eq_db * (10.0_f64.ln() / 20.0)).f_unsqueeze(-1)?
        } else {
            Tensor::f_zeros([1, 1, 1], (Kind::Float, dev))?
        };

        let total_gain = gain_warp.f_add(&gain_eq)?.f_clamp(-1.8, 1.8)?.f_exp()?;
        let modulated = Tensor::f_complex(&(real * &total_gain), &(imag * &total_gain))?;
        let out = modulated.f_istft(n_fft, hop, n_fft, Some(&win), true, false, true, Some(n), false)?;
        let scaled = match_rms_and_mask(&out, &x_base, &valid_samples)?;
        x_base = scaled.f_where_self(&mask.f_view([b, 1])?, &(&x_base * &s_mask))?;
    }

    if degrade_prob > 0.0 {
        let d_mask = mask
            .f_logical_and(
                &p_apply
                    .f_logical_not()?
                    .f_logical_or(&shifts.f_abs()?.f_lt(4.0)?)?,
            )?
            .f_logical_and(&Tensor::f_rand([b], (Kind::Float, dev))?.f_lt(degrade_prob)?)?;
        if d_mask.f_any()?.f_int64_value(&[])? != 0 {
            x_base = gpu_acoustic_degrade(&x_base, Some(&valid_samples), Some(&d_mask))?;
        }
    }

    let modified = mask.f_logical_or(&p_apply)?;
    Ok((&x_base * &s_mask).f_where_self(&modified.f_view([b, 1])?, &x_orig)?)
}
