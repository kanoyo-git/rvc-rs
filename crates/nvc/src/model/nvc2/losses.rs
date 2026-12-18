//! Energy-balanced Rectified Flow loss and symmetric physical-dB spectral losses.

use anyhow::{Result, ensure};
use tch::{Kind, Tensor};

use super::config::SpectralMode;
use super::mel::Nvc2MelExtractor;

/// Compute time-frequency balanced flow matching loss + unweighted valid L1.
pub fn energy_balanced_flow_loss(
    v_pred: &Tensor,
    u_tgt: &Tensor,
    mel_mask: &Tensor,
    mel_centers_hz: &Tensor,
    w_mse: f64,
    hf_lambda: f64,
    t: Option<&Tensor>,
) -> Result<(Tensor, Tensor)> {
    let dev = v_pred.device();
    let mask_f = mel_mask.f_to_device(dev)?.f_unsqueeze(1)?.f_to_kind(Kind::Float)?;
    let diff = v_pred.f_to_kind(Kind::Float)? - u_tgt.f_to_device(dev)?.f_to_kind(Kind::Float)?;
    let denom_plain = (&mask_f.f_sum(Kind::Float)? * (v_pred.size()[1] as f64)).f_clamp_min(1.0)?;
    let raw_l1 = (diff.f_abs()? * &mask_f).f_sum(Kind::Float)? / denom_plain;

    let freq_ramp = ((mel_centers_hz.f_to_device(dev)?.f_to_kind(Kind::Float)? - 3000.0) / 9000.0)
        .f_clamp(0.0, 1.0)?
        .f_view([1, -1, 1])?;
    let weight = if hf_lambda != 0.0 {
        let t_scale = match t {
            Some(tv) => tv.f_to_device(dev)?.f_to_kind(Kind::Float)?.f_view([-1, 1, 1])?,
            None => Tensor::f_ones([1, 1, 1], (Kind::Float, dev))?,
        };
        (1.0 + hf_lambda * t_scale * freq_ramp) * &mask_f
    } else {
        mask_f.f_expand([diff.size()[0], diff.size()[1], diff.size()[2]], false)?
    };
    let denom_w = weight.f_sum(Kind::Float)?.f_clamp_min(1.0)?;
    let l1_w = (diff.f_abs()? * &weight).f_sum(Kind::Float)? / &denom_w;
    let mse_w = (diff.f_square()? * &weight).f_sum(Kind::Float)? / &denom_w;
    Ok((l1_w + w_mse * mse_w, raw_l1))
}

pub struct Nvc2SpectralLoss {
    mode: SpectralMode,
    std_scalar: f64,
    scale: f64,
    tol_1db: f64,
    basis_low: Tensor,
    grid_low: Tensor,
    centers_low: Tensor,
    band_4_8_start: i64,
    band_4_8_len: i64,
    band_6_16_start: i64,
    band_6_16_len: i64,
    band_8_16_start: i64,
    band_8_16_len: i64,
    band_low_unv_start: i64,
    band_low_unv_len: i64,
    mel_mean: Tensor,
    mel_std: Tensor,
}

impl Nvc2SpectralLoss {
    const V2_WEIGHTS: [(&'static str, f64); 5] = [
        ("contrast", 0.30),
        ("interharmonic", 0.22),
        ("delta", 0.18),
        ("hiss_voiced", 0.16),
        ("unvoiced_hf", 0.10),
    ];
    const V25_WEIGHTS: [(&'static str, f64); 7] = [
        ("contrast", 0.30),
        ("interharmonic", 0.22),
        ("delta", 0.18),
        ("hiss_voiced", 0.16),
        ("unvoiced_hf", 0.10),
        ("band_4_8k", 0.06),
        ("whisper_low", 0.10),
    ];
    const V3_WEIGHTS: [(&'static str, f64); 7] = [
        ("contrast", 0.30),
        ("interharmonic", 0.22),
        ("delta", 0.18),
        ("band_4_8k", 0.14),
        ("hiss_voiced", 0.14),
        ("unvoiced_hf", 0.10),
        ("whisper_low", 0.10),
    ];

    pub fn new(mel_ext: &Nvc2MelExtractor) -> Result<Self> {
        Self::new_with_mode(mel_ext, SpectralMode::V2)
    }

    pub fn new_with_mode(mel_ext: &Nvc2MelExtractor, mode: SpectralMode) -> Result<Self> {
        let cfg = &mel_ext.cfg;
        let dev = mel_ext.mel_basis.device();
        let std_scalar = cfg.mel_std;
        let scale = 2.0 * std_scalar;
        let tol_1db = 10.0_f64.ln() / (20.0 * std_scalar);

        let basis_sum = mel_ext
            .mel_basis
            .f_sum_dim_intlist(&[1_i64][..], true, Kind::Float)?
            .f_clamp_min(1e-12)?;
        let basis = mel_ext.mel_basis.f_div(&basis_sum)?;
        let grid = Tensor::f_arange(basis.size()[1], (Kind::Float, dev))?
            * (f64::from(cfg.sr) / cfg.n_fft as f64);
        let centers = basis.f_matmul(&grid)?;

        let n_low = centers
            .f_le(5000.0)?
            .f_sum(Kind::Int64)?
            .f_int64_value(&[])?;
        let active_bins = basis
            .f_narrow(0, 0, n_low)?
            .f_sum_dim_intlist(&[0_i64][..], false, Kind::Float)?
            .f_gt(0.0)?
            .f_nonzero()?;
        let last_bin = active_bins
            .f_select(0, active_bins.size()[0] - 1)?
            .f_int64_value(&[0])?;
        let end_bin = last_bin + 1;

        let n_mels = centers.size()[0];
        let lo_4 = centers.f_lt(4000.0)?.f_sum(Kind::Int64)?.f_int64_value(&[])?;
        let lo_6 = centers.f_lt(6000.0)?.f_sum(Kind::Int64)?.f_int64_value(&[])?;
        let lo_8 = centers.f_lt(8000.0)?.f_sum(Kind::Int64)?.f_int64_value(&[])?;
        let lo_100 = centers.f_lt(100.0)?.f_sum(Kind::Int64)?.f_int64_value(&[])?;
        let hi_900 = centers.f_le(900.0)?.f_sum(Kind::Int64)?.f_int64_value(&[])?;

        let band_4_8_len = lo_8 - lo_4;
        let band_6_16_len = n_mels - lo_6;
        let band_8_16_len = n_mels - lo_8;
        let band_low_unv_len = hi_900 - lo_100;
        ensure!(band_6_16_len > 0, "Empty band_6_16 slice in Nvc2SpectralLoss");
        ensure!(band_8_16_len > 0, "Empty band_8_16 slice in Nvc2SpectralLoss");
        ensure!(band_4_8_len > 0, "Empty band_4_8 slice in Nvc2SpectralLoss");
        ensure!(band_low_unv_len > 0, "Empty band_low_unv slice in Nvc2SpectralLoss");

        Ok(Self {
            mode,
            std_scalar,
            scale,
            tol_1db,
            basis_low: basis.f_narrow(0, 0, n_low)?.f_narrow(1, 0, end_bin)?.f_contiguous()?,
            grid_low: grid.f_narrow(0, 0, end_bin)?,
            centers_low: centers.f_narrow(0, 0, n_low)?.f_unsqueeze(-1)?,
            band_4_8_start: lo_4,
            band_4_8_len,
            band_6_16_start: lo_6,
            band_6_16_len,
            band_8_16_start: lo_8,
            band_8_16_len,
            band_low_unv_start: lo_100,
            band_low_unv_len,
            mel_mean: mel_ext.mel_mean.f_detach_copy()?,
            mel_std: mel_ext.mel_std.f_detach_copy()?,
        })
    }

    pub fn mode(&self) -> SpectralMode {
        self.mode
    }

    fn band_norm(&self, x_norm: &Tensor) -> Result<Tensor> {
        Ok((x_norm * self.scale).f_logsumexp([1], false)? / self.scale)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        pred: &Tensor,
        target: &Tensor,
        mel_target: &Tensor,
        t: &Tensor,
        mask: &Tensor,
        f0: &Tensor,
        salience: &Tensor,
    ) -> Result<(Tensor, Vec<(&'static str, f64)>)> {
        let dev = pred.device();
        let mel_t = mel_target.f_to_device(dev)?.f_to_kind(Kind::Float)?;
        let raw_tgt = &mel_t * &self.mel_std + &self.mel_mean;
        let one_minus_t = t
            .f_to_device(dev)?
            .f_to_kind(Kind::Float)?
            .f_view([-1, 1, 1])?
            .f_neg()?
            .f_add_scalar(1.0)?;
        let err_norm = one_minus_t * (pred.f_to_kind(Kind::Float)? - target.f_to_device(dev)?.f_to_kind(Kind::Float)?);

        let active = mask
            .f_to_device(dev)?
            .f_logical_and(&raw_tgt.f_amax([1], false)?.f_gt(-10.5)?)?;
        let active_f = active.f_to_kind(Kind::Float)?;
        let voiced_w = &active_f
            * f0.f_to_device(dev)?.f_gt(65.0)?.f_to_kind(Kind::Float)?
            * ((salience.f_to_device(dev)?.f_to_kind(Kind::Float)? - 0.05) / 0.4).f_clamp(0.0, 1.0)?;
        let unvoiced_w = &active_f * (1.0 - &voiced_w);

        let pitch = f0
            .f_to_device(dev)?
            .f_to_kind(Kind::Float)?
            .f_unsqueeze(1)?
            .f_clamp_min(1.0)?;
        let phase = self.basis_low.f_matmul(
            &((&self.grid_low.f_unsqueeze(-1)? * (2.0 * std::f64::consts::PI)) / &pitch).f_cos()?,
        )?;
        let resolved = voiced_w.f_unsqueeze(1)?
            * self
                .centers_low
                .f_ge_tensor(&(&pitch * 0.65))?
                .f_to_kind(Kind::Float)?;
        let peaks = &resolved * phase.f_abs()?;
        let gaps = &resolved * (-&phase).f_relu()?;

        let n_low = self.basis_low.size()[0];
        let low_err = err_norm.f_narrow(1, 0, n_low)?;
        let envelope = low_err
            .f_transpose(1, 2)?
            .f_avg_pool1d([7], [1], [3], false, false)?
            .f_transpose(1, 2)?;

        let weighted = |val: &Tensor, w: &Tensor| -> Result<Tensor> {
            let ws = w.f_sum(Kind::Float)?;
            let flag = ws.f_gt(1e-6)?.f_to_kind(val.kind())?;
            Ok((val * w).f_sum(Kind::Float)? / ws.f_clamp_min(1e-6)? * flag)
        };

        let (hi_start, hi_len) = match self.mode {
            SpectralMode::V3 => (self.band_8_16_start, self.band_8_16_len),
            SpectralMode::V2 | SpectralMode::V25 => (self.band_6_16_start, self.band_6_16_len),
        };
        let hi_tgt = mel_t.f_narrow(1, hi_start, hi_len)?;
        let hi_err = err_norm.f_narrow(1, hi_start, hi_len)?;
        let diff_hi = self.band_norm(&(&hi_tgt + &hi_err))? - self.band_norm(&hi_tgt)?;
        let t_frames = voiced_w.size()[1];
        let pair_v = voiced_w
            .f_narrow(1, 1, t_frames - 1)?
            .f_minimum(&voiced_w.f_narrow(1, 0, t_frames - 1)?)?;

        let t_contrast = weighted(&(&low_err - &envelope).f_abs()?, &peaks)?;
        let t_interharm = weighted(&(&low_err - self.tol_1db).f_relu()?, &gaps)?;
        let t_delta = weighted(
            &err_norm
                .f_diff(1, -1, None::<&Tensor>, None::<&Tensor>)?
                .f_abs()?
                .f_mean_dim(&[1_i64][..], false, Kind::Float)?,
            &pair_v,
        )?;
        let t_hiss = weighted(&(&diff_hi - self.tol_1db).f_relu()?, &voiced_w)?;
        let t_unvoiced = weighted(&diff_hi.f_abs()?, &unvoiced_w)?;

        let mut total = Tensor::f_zeros([], (Kind::Float, dev))?;
        let mut stats = Vec::with_capacity(7);
        let weight_map: &[(&'static str, f64)] = match self.mode {
            SpectralMode::V2 => &Self::V2_WEIGHTS,
            SpectralMode::V25 => &Self::V25_WEIGHTS,
            SpectralMode::V3 => &Self::V3_WEIGHTS,
        };
        let weight_for = |key: &str| -> f64 {
            weight_map
                .iter()
                .find(|(k, _)| *k == key)
                .map_or(0.0, |(_, w)| *w)
        };
        for (name, val) in [
            ("contrast", &t_contrast),
            ("interharmonic", &t_interharm),
            ("delta", &t_delta),
            ("hiss_voiced", &t_hiss),
            ("unvoiced_hf", &t_unvoiced),
        ] {
            let w = weight_for(name);
            total = total + val.f_mul_scalar(w)?;
            stats.push((name, val.f_detach()?.f_double_value(&[])?));
        }
        if matches!(self.mode, SpectralMode::V25 | SpectralMode::V3) {
            let mid_tgt = mel_t.f_narrow(1, self.band_4_8_start, self.band_4_8_len)?;
            let mid_err = err_norm.f_narrow(1, self.band_4_8_start, self.band_4_8_len)?;
            let diff_mid = self.band_norm(&(&mid_tgt + &mid_err))? - self.band_norm(&mid_tgt)?;
            let t_band_4_8 = weighted(&diff_mid.f_abs()?, &active_f)?;

            let low_u_tgt = mel_t.f_narrow(1, self.band_low_unv_start, self.band_low_unv_len)?;
            let low_u_err = err_norm.f_narrow(1, self.band_low_unv_start, self.band_low_unv_len)?;
            let diff_low_u =
                self.band_norm(&(&low_u_tgt + &low_u_err))? - self.band_norm(&low_u_tgt)?;
            let t_whisper_low = weighted(&(&diff_low_u - self.tol_1db).f_relu()?, &unvoiced_w)?;

            for (name, val) in [("band_4_8k", &t_band_4_8), ("whisper_low", &t_whisper_low)] {
                let w = weight_for(name);
                total = total + val.f_mul_scalar(w)?;
                stats.push((name, val.f_detach()?.f_double_value(&[])?));
            }
        }
        let _ = self.std_scalar;
        Ok((total, stats))
    }
}
