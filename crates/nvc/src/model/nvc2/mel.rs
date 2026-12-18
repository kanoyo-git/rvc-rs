//! 44.1 kHz Slaney log-mel extractor, speaker-free harmonic comb, and 86.13 Hz log-RMS.

use anyhow::{Result, ensure};
use tch::{Device, Kind, Tensor};

use super::config::AudioConfig;

struct MelConfig {
    fft: i64,
    sample_rate: u32,
    mel_bins: i64,
    minimum: f64,
}

fn mel_filterbank(config: MelConfig, maximum: f64) -> Vec<f32> {
    let scale = 200.0 / 3.0;
    let logarithmic_start = 1000.0 / scale;
    let logarithmic_step = 6.4_f64.ln() / 27.0;
    let hz_to_mel = |hz: f64| {
        if hz >= 1000.0 {
            logarithmic_start + (hz / 1000.0).ln() / logarithmic_step
        } else {
            hz / scale
        }
    };
    let mel_to_hz = |mel: f64| {
        if mel >= logarithmic_start {
            1000.0 * (logarithmic_step * (mel - logarithmic_start)).exp()
        } else {
            mel * scale
        }
    };
    let first = hz_to_mel(config.minimum);
    let last = hz_to_mel(maximum);
    let delta = (last - first) / (config.mel_bins + 1) as f64;
    let edges: Vec<_> = (0..config.mel_bins + 2)
        .map(|i| mel_to_hz(first + i as f64 * delta))
        .collect();
    let bin_rate = f64::from(config.sample_rate) / config.fft as f64;
    edges
        .windows(3)
        .flat_map(|band| {
            let normalize = 2.0 / (band[2] - band[0]);
            (0..=config.fft / 2).map(move |i| {
                let frequency = i as f64 * bin_rate;
                let lower = (frequency - band[0]) / (band[1] - band[0]);
                let upper = (band[2] - frequency) / (band[2] - band[1]);
                let weight = lower.min(upper).max(0.0) as f32;
                (f64::from(weight) * normalize) as f32
            })
        })
        .collect()
}

/// log(10**(-42/20)): below -42 dB raw RMS we skip jitter so pauses keep exact level grounding.
const QUIET_LOG_RMS_THR: f64 = -4.835_428_696_840_776;

pub struct Nvc2MelExtractor {
    pub cfg: AudioConfig,
    pub mel_basis: Tensor,
    hann_window: Tensor,
    pub mel_centers_hz: Tensor,
    pub mel_mean: Tensor,
    pub mel_std: Tensor,
}

impl Nvc2MelExtractor {
    pub fn new(cfg: AudioConfig, device: Device) -> Result<Self> {
        let basis_vec = mel_filterbank(
            MelConfig {
                fft: cfg.n_fft,
                sample_rate: cfg.sr,
                mel_bins: cfg.n_mels,
                minimum: cfg.fmin,
            },
            cfg.fmax,
        );
        let n_bins = cfg.n_fft / 2 + 1;
        let mel_basis = Tensor::f_from_slice(&basis_vec)?
            .f_reshape([cfg.n_mels, n_bins])?
            .f_to_device(device)?;
        let window_device = if device == Device::Mps {
            Device::Cpu
        } else {
            device
        };
        let hann_window =
            Tensor::f_hann_window_periodic(cfg.win_size, true, (Kind::Float, Device::Cpu))?
                .f_to_device(window_device)?;

        let basis_sum = mel_basis
            .f_sum_dim_intlist(&[1_i64][..], true, Kind::Float)?
            .f_clamp_min(1e-12)?;
        let norm_b = mel_basis.f_div(&basis_sum)?;
        let grid = (Tensor::f_arange(n_bins, (Kind::Float, device))?
            * (f64::from(cfg.sr) / cfg.n_fft as f64))
            .f_to_kind(Kind::Float)?;
        let mel_centers_hz = norm_b.f_matmul(&grid)?;

        let (mel_mean, mel_std) = if cfg.mel_mean_128.len() as i64 == cfg.n_mels
            && cfg.mel_std_128.len() as i64 == cfg.n_mels
        {
            let m: Vec<f32> = cfg.mel_mean_128.iter().map(|&v| v as f32).collect();
            let s: Vec<f32> = cfg.mel_std_128.iter().map(|&v| (v as f32).max(1.0)).collect();
            (
                Tensor::f_from_slice(&m)?
                    .f_view([1, cfg.n_mels, 1])?
                    .f_to_device(device)?,
                Tensor::f_from_slice(&s)?
                    .f_view([1, cfg.n_mels, 1])?
                    .f_to_device(device)?,
            )
        } else {
            (
                Tensor::f_full([1, cfg.n_mels, 1], cfg.mel_mean, (Kind::Float, device))?,
                Tensor::f_full([1, cfg.n_mels, 1], cfg.mel_std.max(1.0), (Kind::Float, device))?,
            )
        };

        Ok(Self {
            cfg,
            mel_basis,
            hann_window,
            mel_centers_hz,
            mel_mean,
            mel_std,
        })
    }

    /// Returns raw natural log-mel `[B, n_mels, T]` (or `[n_mels, T]` if 1D input).
    pub fn forward(&self, wav_44: &Tensor) -> Result<Tensor> {
        let single = wav_44.dim() == 1;
        let mut wav = if single {
            wav_44.f_unsqueeze(0)?
        } else {
            wav_44.shallow_clone()
        }
        .f_to_kind(Kind::Float)?;
        let n_fft = self.cfg.n_fft;
        let hop = self.cfg.hop_size;
        let pad_l = (n_fft - hop) / 2;
        let pad_r = (n_fft - hop + 1) / 2;
        let n_samp = *wav.size().last().unwrap_or(&0);
        if n_samp <= pad_l.max(pad_r) {
            let need = pad_l.max(pad_r) + 1 - n_samp;
            wav = wav.f_constant_pad_nd([0, need])?;
        }
        let target_dev = wav.device();
        let wav = wav.f_to_device(self.hann_window.device())?;
        let y = wav
            .f_unsqueeze(1)?
            .f_reflection_pad1d([pad_l, pad_r])?
            .f_squeeze_dim(1)?;
        let spec = y.f_stft(
            n_fft,
            hop,
            self.cfg.win_size,
            Some(&self.hann_window),
            false,
            true,
            true,
            false,
        )?;
        let mag = spec
            .f_real()?
            .f_square()?
            .f_add(&spec.f_imag()?.f_square()?)?
            .f_sqrt()?
            .f_to_device(target_dev)?;
        let mel = self.mel_basis.f_to_device(target_dev)?.f_matmul(&mag)?;
        let log_mel = mel.f_clamp_min(1e-5)?.f_log()?;
        Ok(if single {
            log_mel.f_squeeze_dim(0)?
        } else {
            log_mel
        })
    }

    pub fn normalize(&self, log_mel: &Tensor) -> Result<Tensor> {
        let log_mel = log_mel.f_to_kind(Kind::Float)?;
        if log_mel.dim() == 2 {
            Ok((log_mel - self.mel_mean.f_squeeze_dim(0)?) / self.mel_std.f_squeeze_dim(0)?)
        } else {
            Ok((log_mel - &self.mel_mean) / &self.mel_std)
        }
    }

    pub fn denormalize(&self, norm_mel: &Tensor) -> Result<Tensor> {
        let norm_mel = norm_mel.f_to_kind(Kind::Float)?;
        if norm_mel.dim() == 2 {
            Ok(norm_mel * self.mel_std.f_squeeze_dim(0)? + self.mel_mean.f_squeeze_dim(0)?)
        } else {
            Ok(norm_mel * &self.mel_std + &self.mel_mean)
        }
    }
}

/// Deterministic speaker-free `[B, 128, T]` (or `[128, T]`) harmonic comb in `[0, 1]`.
pub fn build_harmonic_mel_comb(
    f0_86: &Tensor,
    vuv_86: &Tensor,
    mel_ext: &Nvc2MelExtractor,
) -> Result<Tensor> {
    let single = f0_86.dim() == 1;
    let f0 = if single {
        f0_86.f_unsqueeze(0)?
    } else {
        f0_86.shallow_clone()
    };
    let vuv = if vuv_86.dim() == 1 {
        vuv_86.f_unsqueeze(0)?
    } else {
        vuv_86.shallow_clone()
    };
    ensure!(
        f0.size() == vuv.size(),
        "f0_86 and vuv_86 shapes differ: {:?} vs {:?}",
        f0.size(),
        vuv.size()
    );

    let dev = f0.device();
    let cfg = &mel_ext.cfg;
    let df = f64::from(cfg.sr) / cfg.n_fft as f64;
    let n_bins = ((12_000.0 / df).floor() as i64) + 1;
    let grid = (Tensor::f_arange(n_bins, (Kind::Float, dev))? * df).f_view([1, n_bins, 1])?;

    let pitch = f0.f_to_kind(Kind::Float)?.f_clamp_min(40.0)?.f_unsqueeze(1)?;
    let k = (&grid / &pitch).f_round()?.f_clamp_min(1.0)?;
    let offset = &grid - &k * &pitch;
    let width = &grid * 0.005 + 18.0;
    let gauss = (&offset / &width)
        .f_square()?
        .f_mul_scalar(-0.5)?
        .f_exp()?;
    let decay = k.f_pow_tensor_scalar(-0.75)?;
    let ge_half = grid.f_ge_tensor(&(&pitch * 0.5))?.f_to_kind(Kind::Float)?;
    let comb = gauss * decay * ge_half;

    let basis = mel_ext.mel_basis.f_narrow(1, 0, n_bins)?.f_to_device(dev)?;
    let mel_comb = basis.f_matmul(&comb)?;
    let log_norm = (mel_comb.f_clamp_min(1e-6)?.f_log()?.f_clamp(-12.0, 0.0)? + 12.0) / 12.0;

    let voiced = ((vuv.f_to_kind(Kind::Float)? - 0.05) / 0.4).f_clamp(0.0, 1.0)?
        * f0.f_gt(40.0)?.f_to_kind(Kind::Float)?;
    let out = log_norm * voiced.f_unsqueeze(1)?;
    Ok(if single {
        out.f_squeeze_dim(0)?
    } else {
        out
    })
}

/// Extract smooth log-RMS aligned to 86.13 Hz mel grid, guarding quiet pauses from jitter.
pub fn extract_log_rms_86hz(
    wav_44: &Tensor,
    cfg: &AudioConfig,
    gain_jitter_db: f64,
) -> Result<Tensor> {
    let single = wav_44.dim() == 1;
    let mut wav = if single {
        wav_44.f_unsqueeze(0)?
    } else {
        wav_44.shallow_clone()
    }
    .f_to_kind(Kind::Float)?;
    let pad = (cfg.win_size - cfg.hop_size) / 2;
    let n_samp = *wav.size().last().unwrap_or(&0);
    if n_samp <= pad {
        wav = wav.f_constant_pad_nd([0, pad + 1 - n_samp])?;
    }
    let b = wav.size()[0];
    let dev = wav.device();
    let y = wav
        .f_unsqueeze(1)?
        .f_reflection_pad1d([pad, pad])?
        .f_squeeze_dim(1)?;
    let frames = y.f_unfold(-1, cfg.win_size, cfg.hop_size)?;
    let rms = (frames
        .f_square()?
        .f_mean_dim(&[-1_i64][..], false, Kind::Float)?
        + 1e-10)
        .f_sqrt()?;
    let mut log_rms = rms.f_log()?;

    if gain_jitter_db > 0.0 {
        let shift_db =
            Tensor::f_empty([b, 1], (Kind::Float, dev))?.f_uniform_(-gain_jitter_db, gain_jitter_db)?;
        let shift_log = shift_db * (10.0_f64.ln() / 20.0);
        let active = log_rms.f_ge(QUIET_LOG_RMS_THR)?;
        log_rms = (&log_rms + &shift_log).f_where_self(&active, &log_rms)?;
    }

    let rms_norm = (log_rms.f_clamp(-10.0, 0.0)? + 5.0) / 2.5;
    Ok(if single {
        rms_norm.f_squeeze_dim(0)?
    } else {
        rms_norm
    })
}
