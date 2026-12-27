//! End-to-end 44.1 kHz zero-DSP NVC v2 voice conversion pipeline.

use std::cell::RefCell;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use serde_json::Value;
use tch::{Device, Kind, Tensor};

use super::bottleneck::InvBottleneck;
use super::cfm::Nvc2Cfm;
use super::config::{AudioConfig, ModelConfig, OdeSchedule};
use super::content::{ArtistIndex, ContentExtractor, normalize_content, resample_content_to_mel};
use super::mel::{Nvc2MelExtractor, build_harmonic_mel_comb, extract_log_rms_86hz};
use super::pitch::{
    F0InterpMode, align_f0_vuv_to_mel_with, encode_f0_features, extract_full_f0_vuv,
    extract_full_f0_vuv_fcpe, extract_full_f0_vuv_rmcpe,
};
use super::vocoder::{DecodeWindow, PcNsfHifiganGenerator, decode_context_trim};
use crate::audio;
use crate::catalog::{ModelInfo, Paths};
use crate::checkpoint::Checkpoint;
use crate::model::fcpe::Fcpe;
use crate::model::precision::Precision;
use crate::model::rmvpe::Rmvpe;
use crate::model::weights::{self, Weights};
use crate::model::{Audio, ConversionSettings, FCPE_CHECKPOINT, PitchMethod};

#[derive(Clone, Debug, Default)]
pub struct Nvc2Options {
    pub vocoder: Option<PathBuf>,
    pub ref_pretrain: Option<PathBuf>,
}

pub struct Nvc2Engine {
    pub info: ModelInfo,
    pub audio_cfg: AudioConfig,
    pub model_cfg: ModelConfig,
    pub target_f0_median_hz: f64,
    pub target_active_rms: f64,
    bottleneck: InvBottleneck,
    cfm: Nvc2Cfm,
    ref_cfm: Option<Nvc2Cfm>,
    artist_index: Option<ArtistIndex>,
    extractor: ContentExtractor,
    rmvpe: Rmvpe,
    fcpe_path: PathBuf,
    fcpe: RefCell<Option<Fcpe>>,
    mel_ext: Nvc2MelExtractor,
    vocoder: PcNsfHifiganGenerator,
    device: Device,
    amp_precision: Precision,
    speaker: i64,
    has_null_cfg_distill: bool,
}

impl Nvc2Engine {
    pub fn load(
        paths: &Paths,
        model_path: &Path,
        speaker: Option<i64>,
        settings: ConversionSettings,
        device: Device,
        options: &Nvc2Options,
    ) -> Result<Self> {
        settings.validate()?;
        tch::no_grad(|| {
            let mut ckpt = Checkpoint::open(model_path)?;
            let info = ModelInfo::from_checkpoint(&ckpt)?;
            ensure!(info.is_nvc2(), "{} is not an NVC v2 model", model_path.display());
            let speaker = info.speaker(speaker)?;

            let audio_json = ckpt
                .metadata("audio_cfg")?
                .context("NVC v2 checkpoint missing audio_cfg")?;
            let model_json = ckpt
                .metadata("model_cfg")?
                .context("NVC v2 checkpoint missing model_cfg")?;
            let audio_cfg = AudioConfig::from_json(&audio_json)?;
            let model_cfg = ModelConfig::from_json(&model_json)?;
            let target_f0_median_hz = ckpt
                .metadata("target_f0_median_hz")?
                .and_then(json_f64)
                .unwrap_or(220.0);
            let target_active_rms = ckpt
                .metadata("target_active_rms")?
                .and_then(json_f64)
                .unwrap_or(0.0);

            let bn_weights = Weights::new(ckpt.weights(Some("bottleneck"), Device::Cpu)?);
            let bottleneck = InvBottleneck::from_weights(bn_weights, &model_cfg, device)?;

            let cfm_weights = Weights::new(ckpt.weights(Some("cfm"), Device::Cpu)?);
            let cfm = Nvc2Cfm::from_weights(cfm_weights, model_cfg.clone(), device)?;
            let has_null_cfg_distill = ckpt
                .metadata("v3_ft")?
                .and_then(|v| v.as_bool())
                .unwrap_or(false)
                || ckpt
                    .metadata("null_cfg_prob")?
                    .and_then(json_f64)
                    .is_some_and(|p| p > 0.0);

            let env_override = ref_pretrain_env_override();
            let ref_cfm = if should_load_ref_pretrain(
                has_null_cfg_distill,
                options,
                env_override.as_deref(),
            ) {
                resolve_ref_pretrain(paths, model_path, &ckpt, options)?
                    .map(|ref_path| -> Result<Nvc2Cfm> {
                        let mut ref_ckpt = Checkpoint::open(&ref_path)?;
                        let ref_model_json = ref_ckpt
                            .metadata("model_cfg")?
                            .context("reference pretrain missing model_cfg")?;
                        let ref_cfg = ModelConfig::from_json(&ref_model_json)?;
                        let ref_weights = Weights::new(ref_ckpt.weights(Some("cfm"), Device::Cpu)?);
                        Nvc2Cfm::from_weights(ref_weights, ref_cfg, device)
                    })
                    .transpose()?
            } else {
                None
            };

            let artist_index = ckpt
                .tensor_field("artist_index", Device::Cpu)?
                .map(|t| ArtistIndex::from_tensor(&t, model_cfg.content_in_dim, device))
                .transpose()?;

            let content_dir = info
                .embedder
                .install(paths, |_| std::ops::ControlFlow::Continue(()))?;
            let extractor = ContentExtractor::load(
                &content_dir,
                model_cfg.encoder_layer,
                Some(model_cfg.do_normalize),
                device,
            )?;
            let rmvpe = Rmvpe::load(&paths.rmvpe.join("rmvpe.pt"), device, Kind::Float)?;
            let mel_ext = Nvc2MelExtractor::new(audio_cfg.clone(), device)?;
            let vocoder_dir = paths.resolve_nvc2_vocoder(options.vocoder.as_deref())?;
            let vocoder = PcNsfHifiganGenerator::load(&vocoder_dir, device)?;

            let amp_precision = match device {
                Device::Cuda(idx)
                    if weights::cuda_profile(idx).is_some_and(|p| p.capability.0 >= 8)
                        && settings.precision != crate::model::Precision::Fp32 =>
                {
                    Precision::Bf16
                }
                _ => Precision::Fp32,
            };

            Ok(Self {
                info,
                audio_cfg,
                model_cfg,
                target_f0_median_hz,
                target_active_rms,
                bottleneck,
                cfm,
                ref_cfm,
                artist_index,
                extractor,
                rmvpe,
                fcpe_path: paths.root.join(FCPE_CHECKPOINT),
                fcpe: RefCell::new(None),
                mel_ext,
                vocoder,
                device,
                amp_precision,
                speaker,
                has_null_cfg_distill,
            })
        })
    }

    pub fn rate(&self) -> u32 {
        self.audio_cfg.sr
    }

    pub fn has_ref_cfg(&self) -> bool {
        self.ref_cfm.is_some()
    }

    pub fn has_autonomous_cfg(&self) -> bool {
        self.has_null_cfg_distill
    }

    pub fn convert(
        &self,
        samples: &[f32],
        sample_rate: u32,
        settings: ConversionSettings,
        auto_register: bool,
    ) -> Result<Audio> {
        settings.validate()?;
        tch::no_grad(|| self.convert_inner(samples, sample_rate, settings, auto_register, 42))
    }

    fn encode_content_full(
        &self,
        wav_44: &[f32],
        f0_86_full: &Tensor,
        total_frames: i64,
        settings: ConversionSettings,
    ) -> Result<Tensor> {
        let mut wav_16_full =
            audio::resample(wav_44, self.audio_cfg.sr, self.audio_cfg.analysis_sr);
        if wav_16_full.len() < 400 {
            wav_16_full.resize(400, 0.0);
        }
        let n16 = wav_16_full.len();
        let t50_full = ((n16 - 400) / 320 + 1) as i64;
        let windows =
            plan_content_windows(n16, CONTENT_WIN_SAMPLES_16K, CONTENT_STRIDE_SAMPLES_16K);

        let (c50_full, m50_full) = if windows.len() == 1 {
            let w16_t = Tensor::f_from_slice(&wav_16_full)?
                .f_to_device(self.device)?
                .f_unsqueeze(0)?;
            let len16 = Tensor::f_from_slice(&[n16 as i64])?.f_to_device(self.device)?;
            let (h50, m50) = self.extractor.forward(&w16_t, Some(&len16))?;
            let (mut h_in, act50) = normalize_content(
                &h50,
                &w16_t,
                Some(&len16),
                &m50,
                &self.model_cfg.content_norm,
                self.model_cfg.active_in_rms_db,
            )?;
            if settings.index_rate > 0.0
                && let Some(index) = &self.artist_index
            {
                let t50 = h_in.size()[1];
                let vuv_50 = f0_86_full
                    .f_gt(30.0)?
                    .f_to_kind(Kind::Float)?
                    .f_unsqueeze(1)?
                    .f_upsample_linear1d([t50], false, None)?
                    .f_squeeze_dim(1)?;
                h_in = index.mix_with(
                    &h_in,
                    f64::from(settings.index_rate),
                    Some(&act50),
                    Some(&vuv_50),
                    f64::from(settings.protect),
                    0.45,
                    0.62,
                )?;
            }
            let (c50, _, _) = self.bottleneck.forward(&h_in, Some(&act50))?;
            (c50, m50)
        } else {
            let ov_50 =
                (((CONTENT_WIN_SAMPLES_16K - 400) / 320 + 1) - (CONTENT_STRIDE_SAMPLES_16K / 320))
                    as i64;
            let fade_idx = Tensor::f_arange(ov_50, (Kind::Float, self.device))? + 0.5;
            let fade_in = (fade_idx * (std::f64::consts::PI / ov_50 as f64))
                .f_cos()?
                .f_mul_scalar(-0.5)?
                .f_add_scalar(0.5)?;

            let mut c50_accum: Option<Tensor> = None;
            let mut c50_w_sum = Tensor::f_zeros([1, t50_full, 1], (Kind::Float, self.device))?;
            let mut m50_full: Option<Tensor> = None;

            for (idx, &(s16, e16)) in windows.iter().enumerate() {
                let seg_16 = &wav_16_full[s16..e16];
                let w16_t = Tensor::f_from_slice(seg_16)?
                    .f_to_device(self.device)?
                    .f_unsqueeze(0)?;
                let len16 = Tensor::f_from_slice(&[seg_16.len() as i64])?.f_to_device(self.device)?;
                let (h50_w, m50_w) = self.extractor.forward(&w16_t, Some(&len16))?;
                let (mut h_in_w, act50_w) = normalize_content(
                    &h50_w,
                    &w16_t,
                    Some(&len16),
                    &m50_w,
                    &self.model_cfg.content_norm,
                    self.model_cfg.active_in_rms_db,
                )?;
                let t50_w = h_in_w.size()[1];
                if settings.index_rate > 0.0
                    && let Some(index) = &self.artist_index
                {
                    let tf_usize = total_frames.max(1) as usize;
                    let f86_s = ((s16 * tf_usize) as f64 / n16 as f64).round() as i64;
                    let f86_s = f86_s.clamp(0, total_frames - 1);
                    let f86_e = (((e16 * tf_usize) as f64 / n16 as f64).round() as i64)
                        .clamp(f86_s + 1, total_frames);
                    let vuv_50_w = f0_86_full
                        .f_narrow(1, f86_s, f86_e - f86_s)?
                        .f_gt(30.0)?
                        .f_to_kind(Kind::Float)?
                        .f_unsqueeze(1)?
                        .f_upsample_linear1d([t50_w], false, None)?
                        .f_squeeze_dim(1)?;
                    h_in_w = index.mix_with(
                        &h_in_w,
                        f64::from(settings.index_rate),
                        Some(&act50_w),
                        Some(&vuv_50_w),
                        f64::from(settings.protect),
                        0.45,
                        0.62,
                    )?;
                }
                let (c50_w, _, _) = self.bottleneck.forward(&h_in_w, Some(&act50_w))?;
                let f_off = (s16 / 320) as i64;
                let cur_len = match &c50_accum {
                    Some(acc) => acc.size()[1],
                    None => {
                        let t_alloc = t50_full.max(f_off + t50_w);
                        let c_dim = c50_w.size()[2];
                        c50_accum = Some(Tensor::f_zeros(
                            [1, t_alloc, c_dim],
                            (Kind::Float, self.device),
                        )?);
                        if t_alloc > t50_full {
                            c50_w_sum =
                                Tensor::f_zeros([1, t_alloc, 1], (Kind::Float, self.device))?;
                        }
                        m50_full = Some(Tensor::f_zeros([1, t_alloc], (m50_w.kind(), self.device))?);
                        t_alloc
                    }
                };
                if f_off + t50_w > cur_len {
                    let extra = f_off + t50_w - cur_len;
                    let acc = c50_accum.take().expect("allocated on first iteration");
                    let c_dim = acc.size()[2];
                    let pad_acc = Tensor::f_zeros([1, extra, c_dim], (Kind::Float, self.device))?;
                    c50_accum = Some(Tensor::f_cat(&[acc, pad_acc], 1)?);
                    let pad_w = Tensor::f_zeros([1, extra, 1], (Kind::Float, self.device))?;
                    c50_w_sum = Tensor::f_cat(&[c50_w_sum, pad_w], 1)?;
                    let m_old = m50_full.take().expect("allocated on first iteration");
                    let pad_m = Tensor::f_zeros([1, extra], (m_old.kind(), self.device))?;
                    m50_full = Some(Tensor::f_cat(&[m_old, pad_m], 1)?);
                }

                let win_w = Tensor::f_ones([t50_w], (Kind::Float, self.device))?;
                let k_fade = ov_50.min((t50_w / 2).max(1));
                if idx > 0 {
                    let mut head = win_w.f_narrow(0, 0, k_fade)?;
                    let _ = head.f_mul_(&fade_in.f_narrow(0, 0, k_fade)?)?;
                }
                if idx + 1 < windows.len() {
                    let mut tail = win_w.f_narrow(0, t50_w - k_fade, k_fade)?;
                    let fade_out = fade_in
                        .f_narrow(0, 0, k_fade)?
                        .f_neg()?
                        .f_add_scalar(1.0)?;
                    let _ = tail.f_mul_(&fade_out)?;
                }
                let w_col = win_w.f_view([1, t50_w, 1])?;
                let acc = c50_accum.as_ref().expect("allocated");
                let mut acc_slice = acc.f_narrow(1, f_off, t50_w)?;
                let _ = acc_slice.f_add_(&(c50_w.f_to_kind(Kind::Float)? * &w_col))?;
                let mut w_slice = c50_w_sum.f_narrow(1, f_off, t50_w)?;
                let _ = w_slice.f_add_(&w_col)?;
                let m_acc = m50_full.as_ref().expect("allocated");
                let mut m_slice = m_acc.f_narrow(1, f_off, t50_w)?;
                let merged_m = m_slice.f_logical_or(&m50_w)?;
                let _ = m_slice.f_copy_(&merged_m);
            }
            let c50_acc = c50_accum.context("empty content windows")?;
            let m50_acc = m50_full.context("empty content mask")?;
            let c50 = c50_acc / c50_w_sum.f_clamp_min(1e-6)?;
            (c50, m50_acc)
        };

        let (c_512_full, _) = resample_content_to_mel(&c50_full, &m50_full, total_frames, None)?;
        Ok(c_512_full)
    }

    fn convert_inner(
        &self,
        samples: &[f32],
        sample_rate: u32,
        settings: ConversionSettings,
        auto_register: bool,
        seed: i64,
    ) -> Result<Audio> {
        let mut wav_44 = if sample_rate == self.audio_cfg.sr {
            samples.to_vec()
        } else {
            audio::resample(samples, sample_rate, self.audio_cfg.sr)
        };
        let orig_len = wav_44.len();
        ensure!(orig_len > 0, "input audio is empty");

        // Whisper-safe input RMS matching to artist training loudness if applicable.
        let rms_gain = compute_whisper_safe_rms_gain(
            &wav_44,
            self.audio_cfg.sr,
            self.target_active_rms,
            |scaled_probe| {
                let p16 =
                    audio::resample(scaled_probe, self.audio_cfg.sr, self.audio_cfg.analysis_sr);
                let sal = self.rmvpe.infer_salience(&p16)?;
                let (f0_p, vuv_p) = crate::model::rmvpe::decode_with_salience(&sal, 0.03)?;
                if f0_p.is_empty() {
                    return Ok(0.0);
                }
                let voiced = f0_p
                    .iter()
                    .zip(&vuv_p)
                    .filter(|&(&f0, &vuv)| f0 > 40.0 && vuv > 0.15)
                    .count();
                Ok(voiced as f64 / f0_p.len() as f64)
            },
        )?;
        if (rms_gain - 1.0).abs() > 1e-12 {
            let g = rms_gain as f32;
            for s in &mut wav_44 {
                *s *= g;
            }
        }

        let hop = self.audio_cfg.hop_size as usize;
        let rem = orig_len % hop;
        if rem > 0 {
            wav_44.resize(orig_len + (hop - rem), 0.0);
        }

        let (mut f0_100_full, vuv_100_full) = match settings.f0_method {
            PitchMethod::Fcpe => {
                ensure!(
                    self.fcpe_path.is_file(),
                    "FCPE weights not found at {}",
                    self.fcpe_path.display()
                );
                let mut cache = self.fcpe.borrow_mut();
                if cache.is_none() {
                    *cache = Some(Fcpe::load(&self.fcpe_path, self.device)?);
                }
                extract_full_f0_vuv_fcpe(
                    cache.as_ref().expect("fcpe initialized"),
                    &wav_44,
                    self.audio_cfg.sr,
                    self.device,
                )?
            }
            PitchMethod::Rmcpe => {
                ensure!(
                    self.fcpe_path.is_file(),
                    "FCPE weights required by RMCPE not found at {}",
                    self.fcpe_path.display()
                );
                let mut cache = self.fcpe.borrow_mut();
                if cache.is_none() {
                    *cache = Some(Fcpe::load(&self.fcpe_path, self.device)?);
                }
                extract_full_f0_vuv_rmcpe(
                    &self.rmvpe,
                    cache.as_ref().expect("fcpe initialized"),
                    &wav_44,
                    self.audio_cfg.sr,
                    self.device,
                )?
            }
            PitchMethod::Rmvpe => {
                extract_full_f0_vuv(&self.rmvpe, &wav_44, self.audio_cfg.sr, self.device)?
            }
        };

        let mut shift_st = f64::from(settings.pitch);
        if auto_register {
            let head_len = f0_100_full.size()[0].min(3000);
            let voiced = Vec::<f32>::try_from(
                f0_100_full
                    .f_narrow(0, 0, head_len)?
                    .f_to_device(Device::Cpu)?,
            )?;
            let mut vals: Vec<f32> = voiced.into_iter().filter(|&hz| hz > 40.0).collect();
            if vals.len() > 20 {
                vals.sort_by(f32::total_cmp);
                let src_med = f64::from(vals[vals.len() / 2]).max(40.0);
                let auto_st = (12.0 * (self.target_f0_median_hz / src_med).log2()).clamp(-12.0, 12.0);
                shift_st += auto_st;
            }
        }

        if shift_st.abs() > 1e-4 {
            let pitch_scale = (shift_st / 12.0).exp2();
            let shifted = (&f0_100_full * pitch_scale).f_clamp(40.0, 1200.0)?;
            let voiced_mask = f0_100_full.f_gt(30.0)?;
            f0_100_full = shifted.f_where_self(&voiced_mask, &f0_100_full)?;
        }

        let total_frames = (wav_44.len() / hop).max(1) as i64;
        let f0_offset = if self.vocoder.is_mini_nsf() { 0.0 } else { 0.07 };
        let f0_86_full_vuv = align_f0_vuv_to_mel_with(
            &f0_100_full.f_unsqueeze(0)?,
            &vuv_100_full.f_unsqueeze(0)?,
            total_frames,
            None,
            true,
            f0_offset,
            F0InterpMode::Loglin,
        )?;
        let (f0_86_full, vuv_86_full) = f0_86_full_vuv;
        let c_512_full =
            self.encode_content_full(&wav_44, &f0_86_full, total_frames, settings)?;
        let wav_44_full_t = Tensor::f_from_slice(&wav_44)?.f_to_device(self.device)?;
        let rms_norm_full =
            extract_log_rms_86hz(&wav_44_full_t, &self.audio_cfg, 0.0)?.f_unsqueeze(0)?;
        tch::manual_seed(seed);
        let eps_full = Tensor::f_randn(
            [1, self.audio_cfg.n_mels, total_frames + 16],
            (Kind::Float, self.device),
        )?;

        // Tapered CFG: defaults to 0.8 (6–9 kHz taper) when ref_cfm or null-CFG distillation is available, else 0.0.
        let effective_cfg = match settings.nvc2_cfg {
            Some(v) => f64::from(v),
            None if self.ref_cfm.is_some() || self.has_null_cfg_distill => 0.8,
            None => 0.0,
        };
        let cfg_tensor = if effective_cfg > 0.0 {
            let (lo_hz, hi_hz) = (6000.0_f64, 9000.0_f64);
            let taper = ((hi_hz - &self.mel_ext.mel_centers_hz) / (hi_hz - lo_hz).max(1.0))
                .f_clamp(0.0, 1.0)?
                * effective_cfg;
            Some(taper.f_view([1, self.audio_cfg.n_mels, 1])?)
        } else {
            None
        };

        let chunk_frames = ((6.0 * f64::from(self.audio_cfg.sr)) / hop as f64).round() as usize;
        let ov_frames = ((1.0 * f64::from(self.audio_cfg.sr)) / hop as f64).round() as usize;
        let chunk_samp = chunk_frames * hop;
        let stride_samp = (chunk_frames - ov_frames) * hop;

        let mel_accum =
            Tensor::f_zeros([self.audio_cfg.n_mels, total_frames], (Kind::Float, self.device))?;
        let mel_w = Tensor::f_zeros([1, total_frames], (Kind::Float, self.device))?;
        let spk_t = Tensor::f_from_slice(&[self.speaker])?
            .f_to_kind(Kind::Int64)?
            .f_to_device(self.device)?;

        let mut pos = 0usize;
        let mut chunk_idx = 0_i64;
        while pos < wav_44.len() {
            let end = wav_44.len().min(pos + chunk_samp);
            let mut seg_44 = wav_44[pos..end].to_vec();
            let min_tail = 8 * hop;
            if seg_44.len() < min_tail {
                seg_44.resize(min_tail, 0.0);
            }
            let n_frames = (seg_44.len() / hop) as i64;

            let f_start = (pos / hop) as i64;
            let f_avail = (total_frames.min(f_start + n_frames)) - f_start;
            let mut f0_86 = f0_86_full.f_narrow(1, f_start, f_avail)?;
            let mut vuv_86 = vuv_86_full.f_narrow(1, f_start, f_avail)?;
            let c_512_base = c_512_full.f_narrow(1, f_start, f_avail)?;
            let c_512 = if f_avail < n_frames {
                f0_86 = f0_86.f_constant_pad_nd([0, n_frames - f_avail])?;
                vuv_86 = vuv_86.f_constant_pad_nd([0, n_frames - f_avail])?;
                let c_dim = c_512_base.size()[2];
                let pad_c = Tensor::f_zeros(
                    [1, n_frames - f_avail, c_dim],
                    (c_512_base.kind(), self.device),
                )?;
                Tensor::f_cat(&[c_512_base, pad_c], 1)?
            } else {
                c_512_base
            };

            let rms_len = rms_norm_full.size()[1];
            let r_avail = (rms_len.min(f_start + n_frames)) - f_start;
            let rms_base = rms_norm_full.f_narrow(1, f_start, r_avail)?;
            let rms_norm = if r_avail < n_frames {
                let pad_rms =
                    Tensor::f_full([1, n_frames - r_avail], -2.0, (rms_base.kind(), self.device))?;
                Tensor::f_cat(&[rms_base, pad_rms], 1)?
            } else {
                rms_base
            };

            let f0_feats = encode_f0_features(&f0_86, &vuv_86, self.model_cfg.f0_harmonics)?;
            let harm_mel = if self.model_cfg.use_harm_comb {
                Some(build_harmonic_mel_comb(&f0_86, &vuv_86, &self.mel_ext)?)
            } else {
                None
            };
            let eps_chunk = eps_full.f_narrow(2, f_start, n_frames)?;

            let steps = usize::from(settings.nvc2_steps.max(1));
            let pred_mel = self.amp_precision.run(|| {
                self.cfm.sample(
                    &c_512,
                    &f0_feats,
                    &rms_norm,
                    Some(&spk_t),
                    harm_mel.as_ref(),
                    None,
                    steps,
                    settings.nvc2_ode_method,
                    OdeSchedule::FineEnd,
                    Some(seed + chunk_idx),
                    cfg_tensor.as_ref(),
                    1.0,
                    if cfg_tensor.is_some() {
                        self.ref_cfm.as_ref()
                    } else {
                        None
                    },
                    Some(&eps_chunk),
                )
            })?;
            let pred_log_mel = self
                .mel_ext
                .denormalize(&pred_mel.f_to_kind(Kind::Float)?)?
                .f_squeeze_dim(0)?;

            let f_end = total_frames.min(f_start + pred_log_mel.size()[1]);
            let use_f = f_end - f_start;
            let fade_f = ov_frames.min((use_f as usize) / 2);
            let mut weights_vec = vec![1.0_f32; use_f as usize];
            if pos > 0 && fade_f > 0 {
                let denom = (fade_f - 1).max(1) as f64;
                for (k, w) in weights_vec[..fade_f].iter_mut().enumerate() {
                    let ph = (k as f64 / denom) * 0.5 * std::f64::consts::PI;
                    *w = ph.sin().powi(2) as f32;
                }
            }
            if end < wav_44.len() && fade_f > 0 {
                let denom = (fade_f - 1).max(1) as f64;
                let tail_start = use_f as usize - fade_f;
                for (k, w) in weights_vec[tail_start..].iter_mut().enumerate() {
                    let ph = (k as f64 / denom) * 0.5 * std::f64::consts::PI;
                    *w = ph.cos().powi(2) as f32;
                }
            }
            let w_f = Tensor::f_from_slice(&weights_vec)?.f_to_device(self.device)?;
            let mut acc_slice = mel_accum.f_narrow(1, f_start, use_f)?;
            let mut w_slice = mel_w.f_narrow(1, f_start, use_f)?;
            let _ = acc_slice.f_add_(&(pred_log_mel.f_narrow(1, 0, use_f)? * w_f.f_unsqueeze(0)?))?;
            let _ = w_slice.f_add_(&w_f.f_unsqueeze(0)?)?;

            chunk_idx += 1;
            if end >= wav_44.len() {
                break;
            }
            pos += stride_samp;
        }

        let blended_mel = mel_accum / mel_w.f_clamp_min(1e-8)?;
        let f0_voc = f0_86_full.f_squeeze_dim(0)?;
        let mut res = decode_context_trim(
            &self.vocoder,
            &blended_mel,
            &f0_voc,
            DecodeWindow {
                sr: self.audio_cfg.sr,
                hop_size: hop as i64,
                core_sec: 6.0,
                ctx_frames: 16,
                xfade_ms: 15.0,
            },
        )?;
        res.truncate(orig_len);
        let rate_out = if settings.resample_sr == 0 || settings.resample_sr == self.audio_cfg.sr {
            self.audio_cfg.sr
        } else {
            res = audio::resample(&res, self.audio_cfg.sr, settings.resample_sr);
            settings.resample_sr
        };
        let pk = res.iter().fold(0.0_f32, |m, &s| m.max(s.abs()));
        if pk > 0.99 {
            let gain = 0.99 / pk;
            for s in &mut res {
                *s *= gain;
            }
        }
        ensure!(
            res.iter().all(|s| s.is_finite()),
            "NVC v2 generator produced a non-finite sample"
        );
        Ok(Audio {
            samples: res,
            rate: rate_out,
        })
    }
}

pub(super) const CONTENT_WIN_SAMPLES_16K: usize = 384_000;
pub(super) const CONTENT_STRIDE_SAMPLES_16K: usize = 352_000;

pub(super) fn plan_content_windows(
    n_samples_16k: usize,
    win_samples: usize,
    stride_samples: usize,
) -> Vec<(usize, usize)> {
    if n_samples_16k <= win_samples + 319 {
        return vec![(0, n_samples_16k)];
    }
    let mut windows = Vec::new();
    let mut pos16 = 0usize;
    while pos16 + win_samples + 319 < n_samples_16k {
        windows.push((pos16, pos16 + win_samples));
        pos16 += stride_samples;
    }
    let s_last = ((n_samples_16k - win_samples) / 320) * 320;
    windows.push((s_last, n_samples_16k));
    windows
}

pub(super) fn compute_whisper_safe_rms_gain<F>(
    wav_44: &[f32],
    sr: u32,
    target_active_rms: f64,
    probe_voiced_ratio: F,
) -> Result<f64>
where
    F: FnOnce(&[f32]) -> Result<f64>,
{
    let orig_len = wav_44.len();
    if target_active_rms <= 0.01 || orig_len == 0 {
        return Ok(1.0);
    }
    let win_n = (sr as usize / 2).max(1);
    let active_thr = 0.0018_f64;
    let mut active_rms = Vec::new();
    if orig_len >= win_n {
        for start in (0..=orig_len - win_n).step_by(win_n) {
            let rms = window_rms(&wav_44[start..start + win_n]);
            if rms > active_thr {
                active_rms.push(rms);
            }
        }
    } else {
        let rms = window_rms(wav_44);
        if rms > active_thr {
            active_rms.push(rms);
        }
    }
    if active_rms.is_empty() {
        return Ok(1.0);
    }
    active_rms.sort_by(f64::total_cmp);
    let n = active_rms.len();
    let med_rms = if n % 2 == 1 {
        active_rms[n / 2]
    } else {
        0.5 * (active_rms[n / 2 - 1] + active_rms[n / 2])
    };
    let mut max_g = 4.0_f64;
    if med_rms < 0.015 {
        let probe_len = orig_len.min(15 * sr as usize);
        let probe_44 = &wav_44[..probe_len];
        let probe_pk = probe_44
            .iter()
            .fold(0.0_f64, |m, &v| m.max(f64::from(v).abs()));
        let p_scale = (0.08 / med_rms.max(1e-5)).min(0.90 / probe_pk.max(1e-5)) as f32;
        let scaled_probe: Vec<f32> = probe_44.iter().map(|&s| s * p_scale).collect();
        let voiced_ratio = probe_voiced_ratio(&scaled_probe)?;
        // Cap quiet-input boost at 4x (+12 dB) so quiet speech / UVR noise floors stay controlled.
        max_g = if voiced_ratio < 0.18 { 2.0 } else { 4.0 };
    }
    let mut gain = (target_active_rms / med_rms).clamp(0.25, max_g);
    let pk = wav_44
        .iter()
        .fold(0.0_f64, |m, &v| m.max(f64::from(v).abs()));
    if pk > 1e-6 {
        gain = gain.min(0.98 / pk);
    }
    Ok(gain)
}

fn window_rms(samples: &[f32]) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let sq: f64 = samples.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
    (sq / samples.len() as f64).sqrt()
}

fn json_f64(v: Value) -> Option<f64> {
    v.as_f64().or_else(|| v.as_i64().map(|n| n as f64))
}

fn ref_pretrain_env_override() -> Option<String> {
    std::env::var_os("NVC_NVC2_REF_PRETRAIN")
        .or_else(|| std::env::var_os("RVC_NVC2_REF_PRETRAIN"))
        .map(|s| s.to_string_lossy().into_owned())
}

pub(super) fn should_load_ref_pretrain(
    has_null_cfg_distill: bool,
    options: &Nvc2Options,
    env_override: Option<&str>,
) -> bool {
    if options.ref_pretrain.is_some() {
        return true;
    }
    if let Some(trimmed) = env_override.map(str::trim).filter(|s| !s.is_empty()) {
        return !trimmed.eq_ignore_ascii_case("none") && !trimmed.eq_ignore_ascii_case("off");
    }
    !has_null_cfg_distill
}

pub(super) fn resolve_ref_pretrain(
    paths: &Paths,
    model_path: &Path,
    ckpt: &Checkpoint,
    options: &Nvc2Options,
) -> Result<Option<PathBuf>> {
    if let Some(req) = &options.ref_pretrain {
        let resolved = if req.is_file() {
            req.clone()
        } else {
            paths.root.join(req)
        };
        ensure!(
            resolved.is_file(),
            "NVC v2 reference pretrain not found: {}",
            req.display()
        );
        return Ok(Some(resolved));
    }
    if let Some(env_val) = std::env::var_os("NVC_NVC2_REF_PRETRAIN")
        .or_else(|| std::env::var_os("RVC_NVC2_REF_PRETRAIN"))
    {
        let text = env_val.to_string_lossy();
        let trimmed = text.trim();
        if trimmed.eq_ignore_ascii_case("none") || trimmed.eq_ignore_ascii_case("off") {
            return Ok(None);
        }
        if !trimmed.is_empty() {
            let p = Path::new(trimmed);
            let resolved = if p.is_file() {
                p.to_path_buf()
            } else {
                paths.root.join(p)
            };
            ensure!(
                resolved.is_file(),
                "NVC_NVC2_REF_PRETRAIN not found: {trimmed}"
            );
            return Ok(Some(resolved));
        }
    }
    if !ckpt.has("artist_index") {
        return Ok(None);
    }
    let Some(pre_val) = ckpt.metadata("pretrain_path")? else {
        return Ok(None);
    };
    let Some(pre_str) = pre_val.as_str().filter(|s| !s.is_empty()) else {
        return Ok(None);
    };
    let raw = Path::new(pre_str);
    let mut candidates = vec![paths.root.join(raw), raw.to_path_buf()];
    if let Some(parent) = model_path.parent() {
        candidates.push(parent.join(raw));
        if let Some(file_name) = raw.file_name() {
            candidates.push(parent.join(file_name));
        }
    }
    if let Some(file_name) = raw.file_name() {
        candidates.push(paths.root.join("assets/pretrained_nvc2").join(file_name));
    }
    let pre_norm = pre_str.replace('\\', "/");
    let file_str = raw.file_name().and_then(|s| s.to_str());
    if file_str == Some("ckpt_100000.pt") || pre_norm.contains("nvc3_v6_bn96_2view_ib15_100k") {
        candidates.push(paths.root.join("assets/pretrained_nvc2/nvc_v3.pt"));
    }
    if file_str == Some("ckpt_60000.pt") || pre_norm.contains("nvc2_full_440h") {
        candidates.push(paths.root.join("assets/pretrained_nvc2/nvc_v2.pt"));
    }
    if file_str == Some("ckpt_15000.pt") || pre_norm.contains("nvc25_440h_polish") {
        candidates.push(paths.root.join("assets/pretrained_nvc2/nvc_v2_5.pt"));
    }
    Ok(candidates.into_iter().find(|p| p.is_file()))
}
