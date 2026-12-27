//! Discriminator-free single-artist NVC v2 finetuning in <= 8 GB VRAM.

use std::collections::BTreeMap;
use std::ops::ControlFlow;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use clap::Args;
use rand::{Rng, SeedableRng, rngs::StdRng};
use serde::{Deserialize, Serialize};
use serde_json::json;
use tch::{Device, Kind, Tensor};

use super::bottleneck::InvBottleneck;
use super::cfm::Nvc2Cfm;
use super::config::{AudioConfig, ModelConfig, SpectralMode};
use super::content::{
    ArtistIndex, ContentExtractor, normalize_content, resample_content_to_mel,
};
use super::losses::{Nvc2SpectralLoss, energy_balanced_flow_loss};
use super::mel::{Nvc2MelExtractor, build_harmonic_mel_comb, extract_log_rms_86hz};
use super::perturb::gpu_timbre_perturb_with_degrade;
use super::pitch::{
    align_f0_vuv_to_mel, apply_f0_dropout, encode_f0_features, extract_full_f0_vuv,
    extract_full_f0_vuv_rmcpe,
};
use crate::audio;
use crate::catalog::{Embedder, Paths};
use crate::checkpoint::{
    Checkpoint,
    write::{self, Key, Value},
};
use crate::model::ema::Ema;
use crate::model::fcpe::Fcpe;
use crate::model::optimizer::{AdamW, clip_grad_norm};
use crate::model::precision::Precision;
use crate::model::rmvpe::Rmvpe;
use crate::model::weights::{self, Weights};
use crate::model::{FCPE_CHECKPOINT, PitchMethod};

#[derive(Args, Clone, Debug, Deserialize)]
#[serde(default)]
pub struct Request {
    /// Pretrained NVC v2 base checkpoint (.pt or .pth).
    #[arg(long)]
    pub pretrain: PathBuf,
    /// Single audio file or folder of dry artist recordings.
    #[arg(long)]
    pub input: PathBuf,
    /// Destination model checkpoint path (defaults to assets/weights/<name>.pth).
    #[arg(long)]
    pub output: Option<PathBuf>,
    /// Voice display/file name when --output is omitted.
    #[arg(long)]
    pub name: Option<String>,
    #[arg(long, default_value_t = 2500)]
    pub steps: usize,
    #[arg(long, default_value_t = 16)]
    pub batch_size: usize,
    #[arg(long, default_value_t = 1250)]
    pub save_every: usize,
    /// Optional trailing seconds held out from finetune and index building.
    #[arg(long, default_value_t = 0.0)]
    pub heldout_tail_sec: f64,
    #[arg(long, default_value_t = 1.5e-4)]
    pub lr: f64,
    #[arg(long, default_value = "auto")]
    pub device: String,
    /// Pitch extractor used during dataset preparation (`rmvpe` default or `rmcpe`).
    #[arg(long, value_enum, default_value_t = PitchMethod::Rmvpe)]
    pub f0_method: PitchMethod,
    #[arg(long, default_value_t = 2026)]
    pub seed: u64,
    /// Disable V3 finetune defaults (falls back to legacy V2 recipe without L2-SP or null CFG distill).
    #[arg(long, default_value_t = false)]
    pub no_v3_ft: bool,
    /// Automatically choose finetune step budget from audio duration (1500 / 2000 / 2500).
    #[arg(long, default_value_t = false)]
    pub auto_steps: bool,
    /// Decoupled L2-SP pull strength toward pretrain weights (`None` selects V3 default).
    #[arg(long)]
    pub l2sp_weight: Option<f64>,
    /// Fraction of batch items distilling pretrain null-speaker CFG prior (`None` selects 0.12 for V3).
    #[arg(long)]
    pub null_cfg_prob: Option<f64>,
    /// Pitch shift limit (+/- semitones) for content invariance (`None` selects 4.0 for V3).
    #[arg(long)]
    pub pitch_perturb: Option<f64>,
    /// Probability of acoustic degradation on perturbed items (`None` selects 0.35 for V3).
    #[arg(long)]
    pub degrade_prob: Option<f64>,
    /// Probability of short random F0 span dropout on conditioning inputs (`None` selects 0.12 for V3).
    #[arg(long)]
    pub f0_drop_prob: Option<f64>,
}

impl Default for Request {
    fn default() -> Self {
        Self {
            pretrain: PathBuf::new(),
            input: PathBuf::new(),
            output: None,
            name: None,
            steps: 2500,
            batch_size: 16,
            save_every: 1250,
            heldout_tail_sec: 0.0,
            lr: 1.5e-4,
            device: "auto".to_owned(),
            f0_method: PitchMethod::Rmvpe,
            seed: 2026,
            no_v3_ft: false,
            auto_steps: false,
            l2sp_weight: None,
            null_cfg_prob: None,
            pitch_perturb: None,
            degrade_prob: None,
            f0_drop_prob: None,
        }
    }
}

#[derive(Debug, Serialize)]
pub struct Report {
    pub model: PathBuf,
    pub steps: usize,
    pub peak_vram_mb: f64,
    pub elapsed_s: f64,
    pub final_flow_l1: f64,
}

struct PreparedDataset {
    train_wav_44: Vec<f32>,
    train_wav_16: Vec<f32>,
    f0_100: Vec<f32>,
    vuv_100: Vec<f32>,
    active_starts: Vec<usize>,
    target_f0_median_hz: f64,
    target_active_rms: f64,
}

pub fn run(
    paths: &Paths,
    request: Request,
    mut progress: impl FnMut(&str) -> ControlFlow<()>,
) -> Result<Report> {
    ensure!(request.steps >= 1, "finetune steps must be positive");
    ensure!(request.batch_size >= 1, "batch size must be positive");
    ensure!(request.save_every >= 1, "save_every must be positive");
    ensure!(
        request.lr.is_finite() && request.lr > 0.0,
        "learning rate must be positive"
    );
    ensure!(
        request.heldout_tail_sec.is_finite() && request.heldout_tail_sec >= 0.0,
        "heldout_tail_sec must be non-negative"
    );
    if let Some(w) = request.l2sp_weight {
        ensure!(w.is_finite() && w >= 0.0, "l2sp_weight must be non-negative");
    }
    if let Some(p) = request.null_cfg_prob {
        ensure!(
            p.is_finite() && (0.0..=1.0).contains(&p),
            "null_cfg_prob must be between 0 and 1"
        );
    }
    if let Some(pp) = request.pitch_perturb {
        ensure!(pp.is_finite() && pp >= 0.0, "pitch_perturb must be non-negative");
    }
    if let Some(dp) = request.degrade_prob {
        ensure!(
            dp.is_finite() && (0.0..=1.0).contains(&dp),
            "degrade_prob must be between 0 and 1"
        );
    }
    if let Some(fp) = request.f0_drop_prob {
        ensure!(
            fp.is_finite() && (0.0..=1.0).contains(&fp),
            "f0_drop_prob must be between 0 and 1"
        );
    }

    let pretrain_path = crate::assets::pretrain_if_known(paths, &request.pretrain, &mut progress)?;
    ensure!(
        pretrain_path.is_file(),
        "NVC v2 pretrain checkpoint not found: {}",
        request.pretrain.display()
    );
    let input_path = resolve_input_path(paths, &request.input);
    ensure!(
        input_path.exists(),
        "NVC v2 training audio not found: {}",
        request.input.display()
    );

    let voice_name = request
        .name
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .unwrap_or_else(|| {
            request
                .output
                .as_deref()
                .and_then(|p| p.file_stem())
                .and_then(|s| s.to_str())
                .or_else(|| input_path.file_stem().and_then(|s| s.to_str()))
                .unwrap_or("nvc2_voice")
                .to_owned()
        });
    let output_path = match &request.output {
        Some(out) => {
            if out.is_absolute() {
                out.clone()
            } else {
                paths.root.join(out)
            }
        }
        None => paths.weights.join(format!("{voice_name}.pth")),
    };

    ensure!(
        matches!(request.f0_method, PitchMethod::Rmvpe | PitchMethod::Rmcpe),
        "NVC training supports only rmvpe or rmcpe pitch extraction"
    );
    ensure!(
        progress("Preparing NVC assets").is_continue(),
        "finetune cancelled"
    );
    crate::assets::pitch(paths, request.f0_method, &mut progress)?;

    let device = weights::device(&request.device)?;
    let amp = match device {
        Device::Cuda(idx) if weights::cuda_profile(idx).is_some_and(|p| p.capability.0 >= 8) => {
            Precision::Bf16
        }
        _ => Precision::Fp32,
    };

    tch::manual_seed(request.seed as i64);
    let mut rng = StdRng::seed_from_u64(request.seed);

    let mut pre_ckpt = Checkpoint::open(&pretrain_path)?;
    ensure!(
        pre_ckpt.has("cfm") && pre_ckpt.has("bottleneck"),
        "{} is not an NVC v2 checkpoint",
        pretrain_path.display()
    );
    let audio_cfg = AudioConfig::from_json(
        &pre_ckpt
            .metadata("audio_cfg")?
            .context("pretrain missing audio_cfg")?,
    )?;
    let pre_mcfg = ModelConfig::from_json(
        &pre_ckpt
            .metadata("model_cfg")?
            .context("pretrain missing model_cfg")?,
    )?;
    let embedder: Embedder = serde_json::from_value(serde_json::Value::String(
        pre_mcfg.encoder_name.clone(),
    ))
    .context("unsupported NVC v2 embedder")?;
    let content_dir = embedder.install(paths, &mut progress)?;
    let bn_weights = Weights::new(pre_ckpt.weights(Some("bottleneck"), Device::Cpu)?);
    let bn_cpu_state = pre_ckpt.weights(Some("bottleneck"), Device::Cpu)?;
    let bottleneck = InvBottleneck::from_weights(bn_weights, &pre_mcfg, device)?;

    ensure!(
        progress("Analyzing artist recordings and F0").is_continue(),
        "finetune cancelled"
    );
    let rmvpe = Rmvpe::load(&paths.rmvpe.join("rmvpe.pt"), device, Kind::Float)?;
    let fcpe = if request.f0_method == PitchMethod::Rmcpe {
        Some(Fcpe::load(&paths.root.join(FCPE_CHECKPOINT), device)?)
    } else {
        None
    };
    let dataset = prepare_dataset(
        &input_path,
        &audio_cfg,
        request.heldout_tail_sec,
        &rmvpe,
        fcpe.as_ref(),
        device,
    )?;
    drop(fcpe);
    drop(rmvpe);

    let mel_ext = Nvc2MelExtractor::new(audio_cfg.clone(), device)?;
    let cfm_pre_weights = Weights::new(pre_ckpt.weights(Some("cfm"), Device::Cpu)?);
    let artist_mels_owned = if pre_mcfg.use_timbre_perceiver && !dataset.active_starts.is_empty() {
        let crop_44 = audio_cfg.crop_samples() as usize;
        let max_crops = dataset.active_starts.len().min(32);
        let stride = (dataset.active_starts.len() / max_crops).max(1);
        let mut crops = Vec::with_capacity(max_crops);
        for idx in (0..dataset.active_starts.len()).step_by(stride).take(max_crops) {
            let s = dataset.active_starts[idx];
            let end = (s + crop_44).min(dataset.train_wav_44.len());
            let mut buf = vec![0.0_f32; crop_44];
            let take = end.saturating_sub(s);
            buf[..take].copy_from_slice(&dataset.train_wav_44[s..s + take]);
            crops.push(Tensor::f_from_slice(&buf)?);
        }
        let wav_batch = Tensor::f_stack(&crops, 0)?.f_to_device(device)?;
        let raw_mel = tch::no_grad(|| mel_ext.forward(&wav_batch))?;
        let norm_mel = tch::no_grad(|| mel_ext.normalize(&raw_mel))?;
        let ref_mask = tch::no_grad(|| raw_mel.f_amax(&[1_i64][..], false)?.f_gt(-10.5))?;
        Some((norm_mel, ref_mask))
    } else {
        None
    };
    let cfm = Nvc2Cfm::from_pretrain_for_finetune_with_artist(
        cfm_pre_weights,
        &pre_mcfg,
        device,
        artist_mels_owned
            .as_ref()
            .map(|(m, mask)| (m, Some(mask))),
    )?;
    drop(artist_mels_owned);
    let ft_mcfg = cfm.cfg.clone();

    let train_sec = dataset.train_wav_44.len() as f64 / f64::from(audio_cfg.sr);
    let v3_ft = !request.no_v3_ft;
    let chosen_steps = if request.auto_steps {
        if train_sec <= 180.0 {
            1500
        } else if train_sec <= 360.0 {
            2000
        } else {
            2500
        }
    } else {
        request.steps
    };
    let l2sp_weight = request.l2sp_weight.unwrap_or_else(|| {
        if v3_ft {
            if train_sec < 300.0 {
                1.5 * (300.0 / train_sec.max(60.0))
            } else {
                0.5
            }
        } else {
            0.0
        }
    });
    let null_cfg_prob = request
        .null_cfg_prob
        .unwrap_or(if v3_ft { 0.12 } else { 0.0 });
    let pitch_lim = request
        .pitch_perturb
        .unwrap_or(if v3_ft { 4.0 } else { 0.0 });
    let pitch_prob = if pitch_lim > 0.0 { 0.15 } else { 0.0 };
    let degrade_prob = request
        .degrade_prob
        .unwrap_or(if v3_ft { 0.35 } else { 0.0 });
    let f0_drop_prob = request
        .f0_drop_prob
        .unwrap_or(if v3_ft { 0.12 } else { 0.0 });
    let perturb_prob = if v3_ft { 0.50 } else { 0.35 };
    let warp_range = if v3_ft { (0.76, 1.32) } else { (0.88, 1.14) };
    let eq_db = if v3_ft { 5.0 } else { 4.0 };
    let spectral_mode = if v3_ft { SpectralMode::V3 } else { SpectralMode::V2 };

    let ref_null_id = pre_mcfg.num_speakers;
    let ref_cfm = if null_cfg_prob > 0.0 {
        let ref_weights = Weights::new(pre_ckpt.weights(Some("cfm"), Device::Cpu)?);
        Some(Nvc2Cfm::from_weights(ref_weights, pre_mcfg.clone(), device)?)
    } else {
        None
    };

    let extractor = ContentExtractor::load(
        &content_dir,
        ft_mcfg.encoder_layer,
        Some(ft_mcfg.do_normalize),
        device,
    )?;
    let spectral = Nvc2SpectralLoss::new_with_mode(&mel_ext, spectral_mode)?;

    let is_spk_param = |name: &str| {
        name.starts_with("spk_emb.")
            || name == "baked_timbre_tokens"
            || name.starts_with("spk_to_tokens.")
    };
    let params = cfm.parameters();
    let mut spk_params = Vec::new();
    let mut other_params = Vec::new();
    let mut anchor_pairs = Vec::new();
    for (name, tensor) in params {
        if is_spk_param(&name) {
            spk_params.push((name, tensor));
        } else {
            if l2sp_weight > 0.0 {
                let anc = tensor.f_detach()?.f_to_kind(Kind::BFloat16)?.f_detach_copy()?;
                anchor_pairs.push((tensor.shallow_clone(), anc));
            }
            other_params.push((name, tensor));
        }
    }
    let spk_lr_mult = 5.0_f64;
    let min_lr = request.lr * 0.1;
    let warmup_steps = 100usize.min((chosen_steps / 4).max(1));
    let mut opt_spk = AdamW::new(spk_params, request.lr * spk_lr_mult, [0.9, 0.99], 1e-8)?;
    let mut opt_other = AdamW::new(other_params, request.lr, [0.9, 0.99], 1e-8)?;
    let mut ema = Ema::new(&cfm.parameters(), 0.995)?;

    let target_t = audio_cfg.crop_frames;
    let crop_44 = audio_cfg.crop_samples() as usize;
    let target_16_len = ((crop_44 as f64) * (f64::from(audio_cfg.analysis_sr) / f64::from(audio_cfg.sr)))
        .round() as usize;
    let target_f0_len = ((crop_44 as f64 / f64::from(audio_cfg.sr)) * 100.0).round().max(1.0) as usize;
    let silence_prob = 0.12_f64;
    let rms_dropout_prob = 0.20_f64;

    ensure!(
        progress(&format!(
            "NVC2 finetune | audio={train_sec:.1}s steps={chosen_steps} v3_ft={v3_ft} l2sp={l2sp_weight:.2} null_cfg={null_cfg_prob:.2} pitch=+/-{pitch_lim:.0}st deg={degrade_prob:.2} f0_drop={f0_drop_prob:.2} | f0_med={:.1}Hz active_rms={:.4}",
            dataset.target_f0_median_hz,
            dataset.target_active_rms
        ))
        .is_continue(),
        "finetune cancelled"
    );

    let mut peak_mb = current_vram_mb(device);
    let t_start = Instant::now();
    let mut running_l1 = 0.0_f64;
    let mut running_n = 0usize;
    let mut last_flow_l1 = 0.0_f64;
    let log_every = 50usize.min(chosen_steps.max(1));

    for step in 1..=chosen_steps {
        let lr_cur = cosine_warmup_lr(step - 1, chosen_steps, warmup_steps, request.lr, min_lr);
        opt_spk.set_learning_rate(lr_cur * spk_lr_mult);
        opt_other.set_learning_rate(lr_cur);

        let b = request.batch_size;
        let (mut wav_44, mut wav_16, valid_44, valid_16, valid_mel, mut f0_100, mut vuv_100) =
            sample_batch(
                &dataset,
                &audio_cfg,
                b,
                crop_44,
                target_16_len,
                target_f0_len,
                &mut rng,
                device,
            )?;

        inject_silence_batch(
            &mut wav_44,
            &mut wav_16,
            &valid_44,
            &valid_16,
            &mut f0_100,
            &mut vuv_100,
            &audio_cfg,
            silence_prob,
            &mut rng,
        )?;

        let (mel_target, rms_norm, f0_86, vuv_86, f0_feats, harm_mel, c_512, mel_mask) =
            tch::no_grad(|| -> Result<_> {
                let mel_target = mel_ext.normalize(&mel_ext.forward(&wav_44)?)?;
                let mut rms_norm = extract_log_rms_86hz(&wav_44, &audio_cfg, 4.0)?;
                let active_rms = rms_norm.f_gt(-1.8)?;
                let drop_mask = rms_norm
                    .f_rand_like()?
                    .f_lt(rms_dropout_prob)?
                    .f_logical_and(&active_rms)?;
                rms_norm = rms_norm
                    .f_zeros_like()?
                    .f_where_self(&drop_mask, &rms_norm)?;

                let (f0_86, vuv_86) =
                    align_f0_vuv_to_mel(&f0_100, &vuv_100, target_t, Some(&valid_mel), true)?;
                let (f0_in, vuv_in) =
                    apply_f0_dropout(&f0_86, &vuv_86, f0_drop_prob, &mut rng, 3, 10)?;
                let f0_feats = encode_f0_features(&f0_in, &vuv_in, ft_mcfg.f0_harmonics)?;
                let harm_mel = if ft_mcfg.use_harm_comb {
                    Some(build_harmonic_mel_comb(&f0_in, &vuv_in, &mel_ext)?)
                } else {
                    None
                };

                let pert_mask = Tensor::f_rand([b as i64], (Kind::Float, device))?.f_lt(perturb_prob)?;
                let wav_16_src = gpu_timbre_perturb_with_degrade(
                    &wav_16,
                    Some(&valid_16),
                    Some(&pert_mask),
                    warp_range,
                    eq_db,
                    (-pitch_lim, pitch_lim),
                    pitch_prob,
                    degrade_prob,
                )?;
                let (h50, m50) = extractor.forward(&wav_16_src, Some(&valid_16))?;
                let (h_in, act50) = normalize_content(
                    &h50,
                    &wav_16_src,
                    Some(&valid_16),
                    &m50,
                    &ft_mcfg.content_norm,
                    ft_mcfg.active_in_rms_db,
                )?;
                let (c50, _, _) = bottleneck.forward(&h_in, Some(&act50))?;
                let (c_512, mel_mask) =
                    resample_content_to_mel(&c50, &m50, target_t, Some(&valid_mel))?;
                Ok((
                    mel_target, rms_norm, f0_86, vuv_86, f0_feats, harm_mel, c_512, mel_mask,
                ))
            })?;

        let t_sample = Tensor::f_randn([b as i64], (Kind::Float, device))?.f_sigmoid()?;
        let eps = mel_target.f_randn_like()?;
        let t_view = t_sample.f_view([b as i64, 1, 1])?;
        let x_t: Tensor = (1.0 - &t_view) * &eps + &t_view * &mel_target;
        let mut u_tgt = (&mel_target - &eps).f_detach_copy()?;
        let mut sids = Tensor::f_zeros([b as i64], (Kind::Int64, device))?;
        let mut spec_mask = mel_mask.shallow_clone();
        if let Some(rcfm) = &ref_cfm
            && null_cfg_prob > 0.0
        {
            let mut null_flags: Vec<u8> = (0..b)
                .map(|_| u8::from(rng.random::<f64>() < null_cfg_prob))
                .collect();
            if b >= 2 && null_flags.iter().all(|&v| v != 0) {
                null_flags[0] = 0;
            }
            let null_indices: Vec<i64> = null_flags
                .iter()
                .enumerate()
                .filter_map(|(i, &flag)| (flag != 0).then_some(i as i64))
                .collect();
            if !null_indices.is_empty() {
                let idx_t = Tensor::f_from_slice(&null_indices)?.f_to_device(device)?;
                let null_mask = Tensor::f_from_slice(&null_flags)?
                    .f_to_kind(Kind::Bool)?
                    .f_to_device(device)?;
                sids = Tensor::f_ones([b as i64], (Kind::Int64, device))?
                    .f_where_self(&null_mask, &sids)?;
                spec_mask = mel_mask.f_logical_and(&null_mask.f_logical_not()?.f_unsqueeze(1)?)?;
                let v_ref_null = tch::no_grad(|| {
                    amp.run(|| {
                        let rn_idx = if rcfm.cfg.use_timbre_perceiver {
                            None
                        } else {
                            Some(Tensor::f_full(
                                [null_indices.len() as i64],
                                ref_null_id,
                                (Kind::Int64, device),
                            )?)
                        };
                        let hm_sub = harm_mel
                            .as_ref()
                            .map(|h| h.f_index_select(0, &idx_t))
                            .transpose()?;
                        rcfm.forward(
                            &x_t.f_index_select(0, &idx_t)?,
                            &t_sample.f_index_select(0, &idx_t)?,
                            &c_512.f_index_select(0, &idx_t)?,
                            &f0_feats.f_index_select(0, &idx_t)?,
                            &rms_norm.f_index_select(0, &idx_t)?,
                            rn_idx.as_ref(),
                            hm_sub.as_ref(),
                            Some(&mel_mask.f_index_select(0, &idx_t)?),
                        )
                    })
                })?;
                let _ = u_tgt.f_index_copy_(0, &idx_t, &v_ref_null.f_to_kind(u_tgt.kind())?)?;
            }
        }

        let v_pred = amp.run(|| {
            cfm.forward(
                &x_t,
                &t_sample,
                &c_512,
                &f0_feats,
                &rms_norm,
                Some(&sids),
                harm_mel.as_ref(),
                Some(&mel_mask),
            )
        })?;
        let (loss_flow, flow_l1) = energy_balanced_flow_loss(
            &v_pred,
            &u_tgt,
            &mel_mask,
            &mel_ext.mel_centers_hz,
            0.25,
            0.0,
            Some(&t_sample),
        )?;
        let (loss_spec, _spec_terms) = spectral.forward(
            &v_pred,
            &u_tgt,
            &mel_target,
            &t_sample,
            &spec_mask,
            &f0_86,
            &vuv_86,
        )?;
        let loss = loss_flow + loss_spec;
        ensure!(
            loss.f_isfinite()?.f_int64_value(&[])? != 0,
            "Non-finite NVC v2 finetune loss at step {step}"
        );

        let all_params: Vec<(String, Tensor)> = cfm.parameters();
        let leaves: Vec<&Tensor> = all_params.iter().map(|(_, t)| t).collect();
        let mut grads = Tensor::f_run_backward(&[&loss], &leaves, false, false)?;
        let _ = clip_grad_norm(&mut grads, 1.0)?;

        let mut spk_grads = Vec::new();
        let mut other_grads = Vec::new();
        for ((name, _), g) in all_params.iter().zip(grads) {
            if is_spk_param(name) {
                spk_grads.push(g);
            } else {
                other_grads.push(g);
            }
        }
        opt_spk.step(spk_grads)?;
        opt_other.step(other_grads)?;
        if !anchor_pairs.is_empty() {
            let alpha_sp = lr_cur * l2sp_weight;
            tch::no_grad(|| -> Result<()> {
                for (param, anc) in &anchor_pairs {
                    let delta = anc.f_to_kind(param.kind())? - param;
                    let _ = param.shallow_clone().f_add_(&(delta * alpha_sp))?;
                }
                Ok(())
            })?;
        }
        ema.update(&cfm.parameters())?;

        let l1_val = flow_l1.f_detach()?.f_double_value(&[])?;
        last_flow_l1 = l1_val;
        running_l1 += l1_val;
        running_n += 1;

        if step == 1 || step % log_every == 0 || step == chosen_steps {
            let avg_l1 = running_l1 / running_n.max(1) as f64;
            running_l1 = 0.0;
            running_n = 0;
            peak_mb = peak_mb.max(current_vram_mb(device));
            let msg = format!(
                "[NVC2 ft] step={step}/{chosen_steps} · flow_l1={avg_l1:.4} · vram={peak_mb:.0}MB · {:.0}s",
                t_start.elapsed().as_secs_f64()
            );
            ensure!(progress(&msg).is_continue(), "finetune cancelled");
        }

        if step % request.save_every == 0 && step < chosen_steps {
            let stem = output_path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("nvc2_voice");
            let mid_path = output_path.with_file_name(format!("{stem}_s{step:05}.pth"));
            save_finetuned_checkpoint(
                &mid_path,
                step,
                &audio_cfg,
                &ft_mcfg,
                &bn_cpu_state,
                &ema.weights(),
                None,
                dataset.target_f0_median_hz,
                dataset.target_active_rms,
                request.heldout_tail_sec,
                &pretrain_path,
                &voice_name,
                v3_ft,
                null_cfg_prob,
            )?;
        }
    }

    ensure!(
        progress("Building artist feature index").is_continue(),
        "finetune cancelled"
    );
    let artist_index = tch::no_grad(|| {
        ArtistIndex::build_from_wav_44(
            &dataset.train_wav_44,
            &extractor,
            &audio_cfg,
            ft_mcfg.active_in_rms_db,
            &ft_mcfg.content_norm,
            device,
        )
    })?;
    save_finetuned_checkpoint(
        &output_path,
        chosen_steps,
        &audio_cfg,
        &ft_mcfg,
        &bn_cpu_state,
        &ema.weights(),
        Some(&artist_index),
        dataset.target_f0_median_hz,
        dataset.target_active_rms,
        request.heldout_tail_sec,
        &pretrain_path,
        &voice_name,
        v3_ft,
        null_cfg_prob,
    )?;

    Ok(Report {
        model: output_path,
        steps: chosen_steps,
        peak_vram_mb: peak_mb.max(current_vram_mb(device)),
        elapsed_s: t_start.elapsed().as_secs_f64(),
        final_flow_l1: last_flow_l1,
    })
}

#[allow(clippy::too_many_arguments)]
fn save_finetuned_checkpoint(
    path: &Path,
    step: usize,
    audio_cfg: &AudioConfig,
    model_cfg: &ModelConfig,
    bottleneck: &std::collections::HashMap<String, Tensor>,
    cfm_ema: &[(String, Tensor)],
    artist_index: Option<&Tensor>,
    target_f0_median_hz: f64,
    target_active_rms: f64,
    heldout_tail_sec: f64,
    pretrain_path: &Path,
    voice_name: &str,
    v3_ft: bool,
    null_cfg_prob: f64,
) -> Result<()> {
    let mut bn_entries: Vec<(String, Tensor)> = bottleneck
        .iter()
        .map(|(k, v)| (k.clone(), v.shallow_clone()))
        .collect();
    bn_entries.sort_by(|(a, _), (b, _)| a.cmp(b));

    let cfm_entries: Vec<(String, Tensor)> = cfm_ema
        .iter()
        .map(|(k, v)| -> Result<(String, Tensor)> {
            Ok((
                k.clone(),
                v.f_detach()?.f_to_device(Device::Cpu)?.f_to_kind(Kind::Float)?,
            ))
        })
        .collect::<Result<_>>()?;

    let mut root = vec![
        ("step".into(), Value::Meta(json!(step))),
        ("audio_cfg".into(), Value::Meta(serde_json::to_value(audio_cfg)?)),
        ("model_cfg".into(), Value::Meta(serde_json::to_value(model_cfg)?)),
        ("bottleneck".into(), Value::tensors(bn_entries)),
        ("cfm".into(), Value::tensors(cfm_entries)),
        (
            "target_f0_median_hz".into(),
            Value::Meta(json!(target_f0_median_hz)),
        ),
        (
            "target_active_rms".into(),
            Value::Meta(json!(target_active_rms)),
        ),
        (
            "heldout_tail_sec".into(),
            Value::Meta(json!(heldout_tail_sec)),
        ),
        (
            "pretrain_path".into(),
            Value::Meta(json!(pretrain_path.to_string_lossy())),
        ),
        ("v3_ft".into(), Value::Meta(json!(v3_ft))),
        ("null_cfg_prob".into(), Value::Meta(json!(null_cfg_prob))),
        (
            "info".into(),
            Value::Meta(json!(format!(
                "{} · {voice_name}",
                if model_cfg.use_timbre_perceiver
                    || model_cfg.use_baked_timbre_tokens
                    || model_cfg.use_decoupled_adaln
                    || model_cfg.encoder_name.eq_ignore_ascii_case("mhubert147")
                {
                    "NVC v3"
                } else {
                    "NVC v2"
                }
            ))),
        ),
    ];
    if let Some(idx) = artist_index {
        root.push((Key::from("artist_index"), Value::Tensor(idx.shallow_clone())));
    }
    write::write(path, &Value::Dict(root), true)
}

fn resolve_input_path(paths: &Paths, p: &Path) -> PathBuf {
    if p.is_absolute() || p.exists() {
        p.to_path_buf()
    } else {
        paths.root.join(p)
    }
}

fn prepare_dataset(
    input: &Path,
    cfg: &AudioConfig,
    heldout_tail_sec: f64,
    rmvpe: &Rmvpe,
    fcpe: Option<&Fcpe>,
    device: Device,
) -> Result<PreparedDataset> {
    let mut train_wav_44 = if input.is_file() {
        audio::read_mono(input, cfg.sr)?
    } else {
        let files = audio::files(input, true)?;
        ensure!(
            !files.is_empty(),
            "no audio files found in {}",
            input.display()
        );
        let gap = vec![0.0_f32; cfg.sr as usize / 4];
        let mut combined = Vec::new();
        for (i, file) in files.iter().enumerate() {
            if i > 0 {
                combined.extend_from_slice(&gap);
            }
            combined.extend(audio::read_mono(file, cfg.sr)?);
        }
        combined
    };

    let crop_44 = cfg.crop_samples() as usize;
    if heldout_tail_sec > 0.0 {
        let tail_samples = (heldout_tail_sec * f64::from(cfg.sr)).round() as usize;
        let cut = (crop_44 * 2).max(train_wav_44.len().saturating_sub(tail_samples));
        train_wav_44.truncate(cut);
    }
    if train_wav_44.len() <= crop_44 {
        let min_len = crop_44 + 1;
        let orig = train_wav_44.clone();
        while train_wav_44.len() < min_len && !orig.is_empty() {
            train_wav_44.extend_from_slice(&orig);
        }
    }
    ensure!(
        train_wav_44.len() > crop_44,
        "training audio is too short after trimming ({} samples <= {crop_44})",
        train_wav_44.len()
    );

    let step = (cfg.sr as usize / 2).max(1);
    let mut active_starts = Vec::new();
    let mut active_rms_vals = Vec::new();
    let mut pos = 0usize;
    while pos < train_wav_44.len().saturating_sub(crop_44) {
        let seg = &train_wav_44[pos..pos + crop_44];
        let rms = (seg
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum::<f64>()
            / seg.len() as f64
            + 1e-12)
            .sqrt();
        let rms_db = 20.0 * rms.log10();
        if rms_db > -38.0 {
            active_starts.push(pos);
            active_rms_vals.push(rms);
        }
        pos += step;
    }
    if active_starts.is_empty() {
        active_starts.push(0);
    }

    let target_active_rms = if active_rms_vals.is_empty() {
        0.1
    } else {
        active_rms_vals.sort_by(f64::total_cmp);
        active_rms_vals[active_rms_vals.len() / 2]
    };

    let train_wav_16 = audio::resample(&train_wav_44, cfg.sr, cfg.analysis_sr);
    let (f0_t, vuv_t) = match fcpe {
        Some(fcpe) => extract_full_f0_vuv_rmcpe(rmvpe, fcpe, &train_wav_44, cfg.sr, device)?,
        None => extract_full_f0_vuv(rmvpe, &train_wav_44, cfg.sr, device)?,
    };
    let f0_100 = Vec::<f32>::try_from(f0_t.f_to_device(Device::Cpu)?)?;
    let vuv_100 = Vec::<f32>::try_from(vuv_t.f_to_device(Device::Cpu)?)?;

    let mut voiced_f0: Vec<f32> = f0_100.iter().copied().filter(|&hz| hz > 50.0).collect();
    let target_f0_median_hz = if voiced_f0.is_empty() {
        220.0
    } else {
        voiced_f0.sort_by(f32::total_cmp);
        f64::from(voiced_f0[voiced_f0.len() / 2])
    };

    let _ = BTreeMap::<i64, String>::new();
    Ok(PreparedDataset {
        train_wav_44,
        train_wav_16,
        f0_100,
        vuv_100,
        active_starts,
        target_f0_median_hz,
        target_active_rms,
    })
}

#[allow(clippy::too_many_arguments)]
fn sample_batch(
    ds: &PreparedDataset,
    cfg: &AudioConfig,
    batch_size: usize,
    crop_44: usize,
    target_16_len: usize,
    target_f0_len: usize,
    rng: &mut StdRng,
    device: Device,
) -> Result<(Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)> {
    let mut w44_all = Vec::with_capacity(batch_size * crop_44);
    let mut w16_all = Vec::with_capacity(batch_size * target_16_len);
    let mut f0_all = Vec::with_capacity(batch_size * target_f0_len);
    let mut vuv_all = Vec::with_capacity(batch_size * target_f0_len);

    let max_s44 = ds.train_wav_44.len().saturating_sub(crop_44);
    let max_s16 = ds.train_wav_16.len().saturating_sub(target_16_len);
    let jitter_max = (cfg.sr / 4) as i64;
    let ratio_16 = f64::from(cfg.analysis_sr) / f64::from(cfg.sr);

    for _ in 0..batch_size {
        let base = ds.active_starts[rng.random_range(0..ds.active_starts.len())];
        let jitter = rng.random_range(-jitter_max..=jitter_max);
        let s44 = (base as i64 + jitter).clamp(0, max_s44 as i64) as usize;
        w44_all.extend_from_slice(&ds.train_wav_44[s44..s44 + crop_44]);

        let s16 = ((s44 as f64 * ratio_16).round() as usize).min(max_s16);
        let avail16 = (ds.train_wav_16.len() - s16).min(target_16_len);
        w16_all.extend_from_slice(&ds.train_wav_16[s16..s16 + avail16]);
        if avail16 < target_16_len {
            w16_all.resize(w16_all.len() + (target_16_len - avail16), 0.0);
        }

        let s100 = ((s44 as f64 / f64::from(cfg.sr)) * 100.0).round() as usize;
        let avail100 = ds.f0_100.len().saturating_sub(s100).min(target_f0_len);
        if avail100 > 0 {
            f0_all.extend_from_slice(&ds.f0_100[s100..s100 + avail100]);
            vuv_all.extend_from_slice(&ds.vuv_100[s100..s100 + avail100]);
        }
        if avail100 < target_f0_len {
            let pad = target_f0_len - avail100;
            f0_all.resize(f0_all.len() + pad, 0.0);
            vuv_all.resize(vuv_all.len() + pad, 0.0);
        }
    }

    let b = batch_size as i64;
    let wav_44 = Tensor::f_from_slice(&w44_all)?
        .f_view([b, crop_44 as i64])?
        .f_to_device(device)?;
    let wav_16 = Tensor::f_from_slice(&w16_all)?
        .f_view([b, target_16_len as i64])?
        .f_to_device(device)?;
    let valid_44 = Tensor::f_full([b], crop_44 as i64, (Kind::Int64, device))?;
    let valid_16 = Tensor::f_full([b], target_16_len as i64, (Kind::Int64, device))?;
    let valid_mel = Tensor::f_full([b], cfg.crop_frames, (Kind::Int64, device))?;
    let f0_100 = Tensor::f_from_slice(&f0_all)?
        .f_view([b, target_f0_len as i64])?
        .f_to_device(device)?;
    let vuv_100 = Tensor::f_from_slice(&vuv_all)?
        .f_view([b, target_f0_len as i64])?
        .f_to_device(device)?;

    Ok((wav_44, wav_16, valid_44, valid_16, valid_mel, f0_100, vuv_100))
}

fn room_tone(length: i64, device: Device, amp: f64) -> Result<Tensor> {
    let white = Tensor::f_randn([length], (Kind::Float, device))?;
    if length < 2 {
        return Ok(white * amp);
    }
    let head = white.f_narrow(0, 0, 1)?;
    let tail = white.f_narrow(0, 1, length - 1)? * 0.65 + white.f_narrow(0, 0, length - 1)? * 0.35;
    Ok(Tensor::f_cat(&[head, tail], 0)? * amp)
}

#[allow(clippy::too_many_arguments)]
fn inject_silence_batch(
    wav_44: &mut Tensor,
    wav_16: &mut Tensor,
    valid_44: &Tensor,
    valid_16: &Tensor,
    f0_100: &mut Tensor,
    vuv_100: &mut Tensor,
    cfg: &AudioConfig,
    prob: f64,
    rng: &mut StdRng,
) -> Result<()> {
    let b = wav_44.size()[0];
    let dev = wav_44.device();
    let fade_44 = (0.015 * f64::from(cfg.sr)) as i64;
    let fade_16 = (0.015 * f64::from(cfg.analysis_sr)) as i64;
    let v44_list = Vec::<i64>::try_from(valid_44.f_to_device(Device::Cpu)?)?;
    let v16_list = Vec::<i64>::try_from(valid_16.f_to_device(Device::Cpu)?)?;

    for idx in 0..b {
        if rng.random::<f64>() >= prob {
            continue;
        }
        let v44 = v44_list[idx as usize];
        let v16 = v16_list[idx as usize];
        let u = rng.random::<f64>();
        if u < 0.40 || v44 < (1.5 * f64::from(cfg.sr)) as i64 {
            let _ = wav_44.f_select(0, idx)?.f_narrow(0, 0, v44)?.zero_();
            let _ = wav_16.f_select(0, idx)?.f_narrow(0, 0, v16)?.zero_();
            let _ = f0_100.f_select(0, idx)?.zero_();
            let _ = vuv_100.f_select(0, idx)?.zero_();
        } else if u < 0.70 {
            let db = rng.random_range(-78.0..-58.0);
            let amp = 10.0_f64.powf(db / 20.0);
            let rt44 = room_tone(v44, dev, amp)?;
            let rt16 = room_tone(v16, dev, amp)?;
            wav_44.f_select(0, idx)?.f_narrow(0, 0, v44)?.f_copy_(&rt44)?;
            wav_16.f_select(0, idx)?.f_narrow(0, 0, v16)?.f_copy_(&rt16)?;
            let _ = f0_100.f_select(0, idx)?.zero_();
            let _ = vuv_100.f_select(0, idx)?.zero_();
        } else {
            let span_sec = rng.random_range(0.35..1.20);
            let span_44 = (v44 - 2 * fade_44).min((span_sec * f64::from(cfg.sr)) as i64).max(1);
            let max_s44 = fade_44.max(v44 - span_44 - fade_44);
            let s44 = if max_s44 > fade_44 {
                rng.random_range(fade_44..=max_s44)
            } else {
                fade_44
            };
            let e44 = s44 + span_44;
            let amp = 10.0_f64.powf(rng.random_range(-80.0..-60.0) / 20.0);

            if fade_44 > 0 && s44 >= fade_44 {
                let cos_w = (Tensor::f_linspace(0.0, 0.5 * std::f64::consts::PI, fade_44, (Kind::Float, dev))?
                    .f_cos()?)
                    .f_square()?;
                let _ = wav_44
                    .f_select(0, idx)?
                    .f_narrow(0, s44 - fade_44, fade_44)?
                    .f_mul_(&cos_w)?;
            }
            let r_len = v44.min(e44 + fade_44) - e44;
            if r_len > 0 {
                let sin_w = (Tensor::f_linspace(0.0, 0.5 * std::f64::consts::PI, r_len, (Kind::Float, dev))?
                    .f_sin()?)
                    .f_square()?;
                let _ = wav_44
                    .f_select(0, idx)?
                    .f_narrow(0, e44, r_len)?
                    .f_mul_(&sin_w)?;
            }
            let rt44 = room_tone(span_44, dev, amp)?;
            wav_44.f_select(0, idx)?.f_narrow(0, s44, span_44)?.f_copy_(&rt44)?;

            let ratio = f64::from(cfg.analysis_sr) / f64::from(cfg.sr);
            let s16 = v16.min((s44 as f64 * ratio).round() as i64);
            let e16 = v16.min((e44 as f64 * ratio).round() as i64);
            if e16 > s16 {
                let f_l = fade_16.min(s16);
                if f_l > 0 {
                    let cos_w = (Tensor::f_linspace(0.0, 0.5 * std::f64::consts::PI, f_l, (Kind::Float, dev))?
                        .f_cos()?)
                        .f_square()?;
                    let _ = wav_16
                        .f_select(0, idx)?
                        .f_narrow(0, s16 - f_l, f_l)?
                        .f_mul_(&cos_w)?;
                }
                let f_r = fade_16.min(v16 - e16);
                if f_r > 0 {
                    let sin_w = (Tensor::f_linspace(0.0, 0.5 * std::f64::consts::PI, f_r, (Kind::Float, dev))?
                        .f_sin()?)
                        .f_square()?;
                    let _ = wav_16
                        .f_select(0, idx)?
                        .f_narrow(0, e16, f_r)?
                        .f_mul_(&sin_w)?;
                }
                let rt16 = room_tone(e16 - s16, dev, amp)?;
                wav_16
                    .f_select(0, idx)?
                    .f_narrow(0, s16, e16 - s16)?
                    .f_copy_(&rt16)?;
            }

            let t100_len = f0_100.size()[1];
            let s100 = t100_len.min(((s44 as f64 / f64::from(cfg.sr)) * 100.0).round() as i64);
            let e100 = t100_len.min(((e44 as f64 / f64::from(cfg.sr)) * 100.0).round() as i64);
            if e100 > s100 {
                let _ = f0_100.f_select(0, idx)?.f_narrow(0, s100, e100 - s100)?.zero_();
                let _ = vuv_100.f_select(0, idx)?.f_narrow(0, s100, e100 - s100)?.zero_();
            }
        }
    }
    Ok(())
}

fn cosine_warmup_lr(
    step: usize,
    total_steps: usize,
    warmup_steps: usize,
    max_lr: f64,
    min_lr: f64,
) -> f64 {
    if step < warmup_steps {
        return max_lr * ((step + 1) as f64) / (warmup_steps.max(1) as f64);
    }
    let span = total_steps.saturating_sub(warmup_steps).max(1) as f64;
    let progress = (((step - warmup_steps) as f64) / span).clamp(0.0, 1.0);
    min_lr + 0.5 * (max_lr - min_lr) * (1.0 + (std::f64::consts::PI * progress).cos())
}

fn current_vram_mb(device: Device) -> f64 {
    if matches!(device, Device::Cuda(_)) {
        weights::cuda_memory_used_mb().unwrap_or(0.0)
    } else {
        0.0
    }
}
