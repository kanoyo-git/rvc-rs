use std::path::{Path, PathBuf};

use anyhow::Result;
use serde_json::json;
use tch::{Device, Kind, Tensor};

use super::Nvc2Options;
use super::bottleneck::InvBottleneck;
use super::cfm::Nvc2Cfm;
use super::config::{AudioConfig, CfgMode, ModelConfig, OdeMethod, OdeSchedule, SpectralMode};
use super::content::{
    ArtistIndex, ContentExtractor, compute_active_mask, normalize_content, resample_content_to_mel,
};
use super::losses::{Nvc2SpectralLoss, energy_balanced_flow_loss};
use super::mel::{Nvc2MelExtractor, build_harmonic_mel_comb, extract_log_rms_86hz};
use super::perturb::{
    gpu_acoustic_degrade, gpu_acoustic_degrade_kinds, gpu_formant_preserving_pitch_shift,
    gpu_pitch_shift, gpu_timbre_perturb, gpu_timbre_perturb_with_degrade,
};
use super::pipeline::{compute_whisper_safe_rms_gain, should_load_ref_pretrain};
use super::pitch::{
    F0InterpMode, align_f0_vuv_to_mel, align_f0_vuv_to_mel_with, apply_f0_dropout,
    encode_f0_features,
};
use super::vocoder::{DecodeWindow, PcNsfHifiganGenerator, decode_context_trim, interp_f0_uv};
use crate::catalog::{ModelInfo, Paths};
use crate::checkpoint::Checkpoint;
use crate::model::weights::Weights;

fn t(v: &[f32], shape: &[i64], dev: Device) -> Tensor {
    Tensor::f_from_slice(v)
        .unwrap()
        .f_reshape(shape)
        .unwrap()
        .f_to_device(dev)
        .unwrap()
}

#[test]
fn config_backward_compat_defaults() -> Result<()> {
    let pass8_m = ModelConfig::from_json(&json!({
        "encoder_name": "contentvec",
        "use_active_in": true,
        "num_speakers": 56
    }))?;
    assert_eq!(pass8_m.content_norm, "active_in");
    assert!(!pass8_m.use_bn_bottleneck);

    let pass9b_m = ModelConfig::from_json(&json!({
        "encoder_name": "contentvec",
        "content_norm": "frame_ln",
        "use_bn_bottleneck": true,
        "num_speakers": 603
    }))?;
    assert_eq!(pass9b_m.content_norm, "frame_ln");
    assert!(pass9b_m.use_bn_bottleneck);

    let bv_a = AudioConfig::from_json(&json!({ "fmax": 22050.0 }))?;
    assert_eq!(bv_a.vocoder_type, "bigvgan");
    Ok(())
}

#[test]
fn mel_harmonic_comb_and_log_rms_shapes_and_silence() -> Result<()> {
    let cfg = AudioConfig::default();
    let mel_ext = Nvc2MelExtractor::new(cfg.clone(), Device::Cpu)?;
    let wav = Tensor::f_zeros([2, 44_100], (Kind::Float, Device::Cpu))?;
    let mel = mel_ext.forward(&wav)?;
    assert_eq!(mel.size(), [2, 128, 86]);
    let norm = mel_ext.normalize(&mel)?;
    let round = mel_ext.denormalize(&norm)?;
    assert!(mel.f_allclose(&round, 1e-5, 1e-5, false)?);

    let rms = extract_log_rms_86hz(&wav, &cfg, 0.0)?;
    assert_eq!(rms.size(), [2, 86]);
    let rms_vals = Vec::<f32>::try_from(rms.f_view([-1])?)?;
    assert!(rms_vals.iter().all(|&v| (v + 2.0).abs() < 1e-5));

    let f0 = t(&vec![220.0; 172], &[2, 86], Device::Cpu);
    let mut vuv_vec = vec![0.9_f32; 172];
    for v in &mut vuv_vec[86..] {
        *v = 0.0;
    }
    let vuv = t(&vuv_vec, &[2, 86], Device::Cpu);
    let comb = build_harmonic_mel_comb(&f0, &vuv, &mel_ext)?;
    assert_eq!(comb.size(), [2, 128, 86]);
    let b0_max = comb.f_select(0, 0)?.f_max()?.f_double_value(&[])?;
    let b1_max = comb.f_select(0, 1)?.f_abs()?.f_max()?.f_double_value(&[])?;
    assert!(b0_max > 0.5 && b1_max == 0.0);

    let feats = encode_f0_features(&f0, &vuv, 8)?;
    assert_eq!(feats.size(), [2, 86, 19]);
    Ok(())
}

#[test]
fn interp_f0_uv_preserves_silence_and_interpolates_gaps() {
    let sample = [0.0, 200.0, 0.0, 0.0, 400.0, 0.0, 0.0, 0.0, 250.0, 0.0];
    assert_eq!(interp_f0_uv(&[0.0, 0.0, 0.0], None), vec![0.0, 0.0, 0.0]);
    // Default (raw0) keeps all unvoiced zeros intact.
    assert_eq!(interp_f0_uv(&sample, None), sample.to_vec());

    // Bounded gap (<= 2 frames) interpolates only interior short gaps.
    let short2 = interp_f0_uv(&sample, Some(2));
    assert_eq!(short2[0], 0.0);
    assert!((short2[2] - 200.0 * (1.0_f32 / 3.0).exp2()).abs() < 1e-3);
    assert!((short2[3] - 200.0 * (2.0_f32 / 3.0).exp2()).abs() < 1e-3);
    assert_eq!(short2[5], 0.0);
    assert_eq!(short2[6], 0.0);
    assert_eq!(short2[7], 0.0);
    assert_eq!(short2[9], 0.0);

    // Negative gap preserves legacy full interpolation across boundaries and long gaps.
    let interp = interp_f0_uv(&[0.0, 100.0, 0.0, 400.0, 0.0], Some(-1));
    assert!((interp[0] - 100.0).abs() < 1e-4);
    assert!((interp[2] - 200.0).abs() < 1e-4);
    assert!((interp[4] - 400.0).abs() < 1e-4);
}

#[test]
fn align_f0_and_resample_content_masks() -> Result<()> {
    let f0_100 = Tensor::f_full([2, 100], 220.0, (Kind::Float, Device::Cpu))?;
    let vuv_100 = Tensor::f_full([2, 100], 0.9, (Kind::Float, Device::Cpu))?;
    let vm = Tensor::f_from_slice(&[50_i64, 80])?;
    let (f0_86, vuv_86) = align_f0_vuv_to_mel(&f0_100, &vuv_100, 86, Some(&vm), true)?;
    assert_eq!(f0_86.size(), [2, 86]);
    assert_eq!(vuv_86.f_select(0, 0)?.f_select(0, 50)?.f_double_value(&[])?, 0.0);
    assert!(vuv_86.f_select(0, 1)?.f_select(0, 79)?.f_double_value(&[])? > 0.8);

    let feat_50 = Tensor::f_randn([2, 50, 16], (Kind::Float, Device::Cpu))?;
    let mut m50_v = vec![true; 100];
    for m in &mut m50_v[30..50] {
        *m = false;
    }
    let m50 = Tensor::f_from_slice(&m50_v)?.f_view([2, 50])?;
    let (c_86, mel_mask) = resample_content_to_mel(&feat_50, &m50, 86, Some(&vm))?;
    assert_eq!(c_86.size(), [2, 86, 16]);
    assert_eq!(
        c_86.f_select(0, 0)?
            .f_narrow(0, 50, 36)?
            .f_abs()?
            .f_max()?
            .f_double_value(&[])?,
        0.0
    );
    assert_eq!(mel_mask.f_select(0, 0)?.f_sum(Kind::Int64)?.f_int64_value(&[])?, 50);

    // Log-linear voiced interpolation vs nearest, and unvoiced boundary preservation
    let f0_ramp = Tensor::f_from_slice(&[0.0_f32, 100.0, 200.0, 400.0, 0.0])?;
    let vuv_ramp = Tensor::f_from_slice(&[0.0_f32, 0.9, 0.95, 0.9, 0.0])?;
    let (f0_ll, _) = align_f0_vuv_to_mel_with(&f0_ramp, &vuv_ramp, 4, None, true, 0.0, F0InterpMode::Loglin)?;
    let (f0_nr, _) = align_f0_vuv_to_mel_with(&f0_ramp, &vuv_ramp, 4, None, true, 0.5, F0InterpMode::Nearest)?;
    let vals_ll = Vec::<f32>::try_from(f0_ll)?;
    let vals_nr = Vec::<f32>::try_from(f0_nr)?;
    // Frame 1 position = 1 * 512*100/44100 = 1.160997 -> between idx 1 (100 Hz) and idx 2 (200 Hz)
    let exp_f1 = (100.0_f64.log2() + 0.16099773 * (200.0_f64.log2() - 100.0_f64.log2())).exp2() as f32;
    assert!((vals_ll[1] - exp_f1).abs() < 0.05, "vals_ll={vals_ll:?}");
    assert_eq!(vals_ll[0], 0.0);
    assert!((vals_nr[1] - 200.0).abs() < 1e-4, "vals_nr={vals_nr:?}");
    Ok(())
}

#[test]
fn perturb_and_spectral_loss_are_finite_and_differentiable() -> Result<()> {
    let cfg = AudioConfig::default();
    let mel_ext = Nvc2MelExtractor::new(cfg.clone(), Device::Cpu)?;
    let spectral = Nvc2SpectralLoss::new(&mel_ext)?;
    let w16 = Tensor::f_randn([2, 16_000], (Kind::Float, Device::Cpu))? * 0.2;
    let pert = gpu_timbre_perturb(&w16, None, None, (0.88, 1.14), 4.0)?;
    assert_eq!(pert.size(), [2, 16_000]);
    assert!(pert.f_isfinite()?.f_all()?.f_int64_value(&[])? != 0);

    let mel_t = Tensor::f_randn([2, 128, 32], (Kind::Float, Device::Cpu))?;
    let v_pred = Tensor::f_randn([2, 128, 32], (Kind::Float, Device::Cpu))?.f_set_requires_grad(true)?;
    let u_tgt = Tensor::f_randn([2, 128, 32], (Kind::Float, Device::Cpu))?;
    let t_vec = Tensor::f_from_slice(&[0.25_f32, 0.75])?;
    let mask = Tensor::f_ones([2, 32], (Kind::Bool, Device::Cpu))?;
    let f0 = Tensor::f_full([2, 32], 220.0, (Kind::Float, Device::Cpu))?;
    let sal = Tensor::f_full([2, 32], 0.9, (Kind::Float, Device::Cpu))?;

    let (fl, raw) =
        energy_balanced_flow_loss(&v_pred, &u_tgt, &mask, &mel_ext.mel_centers_hz, 0.25, 0.0, Some(&t_vec))?;
    let (sl, stats) = spectral.forward(&v_pred, &u_tgt, &mel_t, &t_vec, &mask, &f0, &sal)?;
    let total = fl + sl;
    assert!(raw.f_double_value(&[])?.is_finite());
    assert!(stats.iter().all(|(_, v)| v.is_finite()));
    let grads = Tensor::f_run_backward(&[&total], &[&v_pred], false, false)?;
    assert!(grads[0].f_isfinite()?.f_all()?.f_int64_value(&[])? != 0);
    Ok(())
}

#[test]
fn real_440h_checkpoint_parity_if_present() -> Result<()> {
    let work_dir = Path::new("/home/kanoyo/rvc_cfm_work");
    let ckpt_path = work_dir.join("runs/nvc2_full_440h_lovern_ft/artist_nvc2.pt");
    let pre_path = work_dir.join("runs/nvc2_full_440h/ckpt_60000.pt");
    let content_dir = work_dir.join("assets/contentvec");
    let pc25_dir = work_dir.join("vocoders/pc_nsf_hifigan_2025/pc_nsf_hifigan_44.1k_hop512_128bin_2025.02");
    let nsf24_dir = work_dir.join("vocoders/nsf_hifigan_2024/nsf_hifigan_44.1k_hop512_128bin_2024.02");
    if !ckpt_path.is_file() || !pre_path.is_file() || !content_dir.is_dir() {
        return Ok(());
    }

    let info_ft = ModelInfo::read(&ckpt_path)?;
    assert!(info_ft.is_nvc2());
    assert!(info_ft.embedded_index);
    assert_eq!(info_ft.speaker_count, 1);
    assert_eq!(info_ft.sample_rate, Some(44_100));

    let info_pre = ModelInfo::read(&pre_path)?;
    assert!(info_pre.is_nvc2());
    assert!(!info_pre.embedded_index);
    assert_eq!(info_pre.speaker_count, 603);

    let paths = Paths::new(Path::new("/home/kanoyo/Проекты/gem-rvc-rs"))?;
    let _ = paths;

    let mut ckpt = Checkpoint::open(&ckpt_path)?;
    let audio_cfg = AudioConfig::from_json(&ckpt.metadata("audio_cfg")?.unwrap())?;
    let model_cfg = ModelConfig::from_json(&ckpt.metadata("model_cfg")?.unwrap())?;
    let dev = if tch::Cuda::is_available() {
        Device::Cuda(0)
    } else {
        Device::Cpu
    };

    let bn = InvBottleneck::from_weights(
        Weights::new(ckpt.weights(Some("bottleneck"), Device::Cpu)?),
        &model_cfg,
        dev,
    )?;
    let cfm = Nvc2Cfm::from_weights(
        Weights::new(ckpt.weights(Some("cfm"), Device::Cpu)?),
        model_cfg.clone(),
        dev,
    )?;
    let mel_ext = Nvc2MelExtractor::new(audio_cfg.clone(), dev)?;

    let ext = ContentExtractor::load(&content_dir, model_cfg.encoder_layer, Some(model_cfg.do_normalize), dev)?;
    let wav16 = Tensor::f_randn([1, 16_000], (Kind::Float, dev))? * 0.1;
    let (h50, m50) = ext.forward(&wav16, None)?;
    assert_eq!(h50.size()[2], 768);
    let (h_in, act50) = normalize_content(&h50, &wav16, None, &m50, &model_cfg.content_norm, model_cfg.active_in_rms_db)?;
    let idx_t = ckpt.tensor_field("artist_index", Device::Cpu)?.unwrap();
    let idx = ArtistIndex::from_tensor(&idx_t, model_cfg.content_in_dim, dev)?;
    let mixed = idx.mix(&h_in, 0.75, Some(&act50))?;
    let (c50, _, _) = bn.forward(&mixed, Some(&act50))?;
    let (c86, _) = resample_content_to_mel(&c50, &m50, 86, None)?;

    let f0 = Tensor::f_full([1, 86], 220.0, (Kind::Float, dev))?;
    let vuv = Tensor::f_full([1, 86], 0.9, (Kind::Float, dev))?;
    let f0_feats = encode_f0_features(&f0, &vuv, model_cfg.f0_harmonics)?;
    let harm = build_harmonic_mel_comb(&f0, &vuv, &mel_ext)?;
    let rms = Tensor::f_full([1, 86], 0.0, (Kind::Float, dev))?;
    let spk = Tensor::f_zeros([1], (Kind::Int64, dev))?;
    let pred = cfm.sample(
        &c86,
        &f0_feats,
        &rms,
        Some(&spk),
        Some(&harm),
        None,
        4,
        OdeMethod::Midpoint,
        OdeSchedule::FineEnd,
        Some(42),
        None,
        1.0,
        None,
        None,
    )?;
    assert_eq!(pred.size(), [1, 128, 86]);
    assert!(pred.f_isfinite()?.f_all()?.f_int64_value(&[])? != 0);

    let log_mel = mel_ext.denormalize(&pred)?.f_squeeze_dim(0)?;
    for vdir in [&pc25_dir, &nsf24_dir] {
        if vdir.is_dir() {
            let voc = PcNsfHifiganGenerator::load(vdir, dev)?;
            let wav_out = decode_context_trim(
                &voc,
                &log_mel,
                &f0.f_squeeze_dim(0)?,
                DecodeWindow {
                    sr: audio_cfg.sr,
                    hop_size: audio_cfg.hop_size,
                    core_sec: 6.0,
                    ctx_frames: 16,
                    xfade_ms: 15.0,
                },
            )?;
            assert_eq!(wav_out.len(), 86 * 512);
            assert!(wav_out.iter().all(|s| s.is_finite()));
        }
    }
    Ok(())
}

#[test]
fn python_reference_parity_if_present() -> Result<()> {
    let ref_path = Path::new("/tmp/nvc2_rust_parity.pt");
    let work_dir = Path::new("/home/kanoyo/rvc_cfm_work");
    let ckpt_path = work_dir.join("runs/nvc2_full_440h_lovern_ft/artist_nvc2.pt");
    let pre_path = work_dir.join("runs/nvc2_full_440h/ckpt_60000.pt");
    let content_dir = work_dir.join("assets/contentvec");
    let pc25_dir =
        work_dir.join("vocoders/pc_nsf_hifigan_2025/pc_nsf_hifigan_44.1k_hop512_128bin_2025.02");
    if !ref_path.is_file() || !ckpt_path.is_file() || !pre_path.is_file() || !pc25_dir.is_dir() {
        return Ok(());
    }

    let dev = if tch::Cuda::is_available() {
        Device::Cuda(0)
    } else {
        Device::Cpu
    };
    let mut ref_ckpt = Checkpoint::open(ref_path)?;
    let refs = ref_ckpt.weights(None, dev)?;
    let max_err = |a: &Tensor, name: &str| -> Result<f64> {
        let b = refs.get(name).unwrap().f_to_kind(Kind::Float)?;
        Ok((a.f_to_kind(Kind::Float)? - b)
            .f_abs()?
            .f_max()?
            .f_double_value(&[])?)
    };

    let mut ft_ckpt = Checkpoint::open(&ckpt_path)?;
    let mut pre_ckpt = Checkpoint::open(&pre_path)?;
    let acfg = AudioConfig::from_json(&ft_ckpt.metadata("audio_cfg")?.unwrap())?;
    let mcfg = ModelConfig::from_json(&ft_ckpt.metadata("model_cfg")?.unwrap())?;
    let ref_mcfg = ModelConfig::from_json(&pre_ckpt.metadata("model_cfg")?.unwrap())?;

    let wav_44 = refs.get("wav_44").unwrap();
    let wav_16 = refs.get("wav_16").unwrap();
    let len16_short = refs.get("len16_short").unwrap();

    let mel_ext = Nvc2MelExtractor::new(acfg.clone(), dev)?;
    let raw_mel = mel_ext.forward(wav_44)?;
    let rms_norm = extract_log_rms_86hz(wav_44, &acfg, 0.0)?;
    let raw_mel_err = max_err(&raw_mel, "raw_mel")?;
    assert!(raw_mel_err < 1e-4, "raw_mel err={raw_mel_err}");
    let rms_norm_err = max_err(&rms_norm, "rms_norm")?;
    assert!(rms_norm_err < 1e-5, "rms_norm err={rms_norm_err}");

    let f0_100 = refs.get("f0_100").unwrap();
    let vuv_100 = refs.get("vuv_100").unwrap();
    let rmvpe = crate::model::rmvpe::Rmvpe::load(&work_dir.join("assets/rmvpe/rmvpe.pt"), dev, Kind::Float)?;
    let w16_cpu = Vec::<f32>::try_from(wav_16.f_view([-1])?.f_to_device(Device::Cpu)?)?;
    let sal = rmvpe.infer_salience(&w16_cpu)?;
    let (rust_f0_vec, rust_vuv_vec) = crate::model::rmvpe::decode_with_salience(&sal, 0.03)?;
    let rust_f0_100 = Tensor::f_from_slice(&rust_f0_vec)?.f_to_device(dev)?;
    let rust_vuv_100 = Tensor::f_from_slice(&rust_vuv_vec)?.f_to_device(dev)?;
    let vuv100_err = max_err(&rust_vuv_100, "vuv_100")?;
    assert!(vuv100_err < 1e-3, "vuv_100 err={vuv100_err}");
    let f0100_err = max_err(&rust_f0_100, "f0_100")?;
    assert!(f0100_err < 0.05, "f0_100 err={f0100_err}");

    let t_mel = raw_mel.size()[2];
    let (f0_86, vuv_86) = align_f0_vuv_to_mel_with(
        &f0_100.f_unsqueeze(0)?,
        &vuv_100.f_unsqueeze(0)?,
        t_mel,
        None,
        true,
        0.5,
        F0InterpMode::Nearest,
    )?;
    let f0_feats = encode_f0_features(&f0_86, &vuv_86, mcfg.f0_harmonics)?;
    let harm_mel = build_harmonic_mel_comb(&f0_86, &vuv_86, &mel_ext)?;
    let f086_err = max_err(&f0_86, "f0_86")?;
    assert!(f086_err < 1e-5, "f0_86 err={f086_err}");
    let vuv86_err = max_err(&vuv_86, "vuv_86")?;
    assert!(vuv86_err < 1e-5, "vuv_86 err={vuv86_err}");
    let f0_feats_err = max_err(&f0_feats, "f0_feats")?;
    assert!(f0_feats_err < 1e-5, "f0_feats err={f0_feats_err}");
    let harm_mel_err = max_err(&harm_mel, "harm_mel")?;
    assert!(harm_mel_err < 1e-5, "harm_mel err={harm_mel_err}");

    let ext = ContentExtractor::load_fp32(&content_dir, mcfg.encoder_layer, Some(mcfg.do_normalize), dev)?;
    let (h50, m50) = ext.forward(wav_16, None)?;
    assert!(max_err(&h50, "h50")? < 5e-4, "h50 err={}", max_err(&h50, "h50")?);
    let (h50_masked, m50_masked) = ext.forward(wav_16, Some(len16_short))?;
    assert_eq!(
        m50_masked.f_to_kind(Kind::Uint8)?,
        *refs.get("m50_masked").unwrap()
    );
    assert!(max_err(&h50_masked, "h50_masked")? < 5e-4, "h50_masked err={}", max_err(&h50_masked, "h50_masked")?);

    let (h_in, act50) = normalize_content(&h50, wav_16, None, &m50, &mcfg.content_norm, mcfg.active_in_rms_db)?;
    assert_eq!(act50.f_to_kind(Kind::Uint8)?, *refs.get("act50").unwrap());
    let h_in_err = max_err(&h_in, "h_in")?;
    assert!(h_in_err < 5e-4, "h_in err={h_in_err}");

    let idx_t = ft_ckpt.tensor_field("artist_index", Device::Cpu)?.unwrap();
    let idx = ArtistIndex::from_tensor(&idx_t, mcfg.content_in_dim, dev)?;
    let h_in_ref = refs.get("h_in").unwrap();
    let act50_ref = refs.get("act50").unwrap().f_to_kind(Kind::Bool)?;
    let h_mix = idx.mix(h_in_ref, 0.75, Some(&act50_ref))?;
    assert!(max_err(&h_mix, "h_mix")? < 5e-4, "h_mix err={}", max_err(&h_mix, "h_mix")?);

    let bn = InvBottleneck::from_weights(
        Weights::new(ft_ckpt.weights(Some("bottleneck"), Device::Cpu)?),
        &mcfg,
        dev,
    )?;
    let (c50, _, _) = bn.forward(refs.get("h_mix").unwrap(), Some(&act50_ref))?;
    assert!(max_err(&c50, "c50")? < 1e-4, "c50 err={}", max_err(&c50, "c50")?);
    let (c_512, _) = resample_content_to_mel(&c50, &m50, t_mel, None)?;
    assert!(max_err(&c_512, "c_512")? < 1e-4, "c_512 err={}", max_err(&c_512, "c_512")?);

    let cfm = Nvc2Cfm::from_weights(Weights::new(ft_ckpt.weights(Some("cfm"), Device::Cpu)?), mcfg.clone(), dev)?;
    let ref_cfm = Nvc2Cfm::from_weights(Weights::new(pre_ckpt.weights(Some("cfm"), Device::Cpu)?), ref_mcfg, dev)?;

    let x0 = refs.get("x0").unwrap();
    let t0 = Tensor::f_from_slice(&[0.35_f32])?.f_to_device(dev)?;
    let spk = Tensor::f_zeros([1], (Kind::Int64, dev))?;
    let v_pred = cfm.forward(
        x0,
        &t0,
        refs.get("c_512").unwrap(),
        refs.get("f0_feats").unwrap(),
        refs.get("rms_norm").unwrap(),
        Some(&spk),
        Some(refs.get("harm_mel").unwrap()),
        None,
    )?;
    assert!(max_err(&v_pred, "v_pred")? < 2e-4, "v_pred err={}", max_err(&v_pred, "v_pred")?);

    let taper = ((&mel_ext.mel_centers_hz * -1.0 + 9000.0) / 3000.0)
        .f_clamp(0.0, 1.0)?
        .f_mul_scalar(0.8)?
        .f_view([1, 128, 1])?;
    let ode_out = cfm.sample(
        refs.get("c_512").unwrap(),
        refs.get("f0_feats").unwrap(),
        refs.get("rms_norm").unwrap(),
        Some(&spk),
        Some(refs.get("harm_mel").unwrap()),
        None,
        12,
        OdeMethod::Midpoint,
        OdeSchedule::FineEnd,
        None,
        Some(&taper),
        1.0,
        Some(&ref_cfm),
        Some(x0),
    )?;
    assert!(max_err(&ode_out, "ode_out")? < 5e-4, "ode_out err={}", max_err(&ode_out, "ode_out")?);

    let pc25 = PcNsfHifiganGenerator::load(&pc25_dir, dev)?;
    let log_mel = mel_ext.denormalize(refs.get("ode_out").unwrap())?;
    let f0_v = interp_f0_uv(
        &Vec::<f32>::try_from(refs.get("f0_86").unwrap().f_view([-1])?.f_to_device(Device::Cpu)?)?,
        Some(-1),
    );
    let f0_t = Tensor::f_from_slice(&f0_v)?.f_view([1, -1])?.f_to_device(dev)?;
    let wav_pc25 = pc25.forward(&log_mel, &f0_t)?.f_squeeze_dim(1)?;
    let wav_pc25_max = max_err(&wav_pc25, "wav_pc25")?;
    let wav_pc25_rms = (wav_pc25 - refs.get("wav_pc25").unwrap())
        .f_square()?
        .f_mean(Kind::Float)?
        .f_sqrt()?
        .f_double_value(&[])?;
    assert!(wav_pc25_rms < 3e-4, "wav_pc25 rms={wav_pc25_rms}");
    assert!(wav_pc25_max < 1e-2, "wav_pc25 max={wav_pc25_max}");

    let norm_mel = mel_ext.normalize(refs.get("raw_mel").unwrap())?;
    let mask_t = Tensor::f_ones([1, t_mel], (Kind::Bool, dev))?;
    let spec_loss = Nvc2SpectralLoss::new(&mel_ext)?;
    let (l_flow, l_raw) = energy_balanced_flow_loss(
        refs.get("v_pred").unwrap(),
        &(norm_mel.shallow_clone() - x0),
        &mask_t,
        &mel_ext.mel_centers_hz,
        0.25,
        0.0,
        Some(&t0),
    )?;
    let (l_spec, _) = spec_loss.forward(
        refs.get("v_pred").unwrap(),
        &(norm_mel.shallow_clone() - x0),
        &norm_mel,
        &t0,
        &mask_t,
        refs.get("f0_86").unwrap(),
        refs.get("vuv_86").unwrap(),
    )?;
    let l_flow_err = (l_flow.f_double_value(&[])? - refs.get("l_flow").unwrap().f_double_value(&[])?).abs();
    assert!(l_flow_err < 1e-4, "l_flow err={l_flow_err}");
    let l_raw_err = (l_raw.f_double_value(&[])? - refs.get("l_raw").unwrap().f_double_value(&[])?).abs();
    assert!(l_raw_err < 1e-4, "l_raw err={l_raw_err}");
    let l_spec_err = (l_spec.f_double_value(&[])? - refs.get("l_spec").unwrap().f_double_value(&[])?).abs();
    assert!(l_spec_err < 1e-4, "l_spec err={l_spec_err}");

    Ok(())
}

#[test]
fn config_accepts_v3_metadata_fields_and_rejects_unsupported_flags() -> Result<()> {
    let ok_cfg = ModelConfig::from_json(&json!({
        "content_norm": "frame_ln",
        "use_bn_bottleneck": true,
        "num_speakers": 1,
        "use_spk_norm": false,
        "use_cond_film": false,
        "grad_checkpoint": true
    }))?;
    assert!(!ok_cfg.use_spk_norm);
    assert!(!ok_cfg.use_cond_film);
    assert!(ok_cfg.grad_checkpoint);

    assert!(
        ModelConfig::from_json(&json!({
            "use_spk_norm": true,
            "num_speakers": 1
        }))
        .is_err()
    );
    let film_cfg = ModelConfig::from_json(&json!({
        "use_cond_film": true,
        "num_speakers": 1
    }))?;
    assert!(film_cfg.use_cond_film);
    Ok(())
}

#[test]
fn cfm_none_spk_uses_null_token() -> Result<()> {
    tch::manual_seed(77);
    let dev = Device::Cpu;
    let cfg = ModelConfig {
        content_dim: 16,
        use_harm_comb: false,
        f0_harmonics: 2,
        f0_embed_dim: 4,
        rms_embed_dim: 4,
        model_dim: 16,
        num_heads: 2,
        convnext_layers: 1,
        convnext_kernel: 3,
        convnext_mult: 2,
        dit_layers: 2,
        ffn_hidden: 32,
        adaln_bottleneck: 8,
        n_mels: 8,
        num_speakers: 3,
        ..ModelConfig::default()
    };
    let d = cfg.model_dim;
    let ab = cfg.adaln_bottleneck;
    let rk = |shape: &[i64]| -> Result<Tensor> {
        Ok(Tensor::f_randn(shape, (Kind::Float, dev))? * 0.05)
    };
    let ones = |shape: &[i64]| -> Result<Tensor> { Ok(Tensor::f_ones(shape, (Kind::Float, dev))?) };
    let zeros = |shape: &[i64]| -> Result<Tensor> { Ok(Tensor::f_zeros(shape, (Kind::Float, dev))?) };

    let mut spk_rows = vec![1.0_f32; (cfg.num_speakers * d) as usize];
    for (r, val) in [0.5_f32, 1.5_f32, 2.5_f32].into_iter().enumerate() {
        for c in 0..(d as usize) {
            spk_rows[r * d as usize + c] = val;
        }
    }
    spk_rows.extend(std::iter::repeat_n(-3.0_f32, d as usize));
    let spk_emb = Tensor::f_from_slice(&spk_rows)?.f_view([cfg.num_speakers + 1, d])?;

    let mut map = std::collections::HashMap::new();
    map.insert("f0_proj.weight".to_owned(), rk(&[4, 3 + 2 * cfg.f0_harmonics])?);
    map.insert("f0_proj.bias".to_owned(), zeros(&[4])?);
    map.insert("rms_proj.weight".to_owned(), rk(&[4, 1])?);
    map.insert("rms_proj.bias".to_owned(), zeros(&[4])?);
    map.insert("cond_in.weight".to_owned(), rk(&[d, cfg.content_dim + 8])?);
    map.insert("cond_in.bias".to_owned(), zeros(&[d])?);
    for i in 0..cfg.convnext_layers {
        let p = format!("cond_blocks.{i}");
        map.insert(format!("{p}.gamma"), ones(&[d])?);
        map.insert(format!("{p}.dwconv.weight"), rk(&[d, 1, cfg.convnext_kernel])?);
        map.insert(format!("{p}.dwconv.bias"), zeros(&[d])?);
        map.insert(format!("{p}.norm.weight"), ones(&[d])?);
        map.insert(format!("{p}.norm.bias"), zeros(&[d])?);
        map.insert(format!("{p}.pwconv1.weight"), rk(&[d * cfg.convnext_mult, d])?);
        map.insert(format!("{p}.pwconv1.bias"), zeros(&[d * cfg.convnext_mult])?);
        map.insert(format!("{p}.pwconv2.weight"), rk(&[d, d * cfg.convnext_mult])?);
        map.insert(format!("{p}.pwconv2.bias"), zeros(&[d])?);
    }
    map.insert("t_embed.mlp.0.weight".to_owned(), rk(&[d, 256])?);
    map.insert("t_embed.mlp.0.bias".to_owned(), zeros(&[d])?);
    map.insert("t_embed.mlp.2.weight".to_owned(), rk(&[d, d])?);
    map.insert("t_embed.mlp.2.bias".to_owned(), zeros(&[d])?);
    map.insert("spk_emb.weight".to_owned(), spk_emb);
    map.insert("spk_proj.0.weight".to_owned(), ones(&[d])?);
    map.insert("spk_proj.1.weight".to_owned(), rk(&[d, d])?);
    map.insert("spk_proj.1.bias".to_owned(), zeros(&[d])?);
    map.insert("in_proj.weight".to_owned(), rk(&[d, cfg.n_mels + d])?);
    map.insert("in_proj.bias".to_owned(), zeros(&[d])?);
    let head_dim = d / cfg.num_heads;
    let half = cfg.dit_layers / 2;
    for i in 0..cfg.dit_layers {
        let p = format!("blocks.{i}");
        if i >= half {
            map.insert(format!("{p}.skip_proj.weight"), rk(&[d, 2 * d])?);
            map.insert(format!("{p}.skip_proj.bias"), zeros(&[d])?);
        }
        map.insert(format!("{p}.qkv.weight"), rk(&[3 * d, d])?);
        map.insert(format!("{p}.q_norm.weight"), ones(&[head_dim])?);
        map.insert(format!("{p}.k_norm.weight"), ones(&[head_dim])?);
        map.insert(format!("{p}.attn_out.weight"), rk(&[d, d])?);
        map.insert(format!("{p}.mlp.w_gate_up.weight"), rk(&[2 * cfg.ffn_hidden, d])?);
        map.insert(format!("{p}.mlp.w_down.weight"), rk(&[d, cfg.ffn_hidden])?);
        map.insert(format!("{p}.adaln.1.weight"), rk(&[ab, d])?);
        map.insert(format!("{p}.adaln.1.bias"), zeros(&[ab])?);
        map.insert(format!("{p}.adaln.3.weight"), rk(&[6 * d, ab])?);
        map.insert(format!("{p}.adaln.3.bias"), zeros(&[6 * d])?);
    }
    map.insert("final_adaln.1.weight".to_owned(), rk(&[ab, d])?);
    map.insert("final_adaln.1.bias".to_owned(), zeros(&[ab])?);
    map.insert("final_adaln.3.weight".to_owned(), rk(&[2 * d, ab])?);
    map.insert("final_adaln.3.bias".to_owned(), zeros(&[2 * d])?);
    map.insert("out_proj.weight".to_owned(), rk(&[cfg.n_mels, d])?);
    map.insert("out_proj.bias".to_owned(), zeros(&[cfg.n_mels])?);

    let cfm = Nvc2Cfm::from_weights(Weights::new(map), cfg.clone(), dev)?;
    let x_t = Tensor::f_randn([2, cfg.n_mels, 12], (Kind::Float, dev))?;
    let t_vec = Tensor::f_from_slice(&[0.25_f32, 0.75])?;
    let c_512 = Tensor::f_randn([2, 12, cfg.content_dim], (Kind::Float, dev))?;
    let f0_feats = Tensor::f_randn([2, 12, 3 + 2 * cfg.f0_harmonics], (Kind::Float, dev))?;
    let rms_norm = Tensor::f_randn([2, 12], (Kind::Float, dev))?;
    let null_ids = Tensor::f_full([2], cfg.num_speakers, (Kind::Int64, dev))?;
    let spk0_ids = Tensor::f_zeros([2], (Kind::Int64, dev))?;

    let v_none = cfm.forward(&x_t, &t_vec, &c_512, &f0_feats, &rms_norm, None, None, None)?;
    let v_null = cfm.forward(
        &x_t,
        &t_vec,
        &c_512,
        &f0_feats,
        &rms_norm,
        Some(&null_ids),
        None,
        None,
    )?;
    let v_spk0 = cfm.forward(
        &x_t,
        &t_vec,
        &c_512,
        &f0_feats,
        &rms_norm,
        Some(&spk0_ids),
        None,
        None,
    )?;
    let diff_null = (&v_none - &v_null).f_abs()?.f_max()?.f_double_value(&[])?;
    let diff_spk0 = (&v_none - &v_spk0).f_abs()?.f_max()?.f_double_value(&[])?;
    assert!(diff_null < 1e-6, "spk_id=None differed from null_id by {diff_null}");
    assert!(diff_spk0 > 1e-3, "spk_id=None matched spk0 too closely ({diff_spk0})");
    Ok(())
}

#[test]
fn cfm_cond_spk_film_modulates_condition_and_respects_mask() -> Result<()> {
    tch::manual_seed(83);
    let dev = Device::Cpu;
    let cfg_base = ModelConfig {
        content_dim: 16,
        use_harm_comb: false,
        f0_harmonics: 2,
        f0_embed_dim: 4,
        rms_embed_dim: 4,
        model_dim: 16,
        num_heads: 2,
        convnext_layers: 1,
        convnext_kernel: 3,
        convnext_mult: 2,
        dit_layers: 2,
        ffn_hidden: 32,
        adaln_bottleneck: 8,
        n_mels: 8,
        num_speakers: 3,
        use_cond_film: false,
        ..ModelConfig::default()
    };
    let mut cfg_film = cfg_base.clone();
    cfg_film.use_cond_film = true;
    let d = cfg_base.model_dim;
    let ab = cfg_base.adaln_bottleneck;
    let rk = |shape: &[i64]| -> Result<Tensor> {
        Ok(Tensor::f_randn(shape, (Kind::Float, dev))? * 0.05)
    };
    let ones = |shape: &[i64]| -> Result<Tensor> { Ok(Tensor::f_ones(shape, (Kind::Float, dev))?) };
    let zeros = |shape: &[i64]| -> Result<Tensor> { Ok(Tensor::f_zeros(shape, (Kind::Float, dev))?) };

    let mut base_map = std::collections::HashMap::new();
    base_map.insert("f0_proj.weight".to_owned(), rk(&[4, 3 + 2 * cfg_base.f0_harmonics])?);
    base_map.insert("f0_proj.bias".to_owned(), zeros(&[4])?);
    base_map.insert("rms_proj.weight".to_owned(), rk(&[4, 1])?);
    base_map.insert("rms_proj.bias".to_owned(), zeros(&[4])?);
    base_map.insert("cond_in.weight".to_owned(), rk(&[d, cfg_base.content_dim + 8])?);
    base_map.insert("cond_in.bias".to_owned(), zeros(&[d])?);
    for i in 0..cfg_base.convnext_layers {
        let p = format!("cond_blocks.{i}");
        base_map.insert(format!("{p}.gamma"), ones(&[d])?);
        base_map.insert(format!("{p}.dwconv.weight"), rk(&[d, 1, cfg_base.convnext_kernel])?);
        base_map.insert(format!("{p}.dwconv.bias"), zeros(&[d])?);
        base_map.insert(format!("{p}.norm.weight"), ones(&[d])?);
        base_map.insert(format!("{p}.norm.bias"), zeros(&[d])?);
        base_map.insert(format!("{p}.pwconv1.weight"), rk(&[d * cfg_base.convnext_mult, d])?);
        base_map.insert(format!("{p}.pwconv1.bias"), zeros(&[d * cfg_base.convnext_mult])?);
        base_map.insert(format!("{p}.pwconv2.weight"), rk(&[d, d * cfg_base.convnext_mult])?);
        base_map.insert(format!("{p}.pwconv2.bias"), zeros(&[d])?);
    }
    base_map.insert("t_embed.mlp.0.weight".to_owned(), rk(&[d, 256])?);
    base_map.insert("t_embed.mlp.0.bias".to_owned(), zeros(&[d])?);
    base_map.insert("t_embed.mlp.2.weight".to_owned(), rk(&[d, d])?);
    base_map.insert("t_embed.mlp.2.bias".to_owned(), zeros(&[d])?);
    let spk_emb = Tensor::f_randn([cfg_base.num_speakers + 1, d], (Kind::Float, dev))? * 0.2;
    let spk_proj_0 = ones(&[d])?;
    let spk_proj_1_w = rk(&[d, d])?;
    let spk_proj_1_b = rk(&[d])?;
    base_map.insert("spk_emb.weight".to_owned(), spk_emb.shallow_clone());
    base_map.insert("spk_proj.0.weight".to_owned(), spk_proj_0.shallow_clone());
    base_map.insert("spk_proj.1.weight".to_owned(), spk_proj_1_w.shallow_clone());
    base_map.insert("spk_proj.1.bias".to_owned(), spk_proj_1_b.shallow_clone());
    base_map.insert("in_proj.weight".to_owned(), rk(&[d, cfg_base.n_mels + d])?);
    base_map.insert("in_proj.bias".to_owned(), zeros(&[d])?);
    let head_dim = d / cfg_base.num_heads;
    let half = cfg_base.dit_layers / 2;
    for i in 0..cfg_base.dit_layers {
        let p = format!("blocks.{i}");
        if i >= half {
            base_map.insert(format!("{p}.skip_proj.weight"), rk(&[d, 2 * d])?);
            base_map.insert(format!("{p}.skip_proj.bias"), zeros(&[d])?);
        }
        base_map.insert(format!("{p}.qkv.weight"), rk(&[3 * d, d])?);
        base_map.insert(format!("{p}.q_norm.weight"), ones(&[head_dim])?);
        base_map.insert(format!("{p}.k_norm.weight"), ones(&[head_dim])?);
        base_map.insert(format!("{p}.attn_out.weight"), rk(&[d, d])?);
        base_map.insert(format!("{p}.mlp.w_gate_up.weight"), rk(&[2 * cfg_base.ffn_hidden, d])?);
        base_map.insert(format!("{p}.mlp.w_down.weight"), rk(&[d, cfg_base.ffn_hidden])?);
        base_map.insert(format!("{p}.adaln.1.weight"), rk(&[ab, d])?);
        base_map.insert(format!("{p}.adaln.1.bias"), zeros(&[ab])?);
        base_map.insert(format!("{p}.adaln.3.weight"), rk(&[6 * d, ab])?);
        base_map.insert(format!("{p}.adaln.3.bias"), zeros(&[6 * d])?);
    }
    base_map.insert("final_adaln.1.weight".to_owned(), rk(&[ab, d])?);
    base_map.insert("final_adaln.1.bias".to_owned(), zeros(&[ab])?);
    base_map.insert("final_adaln.3.weight".to_owned(), rk(&[2 * d, ab])?);
    base_map.insert("final_adaln.3.bias".to_owned(), zeros(&[2 * d])?);
    base_map.insert("out_proj.weight".to_owned(), rk(&[cfg_base.n_mels, d])?);
    base_map.insert("out_proj.bias".to_owned(), zeros(&[cfg_base.n_mels])?);

    let clone_map = |src: &std::collections::HashMap<String, Tensor>| {
        src.iter()
            .map(|(k, v)| (k.clone(), v.shallow_clone()))
            .collect::<std::collections::HashMap<_, _>>()
    };

    let cfm_base = Nvc2Cfm::from_weights(Weights::new(clone_map(&base_map)), cfg_base.clone(), dev)?;

    let x_t = Tensor::f_randn([2, cfg_base.n_mels, 12], (Kind::Float, dev))?;
    let t_vec = Tensor::f_from_slice(&[0.25_f32, 0.75])?;
    let cond = Tensor::f_randn([2, 12, d], (Kind::Float, dev))?;
    let spk_ids = Tensor::f_from_slice(&[0_i64, 2_i64])?;
    let mut mask_vals = vec![false; 24];
    for v in &mut mask_vals[..7] {
        *v = true;
    }
    for v in &mut mask_vals[12..21] {
        *v = true;
    }
    let mask = Tensor::f_from_slice(&mask_vals)?.f_view([2, 12])?;

    // 1. Zero-initialized FiLM must match non-FiLM baseline identically (masked and unmasked).
    let mut zero_film_map = clone_map(&base_map);
    zero_film_map.insert("cond_spk_film.1.weight".to_owned(), zeros(&[2 * d, d])?);
    zero_film_map.insert("cond_spk_film.1.bias".to_owned(), zeros(&[2 * d])?);
    let cfm_zero_film = Nvc2Cfm::from_weights(Weights::new(zero_film_map), cfg_film.clone(), dev)?;

    let base_nomask = cfm_base.forward_with_cond(&x_t, &t_vec, &cond, Some(&spk_ids), None, None)?;
    let zf_nomask = cfm_zero_film.forward_with_cond(&x_t, &t_vec, &cond, Some(&spk_ids), None, None)?;
    assert!(
        base_nomask.f_allclose(&zf_nomask, 1e-6, 1e-6, false)?,
        "zero-init FiLM unmasked diverged"
    );

    let base_mask = cfm_base.forward_with_cond(&x_t, &t_vec, &cond, Some(&spk_ids), None, Some(&mask))?;
    let zf_mask = cfm_zero_film.forward_with_cond(&x_t, &t_vec, &cond, Some(&spk_ids), None, Some(&mask))?;
    assert!(
        base_mask.f_allclose(&zf_mask, 1e-6, 1e-6, false)?,
        "zero-init FiLM masked diverged"
    );

    // 2. Non-zero FiLM must match manual cond * (1 + s_c) + b_c (and mask zeroing).
    let film_w = Tensor::f_randn([2 * d, d], (Kind::Float, dev))? * 0.3;
    let film_b = Tensor::f_randn([2 * d], (Kind::Float, dev))? * 0.2;
    let mut film_map = clone_map(&base_map);
    film_map.insert("cond_spk_film.1.weight".to_owned(), film_w.shallow_clone());
    film_map.insert("cond_spk_film.1.bias".to_owned(), film_b.shallow_clone());
    let cfm_film = Nvc2Cfm::from_weights(Weights::new(clone_map(&film_map)), cfg_film.clone(), dev)?;

    let speaker = spk_emb.f_index_select(0, &spk_ids)?;
    let spk_h = super::bottleneck::rms_norm(&speaker, &spk_proj_0, 1e-6)?
        .f_linear(&spk_proj_1_w, Some(&spk_proj_1_b))?;
    let [s_c, b_c]: [Tensor; 2] = spk_h
        .f_silu()?
        .f_linear(&film_w, Some(&film_b))?
        .f_unsqueeze(1)?
        .f_chunk(2, -1)?
        .try_into()
        .unwrap();
    let cond_eff = &cond * (&s_c + 1.0) + &b_c;
    let cond_eff_masked = &cond_eff * mask.f_unsqueeze(-1)?.f_to_kind(Kind::Float)?;

    let film_nomask = cfm_film.forward_with_cond(&x_t, &t_vec, &cond, Some(&spk_ids), None, None)?;
    let ref_nomask = cfm_base.forward_with_cond(&x_t, &t_vec, &cond_eff, Some(&spk_ids), None, None)?;
    assert!(
        film_nomask.f_allclose(&ref_nomask, 1e-5, 1e-5, false)?,
        "non-zero FiLM unmasked diverged"
    );
    let delta_nomask = (&film_nomask - &base_nomask).f_abs()?.f_max()?.f_double_value(&[])?;
    assert!(delta_nomask > 1e-3, "non-zero FiLM did not modulate output ({delta_nomask})");

    let film_mask = cfm_film.forward_with_cond(&x_t, &t_vec, &cond, Some(&spk_ids), None, Some(&mask))?;
    let ref_mask = cfm_base.forward_with_cond(&x_t, &t_vec, &cond_eff_masked, Some(&spk_ids), None, Some(&mask))?;
    assert!(
        film_mask.f_allclose(&ref_mask, 1e-5, 1e-5, false)?,
        "non-zero FiLM masked diverged"
    );

    // 3. from_pretrain_for_finetune must preserve cond_spk_film leaves as trainable.
    let ft_cfm = Nvc2Cfm::from_pretrain_for_finetune(Weights::new(film_map), &cfg_film, dev)?;
    let ft_params: std::collections::HashMap<String, Tensor> = ft_cfm.parameters().into_iter().collect();
    for key in ["cond_spk_film.1.weight", "cond_spk_film.1.bias"] {
        let p = ft_params
            .get(key)
            .ok_or_else(|| anyhow::anyhow!("missing finetune param {key}"))?;
        assert!(p.requires_grad(), "{key} must require grad in finetune");
    }
    Ok(())
}

#[test]
fn from_pretrain_for_finetune_selects_spk_proj_medoid_and_keeps_null() -> Result<()> {
    tch::manual_seed(17);
    let dev = Device::Cpu;
    let d = 32_i64;
    let ab = 16_i64;
    let cfg = ModelConfig {
        content_in_dim: 32,
        bottleneck_dim: 16,
        content_dim: 32,
        f0_embed_dim: 16,
        rms_embed_dim: 8,
        model_dim: d,
        num_heads: 4,
        convnext_layers: 1,
        convnext_kernel: 3,
        convnext_mult: 2,
        dit_layers: 2,
        ffn_hidden: 64,
        adaln_bottleneck: ab,
        n_mels: 16,
        num_speakers: 32,
        use_harm_comb: false,
        use_cond_film: true,
        ..ModelConfig::default()
    };
    let rk = |shape: &[i64]| -> Result<Tensor> { Ok(Tensor::f_randn(shape, (Kind::Float, dev))? * 0.1) };
    let zeros = |shape: &[i64]| -> Result<Tensor> { Ok(Tensor::f_zeros(shape, (Kind::Float, dev))?) };
    let ones = |shape: &[i64]| -> Result<Tensor> { Ok(Tensor::f_ones(shape, (Kind::Float, dev))?) };

    let mut mu = vec![0.0_f32; d as usize];
    mu[0] = 0.08;
    let mu_t = Tensor::f_from_slice(&mu)?.f_unsqueeze(0)?;
    let eps = Tensor::f_randn([cfg.num_speakers, d], (Kind::Float, dev))? * 0.25;
    let col0 = eps.f_select(1, 0)?.f_clamp(-0.02, 0.02)?;
    let _ = eps.f_select(1, 0)?.f_copy_(&col0);
    let _ = eps.f_select(0, 3)?.f_zero_()?;
    let real_spk = &mu_t + &eps;
    let null_spk = Tensor::f_randn([1, d], (Kind::Float, dev))? * 0.2;
    let spk_emb = Tensor::f_cat(&[real_spk.shallow_clone(), null_spk.shallow_clone()], 0)?;

    let spk_proj_0 = ones(&[d])?;
    let spk_proj_1_w = Tensor::f_eye(d, (Kind::Float, dev))? * 0.5;
    let _ = spk_proj_1_w.f_select(0, 0)?.f_select(0, 0)?.f_fill_(6.0)?;
    let spk_proj_1_b = zeros(&[d])?;

    let mut pre_map = std::collections::HashMap::new();
    pre_map.insert("f0_proj.weight".to_owned(), rk(&[cfg.f0_embed_dim, 3 + 2 * cfg.f0_harmonics])?);
    pre_map.insert("f0_proj.bias".to_owned(), zeros(&[cfg.f0_embed_dim])?);
    pre_map.insert("rms_proj.weight".to_owned(), rk(&[cfg.rms_embed_dim, 1])?);
    pre_map.insert("rms_proj.bias".to_owned(), zeros(&[cfg.rms_embed_dim])?);
    pre_map.insert("cond_in.weight".to_owned(), rk(&[d, cfg.content_dim + cfg.f0_embed_dim + cfg.rms_embed_dim])?);
    pre_map.insert("cond_in.bias".to_owned(), zeros(&[d])?);
    for i in 0..cfg.convnext_layers {
        let p = format!("cond_blocks.{i}");
        pre_map.insert(format!("{p}.gamma"), ones(&[d])?);
        pre_map.insert(format!("{p}.dwconv.weight"), rk(&[d, 1, cfg.convnext_kernel])?);
        pre_map.insert(format!("{p}.dwconv.bias"), zeros(&[d])?);
        pre_map.insert(format!("{p}.norm.weight"), ones(&[d])?);
        pre_map.insert(format!("{p}.norm.bias"), zeros(&[d])?);
        pre_map.insert(format!("{p}.pwconv1.weight"), rk(&[d * cfg.convnext_mult, d])?);
        pre_map.insert(format!("{p}.pwconv1.bias"), zeros(&[d * cfg.convnext_mult])?);
        pre_map.insert(format!("{p}.pwconv2.weight"), rk(&[d, d * cfg.convnext_mult])?);
        pre_map.insert(format!("{p}.pwconv2.bias"), zeros(&[d])?);
    }
    pre_map.insert("t_embed.mlp.0.weight".to_owned(), rk(&[d, 256])?);
    pre_map.insert("t_embed.mlp.0.bias".to_owned(), zeros(&[d])?);
    pre_map.insert("t_embed.mlp.2.weight".to_owned(), rk(&[d, d])?);
    pre_map.insert("t_embed.mlp.2.bias".to_owned(), zeros(&[d])?);
    pre_map.insert("spk_emb.weight".to_owned(), spk_emb);
    pre_map.insert("spk_proj.0.weight".to_owned(), spk_proj_0.shallow_clone());
    pre_map.insert("spk_proj.1.weight".to_owned(), spk_proj_1_w.shallow_clone());
    pre_map.insert("spk_proj.1.bias".to_owned(), spk_proj_1_b.shallow_clone());
    pre_map.insert("cond_spk_film.1.weight".to_owned(), zeros(&[2 * d, d])?);
    pre_map.insert("cond_spk_film.1.bias".to_owned(), zeros(&[2 * d])?);
    pre_map.insert("in_proj.weight".to_owned(), rk(&[d, cfg.n_mels + d])?);
    pre_map.insert("in_proj.bias".to_owned(), zeros(&[d])?);
    let head_dim = d / cfg.num_heads;
    let half = cfg.dit_layers / 2;
    for i in 0..cfg.dit_layers {
        let p = format!("blocks.{i}");
        if i >= half {
            pre_map.insert(format!("{p}.skip_proj.weight"), rk(&[d, 2 * d])?);
            pre_map.insert(format!("{p}.skip_proj.bias"), zeros(&[d])?);
        }
        pre_map.insert(format!("{p}.qkv.weight"), rk(&[3 * d, d])?);
        pre_map.insert(format!("{p}.q_norm.weight"), ones(&[head_dim])?);
        pre_map.insert(format!("{p}.k_norm.weight"), ones(&[head_dim])?);
        pre_map.insert(format!("{p}.attn_out.weight"), rk(&[d, d])?);
        pre_map.insert(format!("{p}.mlp.w_gate_up.weight"), rk(&[2 * cfg.ffn_hidden, d])?);
        pre_map.insert(format!("{p}.mlp.w_down.weight"), rk(&[d, cfg.ffn_hidden])?);
        pre_map.insert(format!("{p}.adaln.1.weight"), rk(&[ab, d])?);
        pre_map.insert(format!("{p}.adaln.1.bias"), zeros(&[ab])?);
        pre_map.insert(format!("{p}.adaln.3.weight"), rk(&[6 * d, ab])?);
        pre_map.insert(format!("{p}.adaln.3.bias"), zeros(&[6 * d])?);
    }
    pre_map.insert("final_adaln.1.weight".to_owned(), rk(&[ab, d])?);
    pre_map.insert("final_adaln.1.bias".to_owned(), zeros(&[ab])?);
    pre_map.insert("final_adaln.3.weight".to_owned(), rk(&[2 * d, ab])?);
    pre_map.insert("final_adaln.3.bias".to_owned(), zeros(&[2 * d])?);
    pre_map.insert("out_proj.weight".to_owned(), rk(&[cfg.n_mels, d])?);
    pre_map.insert("out_proj.bias".to_owned(), zeros(&[cfg.n_mels])?);

    let h_real = super::bottleneck::rms_norm(&real_spk, &spk_proj_0, 1e-6)?
        .f_linear(&spk_proj_1_w, Some(&spk_proj_1_b))?;
    let h_mean = h_real.f_mean_dim(&[0_i64][..], true, Kind::Float)?;
    let expected_medoid = (&h_real - &h_mean)
        .f_square()?
        .f_sum_dim_intlist(&[1_i64][..], false, Kind::Float)?
        .f_argmin(0, false)?
        .int64_value(&[]);
    let bad_mean = real_spk.f_mean_dim(&[0_i64][..], true, Kind::Float)?;
    let h_bad_norm = super::bottleneck::rms_norm(&bad_mean, &spk_proj_0, 1e-6)?
        .f_linear(&spk_proj_1_w, Some(&spk_proj_1_b))?
        .f_norm()?
        .f_double_value(&[])?;

    let ft_cfm = Nvc2Cfm::from_pretrain_for_finetune(Weights::new(pre_map), &cfg, dev)?;
    let ft_params: std::collections::HashMap<String, Tensor> = ft_cfm.parameters().into_iter().collect();
    let ft_spk = ft_params
        .get("spk_emb.weight")
        .ok_or_else(|| anyhow::anyhow!("missing spk_emb.weight"))?;
    let row0 = ft_spk.f_narrow(0, 0, 1)?;
    let row1 = ft_spk.f_narrow(0, 1, 1)?;
    let expected_row0 = real_spk.f_narrow(0, expected_medoid, 1)?;
    assert!(row0.f_allclose(&expected_row0, 1e-6, 1e-6, false)?, "row 0 must be exact spk_proj medoid");
    assert!(row1.f_allclose(&null_spk, 1e-6, 1e-6, false)?, "row 1 must preserve null_spk");
    let h_init_norm = super::bottleneck::rms_norm(&row0, &spk_proj_0, 1e-6)?
        .f_linear(&spk_proj_1_w, Some(&spk_proj_1_b))?
        .f_norm()?
        .f_double_value(&[])?;
    assert!(
        h_init_norm < h_bad_norm * 0.6,
        "expected medoid norm ({h_init_norm}) well below exploded mean norm ({h_bad_norm})"
    );
    Ok(())
}

#[test]
fn spectral_loss_v2_v25_v3_modes_are_finite_and_distinct() -> Result<()> {
    tch::manual_seed(91);
    let cfg = AudioConfig::default();
    let mel_ext = Nvc2MelExtractor::new(cfg, Device::Cpu)?;
    let l_v2 = Nvc2SpectralLoss::new_with_mode(&mel_ext, SpectralMode::V2)?;
    let l_v25 = Nvc2SpectralLoss::new_with_mode(&mel_ext, SpectralMode::V25)?;
    let l_v3 = Nvc2SpectralLoss::new_with_mode(&mel_ext, SpectralMode::V3)?;

    let mel_t = Tensor::f_randn([2, 128, 32], (Kind::Float, Device::Cpu))?;
    let u_tgt = Tensor::f_randn([2, 128, 32], (Kind::Float, Device::Cpu))?;
    let v_pred = Tensor::f_randn([2, 128, 32], (Kind::Float, Device::Cpu))?.f_set_requires_grad(true)?;
    let t_vec = Tensor::f_from_slice(&[0.2_f32, 0.7])?;
    let mask = Tensor::f_ones([2, 32], (Kind::Bool, Device::Cpu))?;
    let mut f0_vals = vec![220.0_f32; 32];
    f0_vals.extend(std::iter::repeat_n(0.0_f32, 32));
    let mut sal_vals = vec![0.9_f32; 32];
    sal_vals.extend(std::iter::repeat_n(0.0_f32, 32));
    let f0 = Tensor::f_from_slice(&f0_vals)?.f_view([2, 32])?;
    let sal = Tensor::f_from_slice(&sal_vals)?.f_view([2, 32])?;

    let (val_v2, stats_v2) = l_v2.forward(&v_pred, &u_tgt, &mel_t, &t_vec, &mask, &f0, &sal)?;
    let (val_v25, stats_v25) = l_v25.forward(&v_pred, &u_tgt, &mel_t, &t_vec, &mask, &f0, &sal)?;
    let (val_v3, stats_v3) = l_v3.forward(&v_pred, &u_tgt, &mel_t, &t_vec, &mask, &f0, &sal)?;

    assert_eq!(stats_v2.len(), 5);
    assert_eq!(stats_v25.len(), 7);
    assert_eq!(stats_v3.len(), 7);
    assert!(stats_v3.iter().any(|(k, _)| *k == "band_4_8k"));
    assert!(stats_v3.iter().any(|(k, _)| *k == "whisper_low"));
    assert!(stats_v3.iter().all(|(_, v)| v.is_finite()));

    let s2 = val_v2.f_double_value(&[])?;
    let s25 = val_v25.f_double_value(&[])?;
    let s3 = val_v3.f_double_value(&[])?;
    assert!(s2.is_finite() && s25.is_finite() && s3.is_finite());
    assert!((s25 - s2).abs() > 1e-4, "V25 ({s25}) should differ from V2 ({s2})");
    assert!((s3 - s25).abs() > 1e-4, "V3 ({s3}) should differ from V25 ({s25})");

    let grads = Tensor::f_run_backward(&[&val_v3], &[&v_pred], false, false)?;
    assert!(grads[0].f_isfinite()?.f_all()?.f_int64_value(&[])? != 0);
    Ok(())
}

#[test]
fn gpu_pitch_shift_and_acoustic_degrade_preserve_shape_mask_and_finiteness() -> Result<()> {
    tch::manual_seed(123);
    let dev = Device::Cpu;
    let b = 12_i64;
    let n = 16_000_i64;
    let wav = Tensor::f_randn([b, n], (Kind::Float, dev))? * 0.2;
    let valid = Tensor::f_full([b], 12_000, (Kind::Int64, dev))?;

    let shifts = Tensor::f_from_slice(&[
        0.0_f32, -4.0, 3.5, -2.0, 2.5, 0.0, 4.0, -3.0, 1.5, -1.0, 0.0, 2.0,
    ])?;
    let shifted = gpu_pitch_shift(&wav, &shifts, Some(&valid))?;
    assert_eq!(shifted.size(), [b, n]);
    assert!(shifted.f_isfinite()?.f_all()?.f_int64_value(&[])? != 0);
    assert!(shifted.f_select(0, 0)?.f_equal(&wav.f_select(0, 0)?)?);
    assert_eq!(
        shifted
            .f_select(0, 1)?
            .f_narrow(0, 12_000, 4_000)?
            .f_abs()?
            .f_max()?
            .f_double_value(&[])?,
        0.0
    );

    let mut mask_vals = vec![true; b as usize];
    mask_vals[0] = false;
    let mask = Tensor::f_from_slice(&mask_vals)?;
    let deg = gpu_acoustic_degrade(&wav, Some(&valid), Some(&mask))?;
    assert_eq!(deg.size(), [b, n]);
    assert!(deg.f_isfinite()?.f_all()?.f_int64_value(&[])? != 0);
    assert!(deg.f_select(0, 0)?.f_equal(&wav.f_select(0, 0)?)?);
    assert_eq!(
        deg.f_select(0, 1)?
            .f_narrow(0, 12_000, 4_000)?
            .f_abs()?
            .f_max()?
            .f_double_value(&[])?,
        0.0
    );

    // Deterministic check of all 8 degradation kinds + zeroed tail
    let base1 = wav.f_narrow(0, 1, 1)?;
    let wav8 = base1.f_repeat([8, 1])?;
    let valid8 = Tensor::f_full([8], 12_000_i64, (Kind::Int64, Device::Cpu))?;
    let kinds8 = Tensor::f_arange(8, (Kind::Int64, Device::Cpu))?;
    let deg8 = gpu_acoustic_degrade_kinds(&wav8, Some(&valid8), None, Some(&kinds8))?;
    assert_eq!(deg8.size(), [8, n]);
    assert!(deg8.f_isfinite()?.f_all()?.f_int64_value(&[])? != 0);
    assert_eq!(
        deg8.f_narrow(1, 12_000, n - 12_000)?.f_abs()?.f_max()?.f_double_value(&[])?,
        0.0
    );
    for k in 0..8_i64 {
        let diff_k = (deg8.f_select(0, k)?.f_narrow(0, 0, 12_000)?
            - wav8.f_select(0, k)?.f_narrow(0, 0, 12_000)?)
        .f_abs()?
        .f_mean(Kind::Float)?
        .f_double_value(&[])?;
        assert!(diff_k > 1e-4, "Degrade kind {k} barely altered signal: {diff_k}");
    }

    // F0 dropout check (non-mutating + 3..10 frame zero span)
    use rand::SeedableRng;
    let f0_orig = Tensor::f_full([4, 60], 220.0, (Kind::Float, Device::Cpu))?;
    let vuv_orig = Tensor::f_ones([4, 60], (Kind::Float, Device::Cpu))?;
    let mut rng_f0 = rand::rngs::StdRng::seed_from_u64(42);
    let (f0_keep, vuv_keep) = apply_f0_dropout(&f0_orig, &vuv_orig, 0.0, &mut rng_f0, 3, 10)?;
    assert!(f0_keep.f_equal(&f0_orig)?);
    assert!(vuv_keep.f_equal(&vuv_orig)?);
    let (f0_drop, vuv_drop) = apply_f0_dropout(&f0_orig, &vuv_orig, 1.0, &mut rng_f0, 3, 10)?;
    assert_eq!(f0_orig.f_min()?.f_double_value(&[])?, 220.0);
    for r in 0..4_i64 {
        let zeros = f0_drop.f_select(0, r)?.f_eq(0.0)?.f_sum(Kind::Int64)?.f_int64_value(&[])?;
        assert!((3..=20).contains(&zeros), "unexpected zero span count {zeros}");
        assert!(f0_drop.f_select(0, r)?.f_eq(0.0)?.f_equal(&vuv_drop.f_select(0, r)?.f_eq(0.0)?)?);
    }

    let combo = gpu_timbre_perturb_with_degrade(
        &wav,
        Some(&valid),
        Some(&mask),
        (0.76, 1.32),
        5.0,
        (-4.0, 4.0),
        0.5,
        0.5,
    )?;
    assert_eq!(combo.size(), [b, n]);
    assert!(combo.f_isfinite()?.f_all()?.f_int64_value(&[])? != 0);
    Ok(())
}

#[test]
fn whisper_safe_rms_caps_unvoiced_and_boosts_quiet_voiced() -> Result<()> {
    let sr = 44_100_u32;
    let quiet = vec![0.005_f32; sr as usize * 2];

    let g_whisper = compute_whisper_safe_rms_gain(&quiet, sr, 0.16, |_| Ok(0.05))?;
    assert!((g_whisper - 2.0).abs() < 1e-6, "whisper gain={g_whisper}");

    let g_quiet_voiced = compute_whisper_safe_rms_gain(&quiet, sr, 0.16, |_| Ok(0.60))?;
    assert!(
        (g_quiet_voiced - 4.0).abs() < 1e-6,
        "quiet voiced gain={g_quiet_voiced}"
    );

    let normal = vec![0.05_f32; sr as usize * 2];
    let mut probed = false;
    let g_normal = compute_whisper_safe_rms_gain(&normal, sr, 0.15, |_| {
        probed = true;
        Ok(0.0)
    })?;
    assert!(!probed, "RMVPE probe should not run when med_rms >= 0.015");
    assert!((g_normal - 3.0).abs() < 1e-6, "normal gain={g_normal}");
    Ok(())
}

#[test]
fn cfm_and_content_do_not_corrupt_skips_or_caller_tensors() -> Result<()> {
    use std::collections::HashMap;
    tch::manual_seed(77);
    let dev = Device::Cpu;
    let cfg = ModelConfig {
        f0_harmonics: 2,
        f0_embed_dim: 8,
        rms_embed_dim: 8,
        content_dim: 16,
        model_dim: 16,
        num_heads: 2,
        convnext_layers: 2,
        convnext_kernel: 3,
        convnext_mult: 2,
        dit_layers: 4,
        ffn_hidden: 32,
        adaln_bottleneck: 16,
        n_mels: 8,
        num_speakers: 2,
        use_harm_comb: false,
        ..ModelConfig::default()
    };

    let d = cfg.model_dim;
    let f0_in = 3 + 2 * cfg.f0_harmonics;
    let cond_in = cfg.content_dim + cfg.f0_embed_dim + cfg.rms_embed_dim;
    let mut raw: HashMap<String, Tensor> = HashMap::new();
    let add = |m: &mut HashMap<String, Tensor>, name: &str, shape: &[i64]| -> Result<()> {
        let t = (Tensor::f_randn(shape, (Kind::Float, dev))? * 0.25)
            .f_detach()?
            .f_set_requires_grad(true)?;
        m.insert(name.to_owned(), t);
        Ok(())
    };
    add(&mut raw, "f0_proj.weight", &[cfg.f0_embed_dim, f0_in])?;
    add(&mut raw, "f0_proj.bias", &[cfg.f0_embed_dim])?;
    add(&mut raw, "rms_proj.weight", &[cfg.rms_embed_dim, 1])?;
    add(&mut raw, "rms_proj.bias", &[cfg.rms_embed_dim])?;
    add(&mut raw, "cond_in.weight", &[d, cond_in])?;
    add(&mut raw, "cond_in.bias", &[d])?;
    for i in 0..cfg.convnext_layers {
        let p = format!("cond_blocks.{i}");
        add(&mut raw, &format!("{p}.gamma"), &[d])?;
        add(&mut raw, &format!("{p}.dwconv.weight"), &[d, 1, cfg.convnext_kernel])?;
        add(&mut raw, &format!("{p}.dwconv.bias"), &[d])?;
        add(&mut raw, &format!("{p}.norm.weight"), &[d])?;
        add(&mut raw, &format!("{p}.norm.bias"), &[d])?;
        add(&mut raw, &format!("{p}.pwconv1.weight"), &[d * cfg.convnext_mult, d])?;
        add(&mut raw, &format!("{p}.pwconv1.bias"), &[d * cfg.convnext_mult])?;
        add(&mut raw, &format!("{p}.pwconv2.weight"), &[d, d * cfg.convnext_mult])?;
        add(&mut raw, &format!("{p}.pwconv2.bias"), &[d])?;
    }
    add(&mut raw, "t_embed.mlp.0.weight", &[d, 256])?;
    add(&mut raw, "t_embed.mlp.0.bias", &[d])?;
    add(&mut raw, "t_embed.mlp.2.weight", &[d, d])?;
    add(&mut raw, "t_embed.mlp.2.bias", &[d])?;
    add(&mut raw, "spk_emb.weight", &[cfg.num_speakers + 1, d])?;
    add(&mut raw, "spk_proj.0.weight", &[d])?;
    add(&mut raw, "spk_proj.1.weight", &[d, d])?;
    add(&mut raw, "spk_proj.1.bias", &[d])?;
    add(&mut raw, "in_proj.weight", &[d, cfg.n_mels + d])?;
    add(&mut raw, "in_proj.bias", &[d])?;
    let head_dim = d / cfg.num_heads;
    let half = cfg.dit_layers / 2;
    for i in 0..cfg.dit_layers {
        let p = format!("blocks.{i}");
        if i >= half {
            add(&mut raw, &format!("{p}.skip_proj.weight"), &[d, 2 * d])?;
            add(&mut raw, &format!("{p}.skip_proj.bias"), &[d])?;
        }
        add(&mut raw, &format!("{p}.qkv.weight"), &[3 * d, d])?;
        add(&mut raw, &format!("{p}.q_norm.weight"), &[head_dim])?;
        add(&mut raw, &format!("{p}.k_norm.weight"), &[head_dim])?;
        add(&mut raw, &format!("{p}.attn_out.weight"), &[d, d])?;
        add(&mut raw, &format!("{p}.mlp.w_gate_up.weight"), &[2 * cfg.ffn_hidden, d])?;
        add(&mut raw, &format!("{p}.mlp.w_down.weight"), &[d, cfg.ffn_hidden])?;
        add(&mut raw, &format!("{p}.adaln.1.weight"), &[cfg.adaln_bottleneck, d])?;
        add(&mut raw, &format!("{p}.adaln.1.bias"), &[cfg.adaln_bottleneck])?;
        add(&mut raw, &format!("{p}.adaln.3.weight"), &[6 * d, cfg.adaln_bottleneck])?;
        add(&mut raw, &format!("{p}.adaln.3.bias"), &[6 * d])?;
    }
    add(&mut raw, "final_adaln.1.weight", &[cfg.adaln_bottleneck, d])?;
    add(&mut raw, "final_adaln.1.bias", &[cfg.adaln_bottleneck])?;
    add(&mut raw, "final_adaln.3.weight", &[2 * d, cfg.adaln_bottleneck])?;
    add(&mut raw, "final_adaln.3.bias", &[2 * d])?;
    add(&mut raw, "out_proj.weight", &[cfg.n_mels, d])?;
    add(&mut raw, "out_proj.bias", &[cfg.n_mels])?;

    let cfm = Nvc2Cfm::from_weights(Weights::new(raw), cfg.clone(), dev)?;
    let (b, t_len) = (1_i64, 6_i64);
    let x_t = Tensor::f_randn([b, cfg.n_mels, t_len], (Kind::Float, dev))?;
    let t_vec = Tensor::f_from_slice(&[0.5_f32])?;
    let content = Tensor::f_randn([b, t_len, cfg.content_dim], (Kind::Float, dev))?;
    let f0_feats = Tensor::f_randn([b, t_len, f0_in], (Kind::Float, dev))?;
    let rms = Tensor::f_randn([b, t_len], (Kind::Float, dev))?;
    let spk = Tensor::f_zeros([b], (Kind::Int64, dev))?;
    let mask = Tensor::f_from_slice(&[true, true, true, true, false, false])?.f_view([b, t_len])?;

    // Autograd backward with active mask proves no in-place mutation breaks skip views
    let params = cfm.parameters();
    let leaves: Vec<&Tensor> = params.iter().map(|(_, p)| p).collect();
    let pred = cfm.forward(&x_t, &t_vec, &content, &f0_feats, &rms, Some(&spk), None, Some(&mask))?;
    let loss = pred.f_square()?.f_mean(Kind::Float)?;
    let grads = Tensor::f_run_backward(&[&loss], &leaves, false, false)?;
    assert!(grads.iter().all(|g| g.f_isfinite().unwrap().f_all().unwrap().f_int64_value(&[]).unwrap() != 0));
    let mut b0_grad_norm = 0.0_f64;
    for ((name, _), g) in params.iter().zip(&grads) {
        if name.starts_with("blocks.0.") {
            b0_grad_norm += g.f_square()?.f_sum(Kind::Float)?.f_double_value(&[])?;
        }
    }
    assert!(b0_grad_norm > 0.0, "blocks.0 must affect output via skips, grad norm={b0_grad_norm}");

    // Sampling with temperature != 1 and mask must not mutate initial_noise
    let noise = Tensor::f_randn([b, cfg.n_mels, t_len], (Kind::Float, dev))?;
    let noise_before = noise.f_detach_copy()?;
    tch::no_grad(|| -> Result<()> {
        let sampled = cfm.sample(
            &content,
            &f0_feats,
            &rms,
            Some(&spk),
            None,
            Some(&mask),
            2,
            OdeMethod::Midpoint,
            OdeSchedule::FineEnd,
            None,
            None,
            0.8,
            None,
            Some(&noise),
        )?;
        assert_eq!(sampled.size(), [b, cfg.n_mels, t_len]);
        assert!(noise.f_equal(&noise_before)?, "sample mutated caller's initial_noise");
        let sampled_seed999 = cfm.sample(
            &content,
            &f0_feats,
            &rms,
            Some(&spk),
            None,
            Some(&mask),
            2,
            OdeMethod::Midpoint,
            OdeSchedule::FineEnd,
            Some(999),
            None,
            0.8,
            None,
            Some(&noise),
        )?;
        let det_diff = (sampled - sampled_seed999)
            .f_abs()?
            .f_max()?
            .f_double_value(&[])?;
        assert!(det_diff < 1e-6, "initial_noise determinism diff={det_diff}");
        let bad_noise = Tensor::f_zeros([b, cfg.n_mels, t_len + 1], (Kind::Float, dev))?;
        assert!(
            cfm.sample(
                &content,
                &f0_feats,
                &rms,
                Some(&spk),
                None,
                None,
                2,
                OdeMethod::Midpoint,
                OdeSchedule::FineEnd,
                Some(1),
                None,
                1.0,
                None,
                Some(&bad_noise),
            )
            .is_err(),
            "expected mismatched initial_noise shape to fail"
        );

        // Perturbing blocks.0 weights must change decoder output proportionally via skips[0] -> blocks.3
        let mut altered = cfm.parameters();
        for (name, tensor) in &mut altered {
            if name == "blocks.0.attn_out.weight" {
                *tensor = (tensor.f_detach()? + 2.0).f_contiguous()?;
            }
        }
        let cfm_alt = cfm.with_replaced_weights(altered)?;
        let out_a = cfm.forward(&x_t, &t_vec, &content, &f0_feats, &rms, Some(&spk), None, None)?;
        let out_b = cfm_alt.forward(&x_t, &t_vec, &content, &f0_feats, &rms, Some(&spk), None, None)?;
        let skip_delta = (&out_a - &out_b).f_abs()?.f_max()?.f_double_value(&[])?;
        assert!(skip_delta > 1e-3, "blocks.0 skip connection change had negligible effect: {skip_delta}");

        // compute_active_mask must not mutate caller's wav_16k
        let wav_16k = Tensor::f_full([1, 800], 0.25, (Kind::Float, dev))?;
        let wav_before = wav_16k.f_detach_copy()?;
        let vs = Tensor::f_from_slice(&[400_i64])?;
        let m50 = Tensor::f_ones([1, 2], (Kind::Bool, dev))?;
        let _ = compute_active_mask(&wav_16k, Some(&vs), &m50, -45.0)?;
        assert!(wav_16k.f_equal(&wav_before)?, "compute_active_mask mutated caller's wav_16k");
        Ok(())
    })
}

#[test]
fn resolve_ref_pretrain_maps_legacy_v2_and_v25_names() -> Result<()> {
    use crate::checkpoint::write::{Value, write};
    use serde_json::json;

    let root = tempfile::tempdir()?;
    let paths = Paths::new(root.path())?;
    let pre_dir = paths.root.join("assets/pretrained_nvc2");
    std::fs::create_dir_all(&pre_dir)?;
    let v2_file = pre_dir.join("nvc_v2.pt");
    let v25_file = pre_dir.join("nvc_v2_5.pt");
    std::fs::write(&v2_file, b"v2")?;
    std::fs::write(&v25_file, b"v25")?;

    let write_voice = |name: &str, pre_path: &str| -> Result<PathBuf> {
        let p = root.path().join(name);
        let root_val = Value::Dict(vec![
            (
                "artist_index".into(),
                Value::Tensor(Tensor::zeros([2, 4], (Kind::Float, Device::Cpu))),
            ),
            ("pretrain_path".into(), Value::Meta(json!(pre_path))),
        ]);
        write(&p, &root_val, false)?;
        Ok(p)
    };

    let p_v2 = write_voice("voice_v2.pt", "assets/pretrained_nvc2/ckpt_60000.pt")?;
    let mut c_v2 = Checkpoint::open(&p_v2)?;
    let resolved_v2 = super::pipeline::resolve_ref_pretrain(&paths, &p_v2, &c_v2, &Nvc2Options::default())?;
    assert_eq!(resolved_v2.as_deref(), Some(v2_file.as_path()));
    let _ = &mut c_v2;

    let p_v25 = write_voice("voice_v25.pt", "runs/nvc25_440h_polish/ckpt_15000.pt")?;
    let c_v25 = Checkpoint::open(&p_v25)?;
    let resolved_v25 = super::pipeline::resolve_ref_pretrain(&paths, &p_v25, &c_v25, &Nvc2Options::default())?;
    assert_eq!(resolved_v25.as_deref(), Some(v25_file.as_path()));
    Ok(())
}

#[test]
fn artist_index_protect_and_ood_gate_behavior() -> Result<()> {
    tch::manual_seed(29);
    let dev = Device::Cpu;
    let bank_data = Tensor::f_randn([16, 32], (Kind::Float, dev))?;
    // Guarantee row 0 is well separated from the rest and create an opposite OOD vector.
    let row0 = Tensor::f_zeros([1, 32], (Kind::Float, dev))?;
    let _ = row0.f_narrow(1, 0, 1)?.fill_(5.0);
    let _ = bank_data.f_narrow(0, 0, 1)?.f_copy_(&row0)?;
    let ai = ArtistIndex::from_tensor(&bank_data, 32, dev)?;

    let q0 = row0.f_squeeze_dim(0)?;
    let q1 = &q0 + Tensor::f_randn([32], (Kind::Float, dev))? * 0.25;
    let q2 = &q0 * -1.0; // OOD opposite direction (top1 sim <= 0.0)
    let q = Tensor::f_stack(&[q0, q1, q2], 0)?.f_unsqueeze(0)?;
    let act = Tensor::f_ones([1, 3], (Kind::Bool, dev))?;
    let vuv = Tensor::f_from_slice(&[1.0_f32, 0.0, 1.0])?.f_view([1, 3])?;

    let out_p1 = ai.mix_with(&q, 0.8, Some(&act), Some(&vuv), 1.0, 0.45, 0.62)?;
    let out_p8 = ai.mix_with(&q, 0.8, Some(&act), Some(&vuv), 0.8, 0.45, 0.62)?;

    // Unvoiced frame 1: protect=1.0 leaves query untouched; protect=0.8 blends at 0.2*rate.
    let diff_p1 = (&out_p1.f_select(1, 1)? - &q.f_select(1, 1)?)
        .f_abs()?
        .f_max()?
        .f_double_value(&[])?;
    let diff_p8 = (&out_p8.f_select(1, 1)? - &q.f_select(1, 1)?)
        .f_abs()?
        .f_max()?
        .f_double_value(&[])?;
    assert!(diff_p1 < 1e-5, "protect=1.0 moved unvoiced frame by {diff_p1}");
    assert!(diff_p8 > 1e-3, "protect=0.8 did not blend unvoiced frame: {diff_p8}");

    // Frame 2 is opposite to bank rows -> OOD cosine gate cuts retrieval completely.
    let diff_ood = (&out_p8.f_select(1, 2)? - &q.f_select(1, 2)?)
        .f_abs()?
        .f_max()?
        .f_double_value(&[])?;
    assert!(diff_ood < 1e-5, "OOD frame leaked through cosine gate: {diff_ood}");
    Ok(())
}

#[test]
fn compute_active_mask_rejects_dc_and_60hz_808_accepts_440hz() -> Result<()> {
    let dev = Device::Cpu;
    let t50 = 20_i64;
    let n16 = 20 * 320 + 80;
    let m50 = Tensor::f_ones([1, t50], (Kind::Bool, dev))?;
    let t = (Tensor::f_arange(n16, (Kind::Float, dev))? / 16_000.0).f_unsqueeze(0)?;

    let wav_dc = Tensor::f_full([1, n16], 0.25, (Kind::Float, dev))?;
    let wav_60 = (&t * (2.0 * std::f64::consts::PI * 60.0)).f_sin()? * 0.3;
    let wav_440 = (&t * (2.0 * std::f64::consts::PI * 440.0)).f_sin()? * 0.1;

    assert_eq!(
        compute_active_mask(&wav_dc, None, &m50, -45.0)?
            .f_any()?
            .f_int64_value(&[])?,
        0
    );
    assert_eq!(
        compute_active_mask(&wav_60, None, &m50, -45.0)?
            .f_any()?
            .f_int64_value(&[])?,
        0
    );
    assert_eq!(
        compute_active_mask(&wav_440, None, &m50, -45.0)?
            .f_sum(Kind::Int64)?
            .f_int64_value(&[])?,
        t50
    );
    Ok(())
}

#[test]
fn plan_content_windows_and_cfm_initial_noise_guard() -> Result<()> {
    use super::pipeline::{CONTENT_STRIDE_SAMPLES_16K, CONTENT_WIN_SAMPLES_16K, plan_content_windows};

    for n_short in [400_usize, 200_000, CONTENT_WIN_SAMPLES_16K, CONTENT_WIN_SAMPLES_16K + 319] {
        assert_eq!(
            plan_content_windows(n_short, CONTENT_WIN_SAMPLES_16K, CONTENT_STRIDE_SAMPLES_16K),
            vec![(0, n_short)]
        );
    }

    for n_long in [CONTENT_WIN_SAMPLES_16K + 320, 736_100, 1_200_000] {
        let wins = plan_content_windows(n_long, CONTENT_WIN_SAMPLES_16K, CONTENT_STRIDE_SAMPLES_16K);
        assert!(wins.len() >= 2);
        let t50_full = (n_long - 400) / 320 + 1;
        let mut prev_s: Option<usize> = None;
        let mut covered_end = 0usize;
        for &(s, e) in &wins {
            assert_eq!(s % 320, 0);
            if let Some(ps) = prev_s {
                assert!(s > ps);
            }
            assert!(e - s >= CONTENT_WIN_SAMPLES_16K);
            let f_off = s / 320;
            let t_w = (e - s - 400) / 320 + 1;
            assert!(f_off <= covered_end);
            covered_end = covered_end.max(f_off + t_w);
            prev_s = Some(s);
        }
        assert_eq!(wins.last().unwrap().1, n_long);
        assert_eq!(covered_end, t50_full);
    }
    Ok(())
}

#[test]
fn vocoder_phase_continuous_across_chunk_boundary() -> Result<()> {
    let candidates = [
        Path::new("assets/vocoders/pc_nsf_hifigan_2025"),
        Path::new("/home/kanoyo/rvc_cfm_work/vocoders/pc_nsf_hifigan_2025/pc_nsf_hifigan_44.1k_hop512_128bin_2025.02"),
    ];
    let Some(vdir) = candidates.iter().copied().find(|p| p.is_dir()) else {
        return Ok(());
    };
    let dev = Device::Cpu;
    let voc = PcNsfHifiganGenerator::load(vdir, dev)?;
    let mel_ext = Nvc2MelExtractor::new(AudioConfig::default(), dev)?;
    let t_frames = 600_i64;
    let n_samp = t_frames * 512;
    let t = Tensor::f_arange(n_samp, (Kind::Float, dev))? / 44_100.0;
    let mut tone = Tensor::f_zeros([1, n_samp], (Kind::Float, dev))?;
    for k in 1..=8 {
        let kf = f64::from(k);
        tone = tone + ((&t * (2.0 * std::f64::consts::PI * 180.0 * kf)).f_sin()? * (0.25 / kf)).f_unsqueeze(0)?;
    }
    let mel_tone = mel_ext.forward(&tone)?.f_squeeze_dim(0)?;
    let actual_t = mel_tone.size()[1];
    let f0_const = Tensor::f_full([actual_t], 180.0, (Kind::Float, dev))?;
    let y_single = Vec::<f32>::try_from(
        voc.forward(&mel_tone.f_unsqueeze(0)?, &f0_const.f_unsqueeze(0)?)?
            .f_view([-1])?
            .f_to_device(Device::Cpu)?,
    )?;
    let y_trim = decode_context_trim(
        &voc,
        &mel_tone,
        &f0_const,
        DecodeWindow {
            sr: 44_100,
            hop_size: 512,
            core_sec: 6.0,
            ctx_frames: 16,
            xfade_ms: 15.0,
        },
    )?;
    let b_samp = ((6.0_f64 * 44_100.0 / 512.0).round() as usize) * 512;
    let lo = b_samp - 512;
    let hi = (b_samp + 1024).min(y_single.len()).min(y_trim.len());
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for i in lo..hi {
        let a = f64::from(y_single[i]);
        let b = f64::from(y_trim[i]);
        dot += a * b;
        na += a * a;
        nb += b * b;
    }
    let corr = dot / (na.sqrt() * nb.sqrt() + 1e-9);
    assert!(corr > 0.98, "vocoder boundary phase mismatch corr={corr:.4}");
    Ok(())
}

#[test]
fn gpu_formant_preserving_pitch_shift_preserves_vowel_formants() -> Result<()> {
    let dev = Device::Cpu;
    let n = 16_000_i64;
    let sr = 16_000.0_f64;
    let t = Tensor::f_arange(n, (Kind::Float, dev))? / sr;
    let f0 = 150.0_f64;
    let formants = [(700.0_f64, 90.0, 1.0), (1200.0, 120.0, 0.75), (2600.0, 180.0, 0.45)];
    let mut vowel = Tensor::f_zeros([n], (Kind::Float, dev))?;
    for k in 1..50 {
        let fk = f0 * f64::from(k);
        let h_env = 1.0 / f64::from(k).powf(0.7);
        let mut tf = 0.03_f64;
        for &(cf, bw, w) in &formants {
            tf += w / (1.0 + ((fk - cf) / bw).powi(2));
        }
        vowel = vowel + (&t * (2.0 * std::f64::consts::PI * fk)).f_sin()? * (h_env * tf);
    }
    let rms = vowel.f_square()?.f_mean(Kind::Float)?.f_sqrt()?.f_double_value(&[])?;
    let vowel = vowel * (0.15 / rms.max(1e-8));
    let wav = Tensor::f_stack(&[vowel.shallow_clone(), vowel], 0)?;
    let shifts = Tensor::f_from_slice(&[5.0_f32, 0.0])?;

    let raw = gpu_pitch_shift(&wav, &shifts, None)?;
    let fp = gpu_formant_preserving_pitch_shift(&wav, &shifts, None)?;
    assert!(fp.f_select(0, 1)?.f_equal(&wav.f_select(0, 1)?)?, "0.0 st item must be unchanged");

    // Check F0 moved to ~200 Hz (150 * 2^(5/12))
    let seg_fp = fp.f_select(0, 0)?.f_narrow(0, 2_000, 12_000)?;
    let rfft = seg_fp.f_fft_rfft(None, -1, "backward")?;
    let mag_lo = rfft.f_abs()?.f_narrow(0, 90, 105)?; // bins 90..195 cover 120..260 Hz (0.75s window)
    let best_idx = mag_lo.f_argmax(0, false)?.f_int64_value(&[])? + 90;
    let peak_hz = (best_idx as f64) * (sr / 12_000.0);
    let expected_f0 = 150.0 * (5.0_f64 / 12.0).exp2();
    assert!((peak_hz - expected_f0).abs() < 12.0, "peak_hz={peak_hz} vs {expected_f0}");

    // Compare Gaussian-smoothed log-mag envelope vs original on 125..4500 Hz
    let win = Tensor::f_hann_window_periodic(512, true, (Kind::Float, dev))?;
    let rad = 10_i64;
    let kx = Tensor::f_arange_start_step(-rad, rad + 1, 1, (Kind::Float, dev))?;
    let gauss_raw = (&kx / 3.5).f_square()?.f_mul_scalar(-0.5)?.f_exp()?;
    let gauss = (&gauss_raw / gauss_raw.f_sum(Kind::Float)?).f_view([1, 1, -1])?;
    let smooth_env = |sig: &Tensor| -> Result<Tensor> {
        let padded = sig.f_unsqueeze(0)?.f_unsqueeze(1)?.f_reflection_pad1d([256, 256])?.f_squeeze_dim(1)?;
        let stft = padded.f_stft(512, 128, 512, Some(&win), false, true, true, false)?;
        let mag = (stft.f_real()?.f_square()? + stft.f_imag()?.f_square()?).f_sqrt()?.f_clamp_min(1e-6)?.f_log()?;
        let t_stft = mag.size()[2];
        let bt = mag.f_permute([0, 2, 1])?.f_reshape([t_stft, 1, 257])?;
        let env = bt.f_reflection_pad1d([rad, rad])?.f_conv1d(&gauss, None::<&Tensor>, [1], [0], [1], 1)?.f_view([t_stft, 257])?;
        Ok(env
            .f_narrow(0, 16, t_stft - 32)?
            .f_narrow(1, 4, 141)?
            .f_mean_dim(&[0_i64][..], false, Kind::Float)?)
    };
    let e_orig = smooth_env(&wav.f_select(0, 0)?)?;
    let err_raw = (smooth_env(&raw.f_select(0, 0)?)? - &e_orig).f_abs()?.f_mean(Kind::Float)?.f_double_value(&[])?;
    let err_fp = (smooth_env(&fp.f_select(0, 0)?)? - &e_orig).f_abs()?.f_mean(Kind::Float)?.f_double_value(&[])?;
    assert!(err_fp < 0.5 * err_raw, "err_fp={err_fp:.4} must be < 0.5 * err_raw={err_raw:.4}");
    Ok(())
}

#[test]
fn should_load_ref_pretrain_skips_auto_load_when_null_cfg_distilled() {
    let default_opts = Nvc2Options::default();
    assert!(!should_load_ref_pretrain(true, &default_opts, None));
    assert!(!should_load_ref_pretrain(true, &default_opts, Some("   ")));
    assert!(should_load_ref_pretrain(false, &default_opts, None));
    assert!(should_load_ref_pretrain(false, &default_opts, Some("")));
    assert!(!should_load_ref_pretrain(false, &default_opts, Some("none")));
    assert!(!should_load_ref_pretrain(false, &default_opts, Some(" OFF ")));
    assert!(should_load_ref_pretrain(
        true,
        &default_opts,
        Some("assets/pretrained_nvc2/nvc_v2.pt")
    ));
    let explicit_opts = Nvc2Options {
        vocoder: None,
        ref_pretrain: Some(PathBuf::from("pretrain.pt")),
    };
    assert!(should_load_ref_pretrain(true, &explicit_opts, Some("none")));
}

#[test]
fn v3_perceiver_xattn_spkbank_apg_matches_python_numerically() -> Result<()> {
    let py = Path::new("/home/kanoyo/Projects/NVC/.venv/bin/python");
    if !py.is_file() {
        return Ok(());
    }
    let tmp = tempfile::tempdir()?;
    let script = r#"
import sys, json, torch
from dataclasses import asdict
from pathlib import Path
sys.path.insert(0, "/home/kanoyo/Проекты/gem-rvc-rs")
from nvc2.config import AudioConfig, ModelConfig
from nvc2.model import Nvc2Cfm
from nvc2.checkpoint import atomic_save

out = Path(sys.argv[1])
torch.manual_seed(1337)
B, T, T_ref = 2, 16, 20
acfg = AudioConfig(n_mels=16)

for mode in ("perceiver", "spkbank"):
    mcfg = ModelConfig(
        content_in_dim=32, bottleneck_dim=16, content_dim=32,
        f0_embed_dim=16, rms_embed_dim=8, model_dim=64, num_heads=4,
        convnext_layers=1, dit_layers=2, ffn_hidden=128, adaln_bottleneck=32,
        n_mels=16, num_speakers=4,
        use_decoupled_adaln=True,
        use_timbre_xattn=True,
        timbre_tokens=8,
        timbre_xattn_every=1,
        use_timbre_perceiver=(mode == "perceiver"),
    )
    cfm = Nvc2Cfm(mcfg).eval()
    # Non-zero initialize last adaln weights so cross-attention & modulation are exercised!
    with torch.no_grad():
        for blk in cfm.blocks:
            blk.adaln[-1].weight.normal_(0.0, 0.05)
            blk.adaln[-1].bias.normal_(0.0, 0.05)
        cfm.final_adaln[-1].weight.normal_(0.0, 0.05)
        cfm.final_adaln[-1].bias.normal_(0.0, 0.05)

    x_t = torch.randn(B, 16, T)
    t = torch.tensor([0.25, 0.75])
    c = torch.randn(B, T, 32)
    f0 = torch.randn(B, T, 19)
    rms = torch.randn(B, T)
    hm = torch.randn(B, 16, T)
    sids = torch.tensor([1, 3], dtype=torch.long)
    mel_ref = torch.randn(B, 16, T_ref)
    ref_mask = torch.ones(B, T_ref, dtype=torch.bool)
    ref_mask[1, -4:] = False
    noise = torch.randn(B, 16, T)

    with torch.no_grad():
        if mode == "perceiver":
            v_out = cfm(x_t, t, c, f0, rms, None, harm_mel=hm, mel_ref=mel_ref, ref_mask=ref_mask)
            s_apg = cfm.sample(
                c, f0, rms, None, harm_mel=hm, steps=3, method="midpoint", schedule="fine_end",
                cfg_scale=1.2, cfg_mode="apg", apg_eta=0.1, initial_noise=noise,
                mel_ref=mel_ref, ref_mask=ref_mask,
            )
            toks_ref = cfm.timbre_perceiver(mel_ref, ref_mask=ref_mask)
            baked = torch.cat([toks_ref.mean(dim=0, keepdim=True), cfm.null_timbre_tokens], dim=0)
        else:
            v_out = cfm(x_t, t, c, f0, rms, sids, harm_mel=hm)
            s_apg = cfm.sample(
                c, f0, rms, sids, harm_mel=hm, steps=3, method="midpoint", schedule="fine_end",
                cfg_scale=1.2, cfg_mode="apg", apg_eta=0.1, initial_noise=noise,
            )
            baked = torch.zeros(1)

    atomic_save({
        "audio_cfg": asdict(acfg),
        "model_cfg": asdict(mcfg),
        "cfm": cfm.state_dict(),
        "io": {
            "x_t": x_t, "t": t, "c": c, "f0": f0, "rms": rms, "hm": hm,
            "sids": sids, "mel_ref": mel_ref, "ref_mask": ref_mask, "noise": noise,
            "v_out": v_out, "s_apg": s_apg, "baked": baked,
        },
    }, out / f"{mode}.pt")
"#;
    let status = std::process::Command::new(py)
        .env("CUDA_VISIBLE_DEVICES", "")
        .arg("-c")
        .arg(script)
        .arg(tmp.path())
        .status()?;
    assert!(status.success(), "python parity fixture generation failed");

    for mode in ["perceiver", "spkbank"] {
        let path = tmp.path().join(format!("{mode}.pt"));
        let mut ckpt = Checkpoint::open(&path)?;
        let mcfg = ModelConfig::from_json(&ckpt.metadata("model_cfg")?.unwrap())?;
        let cfm_w = Weights::new(ckpt.weights(Some("cfm"), Device::Cpu)?);
        let cfm = Nvc2Cfm::from_weights(cfm_w, mcfg.clone(), Device::Cpu)?;
        let io = Weights::new(ckpt.weights(Some("io"), Device::Cpu)?);

        let x_t = io.get("x_t")?;
        let t = io.get("t")?;
        let c = io.get("c")?;
        let f0 = io.get("f0")?;
        let rms = io.get("rms")?;
        let hm = io.get("hm")?;
        let sids = io.get("sids")?;
        let mel_ref = io.get("mel_ref")?;
        let ref_mask = io.get("ref_mask")?;
        let noise = io.get("noise")?;
        let py_v = io.get("v_out")?;
        let py_apg = io.get("s_apg")?;
        let g = Tensor::from(1.2_f32);

        let cond = cfm.encode_condition(c, f0, rms, None)?;
        let (rs_v, rs_apg) = if mode == "perceiver" {
            let v = cfm.forward_with_cond_full(
                x_t, t, &cond, None, Some(hm), None, Some(mel_ref), Some(ref_mask), None,
            )?;
            let s = cfm.sample_full(
                c, f0, rms, None, Some(hm), None, 3, OdeMethod::Midpoint, OdeSchedule::FineEnd,
                None, Some(&g), CfgMode::Apg, 0.1, 1.0, None, Some(noise), Some(mel_ref), Some(ref_mask),
            )?;
            // Also verify TimbrePerceiver -> baked_timbre_tokens finetune initialization parity!
            let ft_w = Weights::new(ckpt.weights(Some("cfm"), Device::Cpu)?);
            let ft_cfm = Nvc2Cfm::from_pretrain_for_finetune_with_artist(
                ft_w, &mcfg, Device::Cpu, Some((mel_ref, Some(ref_mask))),
            )?;
            assert!(ft_cfm.cfg.use_baked_timbre_tokens && !ft_cfm.cfg.use_timbre_perceiver);
            let baked_rs = ft_cfm
                .parameters()
                .into_iter()
                .find(|(k, _)| k == "baked_timbre_tokens")
                .unwrap()
                .1;
            let baked_diff = (&baked_rs - io.get("baked")?)
                .f_abs()?
                .f_max()?
                .f_double_value(&[])?;
            assert!(baked_diff < 1e-4, "perceiver baked_timbre_tokens diff={baked_diff}");
            let v_baked = ft_cfm.forward(
                x_t, t, c, f0, rms, Some(&Tensor::from_slice(&[0_i64, 1])), Some(hm), None,
            )?;
            assert!(bool::try_from(v_baked.f_isfinite()?.f_all()?)?);
            (v, s)
        } else {
            let v = cfm.forward_with_cond_full(
                x_t, t, &cond, Some(sids), Some(hm), None, None, None, None,
            )?;
            let s = cfm.sample_full(
                c, f0, rms, Some(sids), Some(hm), None, 3, OdeMethod::Midpoint, OdeSchedule::FineEnd,
                None, Some(&g), CfgMode::Apg, 0.1, 1.0, None, Some(noise), None, None,
            )?;
            (v, s)
        };

        let v_diff = (&rs_v - py_v).f_abs()?.f_max()?.f_double_value(&[])?;
        let apg_diff = (&rs_apg - py_apg).f_abs()?.f_max()?.f_double_value(&[])?;
        assert!(v_diff < 1e-4, "{mode} forward max_abs_diff={v_diff}");
        assert!(apg_diff < 1e-4, "{mode} sample(apg) max_abs_diff={apg_diff}");
    }
    Ok(())
}
