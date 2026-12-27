"""Unit and parity tests for NVC v2 components before local pilot pretrain."""

from __future__ import annotations

import importlib.util
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .bottleneck import (
    InvBottleneck,
    SpeakerAdversary,
    compute_cov_loss,
    compute_invariance_loss,
    compute_var_loss,
    effective_rank,
    mean_pair_cosine,
)
from .checkpoint import atomic_save
from .config import AudioConfig, ModelConfig, TrainConfig
from .content import MaskedHubertExtractor, active_frame_norm, active_instance_norm, resample_content_to_mel
from .dataset import HierarchicalGroupSampler, PilotShardDataset, SingleArtistDataset
from .engine import inject_silence_batch
from .losses import Nvc2SpectralLoss, energy_balanced_flow_loss
from .mel import BigVGANMelExtractor, build_harmonic_mel_comb, extract_log_rms_86hz
from .model import Nvc2Cfm
from .perturb import (
    gpu_acoustic_degrade,
    gpu_formant_preserving_pitch_shift,
    gpu_pitch_shift,
    gpu_timbre_perturb,
    praat_psola_pitch_shift,
    praat_psola_pitch_shift_batch,
)
from .pitch import align_f0_vuv_to_mel, apply_f0_dropout, encode_f0_features
from .retrieval import ArtistIndex, build_index
from .validation import check_catastrophic
from .vocoder import decode_pc_nsf_context_trim, interp_f0_uv, load_pc_nsf_hifigan_fp32


class Nvc2Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.assets_dir = Path("assets")
        self.vocoder_dir = (
            Path("vocoders/pc_nsf_hifigan_2025")
            if Path("vocoders/pc_nsf_hifigan_2025").is_dir()
            else Path("assets/vocoders/pc_nsf_hifigan_2025")
        )

    def test_mel_extractor_openvpi_parity_and_roundtrip(self) -> None:
        wav2mel_path = Path("vocoders/SingingVocoders/utils/wav2mel.py")
        if not wav2mel_path.is_file():
            self.skipTest("Missing vocoders/SingingVocoders/utils/wav2mel.py")
        spec = importlib.util.spec_from_file_location("wav2mel", str(wav2mel_path))
        wav2mel = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(wav2mel)

        acfg = AudioConfig(
            mel_mean_128=tuple(-4.0 - 0.03 * i for i in range(128)),
            mel_std_128=tuple(1.5 + 0.005 * i for i in range(128)),
        )
        mel_ext = BigVGANMelExtractor(acfg).to(self.device)
        ov_fn = wav2mel.PitchAdjustableMelSpectrogram(
            sample_rate=44_100, n_fft=2048, win_length=2048, hop_length=512, f_min=40, f_max=16_000, n_mels=128
        )
        wav = 0.35 * torch.randn((2, acfg.crop_samples), device=self.device)
        # SpeechBrain import toggles TF32 ("high"), which rounds 10-bit mel matmuls by ~5e-4; check exact FP32 parity.
        prev_prec = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest")
        try:
            m_nvc = mel_ext(wav)
            m_ov = torch.log(torch.clamp(ov_fn(wav), min=1e-5))
        finally:
            torch.set_float32_matmul_precision(prev_prec)
        self.assertLess(float((m_nvc - m_ov).abs().max().item()), 1e-5)

        rec = mel_ext.denormalize(mel_ext.normalize(m_nvc))
        self.assertLess(float((rec - m_nvc).abs().max().item()), 1e-5)

        rms_zero = extract_log_rms_86hz(torch.zeros((1, acfg.crop_samples), device=self.device), acfg)
        self.assertLessEqual(float(rms_zero.max().item()), -1.99)

    def test_pc_nsf_vocoder_f0_interp_silence_and_context_trim(self) -> None:
        if not self.vocoder_dir.is_dir():
            self.skipTest("Missing vocoders/pc_nsf_hifigan_2025")
        z = torch.zeros((2, 32), device=self.device)
        self.assertEqual(float(interp_f0_uv(z).abs().max().item()), 0.0)

        f0_mix = torch.tensor([[0.0, 200.0, 0.0, 0.0, 400.0, 0.0, 0.0, 0.0, 250.0, 0.0]], device=self.device)
        f0_raw0 = interp_f0_uv(f0_mix)
        self.assertTrue(torch.equal(f0_raw0, f0_mix))

        f0_short2 = interp_f0_uv(f0_mix, max_uv_interp_frames=2)
        self.assertEqual(float(f0_short2[0, 0].item()), 0.0)
        self.assertAlmostEqual(float(f0_short2[0, 2].item()), 200.0 * (2.0 ** (1.0 / 3.0)), places=2)
        self.assertAlmostEqual(float(f0_short2[0, 3].item()), 200.0 * (2.0 ** (2.0 / 3.0)), places=2)
        self.assertEqual(float(f0_short2[0, 5:8].abs().max().item()), 0.0)
        self.assertEqual(float(f0_short2[0, 9].item()), 0.0)

        f0_full = interp_f0_uv(f0_mix, max_uv_interp_frames=-1)
        self.assertTrue(bool((f0_full > 150.0).all()))
        self.assertAlmostEqual(float(f0_full[0, 0].item()), 200.0, places=3)
        self.assertAlmostEqual(float(f0_full[0, 2].item()), 200.0 * (2.0 ** (1.0 / 3.0)), places=2)

        voc = load_pc_nsf_hifigan_fp32(self.vocoder_dir, self.device)
        mel_ext = BigVGANMelExtractor(AudioConfig()).to(self.device)
        sil_w = torch.zeros((1, 2 * 44_100), device=self.device)
        sil_m = mel_ext(sil_w)
        sil_f0 = torch.zeros((1, sil_m.shape[-1]), device=self.device)
        with torch.no_grad():
            y_sil = voc(sil_m, interp_f0_uv(sil_f0)).squeeze()
        sil_db = 20.0 * float(torch.log10(y_sil.square().mean().sqrt().clamp_min(1e-12)).item())
        self.assertLessEqual(sil_db, -95.0)

        long_T = 689
        long_m = torch.full((128, long_T), -6.0, device=self.device)
        long_f0 = torch.full((long_T,), 220.0, device=self.device)
        long_f0[:30] = 0.0
        y_long = decode_pc_nsf_context_trim(voc, long_m, long_f0)
        self.assertEqual(len(y_long), long_T * 512)
        self.assertTrue(bool(np.isfinite(y_long).all()))

        # Verify phase continuity across 6s chunk boundary (517 frames) on sustained harmonic tone
        t_v = torch.arange(long_T * 512, device=self.device, dtype=torch.float32) / 44_100.0
        tone = sum((0.3 / k) * torch.sin(2.0 * math.pi * 180.0 * k * t_v) for k in range(1, 10)).unsqueeze(0)
        mel_tone = mel_ext(tone).squeeze(0)
        f0_const = torch.full((mel_tone.shape[-1],), 180.0, device=self.device)
        with torch.no_grad():
            y_single = voc(mel_tone.unsqueeze(0), f0_const.unsqueeze(0)).squeeze().cpu().numpy()
        y_trim = decode_pc_nsf_context_trim(voc, mel_tone, f0_const, core_sec=6.0, ctx_frames=16, xfade_ms=15.0)
        b_samp = round(6.0 * 44_100 / 512) * 512
        # Check waveform correlation across the 6s crossfade zone [b_samp-512 .. b_samp+1024]
        seg_s = y_single[b_samp - 512 : b_samp + 1024]
        seg_t = y_trim[b_samp - 512 : b_samp + 1024]
        corr = float(np.dot(seg_s, seg_t) / (np.linalg.norm(seg_s) * np.linalg.norm(seg_t) + 1e-9))
        self.assertGreater(corr, 0.98, f"vocoder boundary phase mismatch corr={corr:.4f}")
        del voc

    def test_quiet_pause_no_gain_jitter(self) -> None:
        acfg = AudioConfig()
        wav = torch.zeros((2, acfg.crop_samples), device=self.device)
        wav[:, : acfg.crop_samples // 2] = 0.001  # -60 dBFS quiet pause
        wav[:, acfg.crop_samples // 2 :] = 0.25   # loud voice
        r0 = extract_log_rms_86hz(wav, acfg, gain_jitter_db=0.0)
        r1 = extract_log_rms_86hz(wav, acfg, gain_jitter_db=6.0)
        # Quiet pause frames (exclude transition edge) must stay untouched by jitter
        self.assertLess(float((r0[:, :100] - r1[:, :100]).abs().max().item()), 1e-6)

    def test_harmonic_mel_comb_peaks_and_unvoiced_zero(self) -> None:
        mel_ext = BigVGANMelExtractor(AudioConfig()).to(self.device)
        f0 = torch.tensor([[220.0, 220.0, 0.0, 330.0]], device=self.device)
        vuv = torch.tensor([[0.95, 0.01, 0.95, 0.95]], device=self.device)
        hm = build_harmonic_mel_comb(f0, vuv, mel_ext)
        self.assertTrue(torch.isfinite(hm).all())
        self.assertEqual(hm.shape, (1, 128, 4))
        self.assertLess(float(hm[:, :, 1].abs().max().item()), 1e-6)
        self.assertLess(float(hm[:, :, 2].abs().max().item()), 1e-6)
        peak_idx = int(hm[0, :, 0].argmax().item())
        peak_hz = float(mel_ext.mel_centers_hz[peak_idx].item())
        self.assertLess(abs(peak_hz - 220.0), 80.0)

        f0_ramp = torch.tensor([0.0, 100.0, 200.0, 400.0, 0.0], device=self.device)
        vuv_ramp = torch.tensor([0.0, 0.9, 0.95, 0.9, 0.0], device=self.device)
        f0_ll, _ = align_f0_vuv_to_mel(f0_ramp, vuv_ramp, 4, centered=True, offset=0.0, mode="loglin")
        f0_nr, _ = align_f0_vuv_to_mel(f0_ramp, vuv_ramp, 4, centered=True, offset=0.5, mode="nearest")
        exp_f1 = 2.0 ** (math.log2(100.0) + (512.0 * 100.0 / 44_100.0 - 1.0) * (math.log2(200.0) - math.log2(100.0)))
        self.assertEqual(float(f0_ll[0].item()), 0.0)
        self.assertAlmostEqual(float(f0_ll[1].item()), exp_f1, places=2)
        self.assertAlmostEqual(float(f0_nr[1].item()), 200.0, places=3)

    def test_contentvec_l7_early_exit_matches_full_model(self) -> None:
        enc_dir = self.assets_dir / "contentvec"
        if not enc_dir.is_dir():
            self.skipTest("Missing assets/contentvec")
        ext_fast = MaskedHubertExtractor(enc_dir, layer=7, do_normalize=False, dtype=torch.float32).to(self.device)
        self.assertTrue(ext_fast._truncated)
        # Build untruncated reference by overriding layer=12 and indexing L7
        ext_full = MaskedHubertExtractor(enc_dir, layer=12, do_normalize=False, dtype=torch.float32).to(self.device)
        ext_full.layer = 7
        ext_full._truncated = False

        wav = 0.15 * torch.randn((2, 3 * 16_000), device=self.device)
        lens = torch.tensor([24_000, 48_000], device=self.device)
        h_fast, m_fast = ext_fast(wav, lens)
        h_ref, m_ref = ext_full(wav, lens)
        self.assertTrue(torch.equal(m_fast, m_ref))
        diff = float((h_fast - h_ref).abs().max().item())
        self.assertLess(diff, 1e-4, f"L7 early-exit parity mismatch: {diff}")

    def test_active_instance_norm_silence_and_active_stats(self) -> None:
        from .content import _compute_active_mask
        B, T, D = 2, 100, 32
        h = torch.randn((B, T, D), device=self.device) * 3.0 + 2.0
        wav16 = torch.zeros((B, 100 * 320 + 80), device=self.device)
        t_act = torch.arange(50 * 320, device=self.device, dtype=torch.float32) / 16_000.0
        wav16[0, : 50 * 320] = 0.15 * torch.sin(2.0 * math.pi * 440.0 * t_act)  # 440 Hz active first half only
        m50 = torch.ones((B, T), dtype=torch.bool, device=self.device)
        out, act = active_instance_norm(h, wav16, None, m50, rms_db_thr=-45.0)
        self.assertFalse(bool(act[1].any()))
        self.assertLess(float(out[1].abs().max().item()), 1e-6)
        self.assertLess(float(out[0, ~act[0]].abs().max().item()), 1e-6)
        mean_act = out[0, act[0]].mean(dim=0).abs().max().item()
        std_err = (out[0, act[0]].std(dim=0, unbiased=False) - 1.0).abs().max().item()
        self.assertLess(float(mean_act), 1e-4)
        self.assertLess(float(std_err), 1e-3)

        # Bandpass act50 must reject DC and 60 Hz 808 sub-bass bleed while accepting 440 Hz voice
        t_wave = torch.arange(wav16.shape[1], device=self.device, dtype=torch.float32) / 16_000.0
        wav_dc = torch.full((1, wav16.shape[1]), 0.25, device=self.device)
        wav_60 = (0.3 * torch.sin(2.0 * math.pi * 60.0 * t_wave)).unsqueeze(0)
        self.assertFalse(bool(_compute_active_mask(wav_dc, None, m50[:1], rms_db_thr=-45.0).any()))
        self.assertFalse(bool(_compute_active_mask(wav_60, None, m50[:1], rms_db_thr=-45.0).any()))

    def test_active_frame_norm_sustained_vowel_and_chunk_invariance(self) -> None:
        torch.manual_seed(7)
        base_vec = torch.randn((32,), device=self.device) * 2.0 + 1.5
        h_full = base_vec.view(1, 1, 32).expand(1, 100, 32).clone()
        wav_full = torch.zeros((1, 100 * 320 + 80), device=self.device)
        t_wav = torch.arange(60 * 320, device=self.device, dtype=torch.float32) / 16_000.0
        wav_full[0, : 60 * 320] = 0.2 * torch.sin(2.0 * math.pi * 440.0 * t_wav)
        m_full = torch.ones((1, 100), dtype=torch.bool, device=self.device)

        # Verify time-axis InstanceNorm collapses constant vowel frames while active_frame_norm preserves them
        out_in, act_in = active_instance_norm(h_full, wav_full, None, m_full, rms_db_thr=-45.0)
        self.assertLess(float(out_in[0, act_in[0]].norm(dim=-1).max().item()), 1e-2)

        out_fn, act_fn = active_frame_norm(h_full, wav_full, None, m_full, rms_db_thr=-45.0)
        self.assertEqual(int(act_fn.sum().item()), 60)
        self.assertLess(float(out_fn[0, 60:].abs().max().item()), 1e-6)
        cos = torch.nn.functional.cosine_similarity(out_fn[0, :60], out_fn[0, :1].expand(60, -1), dim=-1)
        self.assertGreater(float(cos.min().item()), 0.9999)
        self.assertGreater(float(out_fn[0, 0].norm().item()), 1.0)

        # Verify exact chunk-length invariance (3.5s slice vs 6.0s clip)
        out_slice, act_slice = active_frame_norm(h_full[:, :40], wav_full[:, : 40 * 320 + 80], None, m_full[:, :40], rms_db_thr=-45.0)
        self.assertTrue(torch.equal(act_slice[0], act_fn[0, :40]))
        self.assertLess(float((out_slice - out_fn[:, :40]).abs().max().item()), 1e-6)

        # Verify legacy ModelConfig compatibility fallback
        self.assertEqual(ModelConfig.from_dict({"use_active_in": True}).content_norm, "active_in")
        self.assertEqual(ModelConfig.from_dict({"use_active_in": False}).content_norm, "none")
        self.assertEqual(ModelConfig().content_norm, "frame_ln")

    def test_inv_bottleneck_bn_anti_collapse_and_eval_chunk_invariance(self) -> None:
        torch.manual_seed(17)
        bn = InvBottleneck(768, 256, 512, use_bn=True).to(self.device)
        bn.train()
        h_bias = torch.randn((4, 80, 768), device=self.device) + 5.0
        act = torch.ones((4, 80), dtype=torch.bool, device=self.device)
        act[:, 60:] = False

        _, rep, z = bn(h_bias, act, update_stats=True)
        flat_rep = rep[act]
        self.assertLess(float(flat_rep.mean(dim=0).abs().max().item()), 1e-4)
        ch_std = flat_rep.std(dim=0, unbiased=False)
        self.assertGreater(float(ch_std.min().item()), 0.95)
        self.assertLess(float(ch_std.max().item()), 1.05)
        self.assertLess(mean_pair_cosine(z, act), 0.15)
        self.assertGreater(effective_rank(z, act), 40.0)
        self.assertLess(float(compute_var_loss(rep, act).item()), 1e-5)
        l_cov, _ = compute_cov_loss(rep, act)
        self.assertGreater(float(l_cov.item()), 0.1)

        # update_stats=False must not mutate BN running buffers
        rm_before = bn.bn_pre.running_mean.clone()
        rv_before = bn.bn_pre.running_var.clone()
        nb_before = int(bn.bn_pre.num_batches_tracked.item())
        _ = bn(h_bias * 2.0 + 3.0, act, update_stats=False)
        self.assertEqual(float((bn.bn_pre.running_mean - rm_before).abs().max().item()), 0.0)
        self.assertEqual(float((bn.bn_pre.running_var - rv_before).abs().max().item()), 0.0)
        self.assertEqual(int(bn.bn_pre.num_batches_tracked.item()), nb_before)

        # eval() must be strictly frame-wise, chunk-invariant, and safe on sustained vowels
        bn.eval()
        vowel_vec = torch.randn((1, 1, 768), device=self.device) + 2.0
        h_vowel = vowel_vec.expand(1, 100, 768).clone()
        act_v = torch.ones((1, 100), dtype=torch.bool, device=self.device)
        act_v[0, 60:] = False
        c_full, r_full, z_full = bn(h_vowel, act_v)
        c_slice, r_slice, z_slice = bn(h_vowel[:, :40], act_v[:, :40])
        self.assertLess(float((c_slice - c_full[:, :40]).abs().max().item()), 1e-6)
        self.assertLess(float((r_slice - r_full[:, :40]).abs().max().item()), 1e-5)
        self.assertLess(float((z_slice - z_full[:, :40]).abs().max().item()), 1e-6)
        self.assertEqual(float(c_full[0, 60:].abs().max().item()), 0.0)
        self.assertEqual(float(z_full[0, 60:].abs().max().item()), 0.0)
        cos_v = torch.nn.functional.cosine_similarity(z_full[0, :60], z_full[0, :1].expand(60, -1), dim=-1)
        self.assertGreater(float(cos_v.min().item()), 0.9999)
        self.assertGreater(float(z_full[0, 0].norm().item()), 0.99)

        # Backward compatibility with Pass 7/8/9 checkpoints without use_bn_bottleneck
        self.assertFalse(ModelConfig.from_dict({"use_active_in": True}).use_bn_bottleneck)
        self.assertTrue(ModelConfig().use_bn_bottleneck)
        p8_ckpt = Path("runs/nvc2_pass8_pilot/ckpt_12000.pt")
        if p8_ckpt.is_file():
            blob = torch.load(str(p8_ckpt), map_location="cpu", weights_only=False)
            p8_mcfg = ModelConfig.from_dict(blob["model_cfg"])
            self.assertFalse(p8_mcfg.use_bn_bottleneck)
            bn8 = InvBottleneck(p8_mcfg.content_in_dim, p8_mcfg.bottleneck_dim, p8_mcfg.content_dim, use_bn=p8_mcfg.use_bn_bottleneck)
            bn8.load_state_dict(blob["bottleneck"], strict=True)

    def test_inject_silence_variants(self) -> None:
        acfg = AudioConfig()
        B = 12
        wav44 = torch.ones((B, acfg.crop_samples)) * 0.2
        wav16 = torch.ones((B, round(acfg.crop_samples * acfg.analysis_sr / acfg.sr))) * 0.2
        v44 = torch.full((B,), acfg.crop_samples, dtype=torch.long)
        v16 = torch.full((B,), wav16.shape[1], dtype=torch.long)
        vm = torch.full((B,), acfg.crop_frames, dtype=torch.long)
        f0 = torch.full((B, 350), 220.0)
        vuv = torch.ones((B, 350))
        inject_silence_batch(wav44, wav16, v44, v16, vm, f0, vuv, acfg, prob=1.0)
        self.assertTrue((f0.min(dim=1).values == 0.0).all())
        self.assertTrue((vuv.min(dim=1).values == 0.0).all())
        self.assertTrue((wav44.abs().max(dim=1).values <= 0.2001).all())

    def test_spectral_loss_voiced_hiss_and_unvoiced_hf(self) -> None:
        acfg = AudioConfig()
        self.assertEqual(TrainConfig().hf_weight_lambda, 0.0)
        mel_ext = BigVGANMelExtractor(acfg).to(self.device)
        spec_loss = Nvc2SpectralLoss(mel_ext).to(self.device)

        B, T = 1, 64
        # Loud vocal frames matching Lovern (~ -4.3 log-mel -> +0.68 normalized)
        mel_tgt = torch.full((B, 128, T), (-4.3 - acfg.mel_mean) / acfg.mel_std, device=self.device)
        f0 = torch.full((B, T), 240.0, device=self.device)
        vuv = torch.ones((B, T), device=self.device)
        f0[:, T // 2 :] = 0.0
        vuv[:, T // 2 :] = 0.0
        mask = torch.ones((B, T), dtype=torch.bool, device=self.device)
        t = torch.zeros((B,), device=self.device)

        u_tgt = torch.zeros_like(mel_tgt)
        v_pred = torch.zeros_like(mel_tgt)
        v_pred[:, spec_loss.band_6_16, :] = 2.0 * math.log(10.0) / (20.0 * acfg.mel_std)  # +2 dB excess in 6-16 kHz

        loss, terms = spec_loss(v_pred, u_tgt, mel_tgt, t, mask, f0, vuv)
        self.assertTrue(torch.isfinite(loss))
        one_db_norm = math.log(10.0) / (20.0 * acfg.mel_std)
        self.assertAlmostEqual(float(terms["hiss_voiced"].item()), one_db_norm, places=5)
        self.assertAlmostEqual(float(terms["unvoiced_hf"].item()), 2.0 * one_db_norm, places=5)

    def test_end_to_end_train_step_native_cfg_and_checkpoint(self) -> None:
        acfg = AudioConfig()
        mcfg = ModelConfig(num_speakers=4, dit_layers=2, convnext_layers=1)
        mel_ext = BigVGANMelExtractor(acfg).to(self.device)
        spec_loss = Nvc2SpectralLoss(mel_ext).to(self.device)
        bn = InvBottleneck(768, 256, 512).to(self.device)
        adv = SpeakerAdversary(256, 4).to(self.device)
        cfm = Nvc2Cfm(mcfg).to(self.device)
        ref_cfm = Nvc2Cfm(ModelConfig(num_speakers=8, dit_layers=2, convnext_layers=1)).to(self.device)

        B, T = 2, acfg.crop_frames
        wav44 = 0.2 * torch.randn((B, acfg.crop_samples), device=self.device)
        mel_tgt = mel_ext.normalize(mel_ext(wav44))
        f0 = torch.full((B, T), 200.0, device=self.device)
        vuv = torch.ones((B, T), device=self.device)
        rms = extract_log_rms_86hz(wav44, acfg)
        feats = encode_f0_features(f0, vuv, harmonics=mcfg.f0_harmonics)
        hm = build_harmonic_mel_comb(f0, vuv, mel_ext)

        h50_c = torch.randn((B, 174, 768), device=self.device)
        h50_p = torch.randn((B, 174, 768), device=self.device)
        m50 = torch.ones((B, 174), dtype=torch.bool, device=self.device)
        c50, rep, z_p = bn(h50_p, m50, update_stats=False)
        _, _, z_c = bn(h50_c, m50, update_stats=True)
        c512, mel_m = resample_content_to_mel(c50, m50, T)

        t = torch.tensor([0.3, 0.7], device=self.device)
        eps = torch.randn_like(mel_tgt)
        v_pred = cfm((1 - t.view(2, 1, 1)) * eps + t.view(2, 1, 1) * mel_tgt, t, c512, feats, rms, torch.tensor([0, 4], device=self.device), harm_mel=hm, mask=mel_m)
        lf, _ = energy_balanced_flow_loss(v_pred, mel_tgt - eps, mel_m, mel_ext.mel_centers_hz, t=t)
        ls, sterms = spec_loss(v_pred, mel_tgt - eps, mel_tgt, t, mel_m, f0, vuv)
        self.assertEqual(set(sterms.keys()), {"contrast", "interharmonic", "delta", "hiss_voiced", "unvoiced_hf"})
        li = compute_invariance_loss(z_c, z_p, m50)
        lc, _ = compute_cov_loss(rep, m50)
        lv = compute_var_loss(rep, m50)
        la, _ = adv(z_p * math.sqrt(bn.rep_dim), m50, torch.tensor([0, 1], device=self.device), lambd=0.4)
        (lf + ls + li + lc + lv + la).backward()

        for name, p in list(cfm.named_parameters()) + list(bn.named_parameters()):
            self.assertIsNotNone(p.grad, f"Missing grad on {name}")
            self.assertTrue(torch.isfinite(p.grad).all(), f"Non-finite grad on {name}")

        # Verify scalar CFG, vector frequency-tapered native CFG, ref_cfm CFG, and vector temperature
        s_out = cfm.sample(c512, feats, rms, torch.tensor([0, 1], device=self.device), harm_mel=hm, steps=4, cfg_scale=0.35, seed=1)
        g_vec = torch.linspace(0.4, 0.0, 128, device=self.device).view(1, 128, 1)
        t_vec = torch.linspace(0.9, 0.6, 128, device=self.device)
        v_out = cfm.sample(c512, feats, rms, torch.tensor([0, 1], device=self.device), harm_mel=hm, steps=4, cfg_scale=g_vec, temperature=t_vec, ref_cfm=ref_cfm, seed=1)
        self.assertTrue(torch.isfinite(s_out).all() and torch.isfinite(v_out).all())

        # Checkpoint roundtrip preserves scalar and vocoder_type fields
        with tempfile.TemporaryDirectory() as td:
            p_ck = Path(td) / "ck.pt"
            atomic_save({"audio_cfg": acfg.__dict__}, p_ck)
            loaded = AudioConfig(**torch.load(p_ck, map_location="cpu", weights_only=False)["audio_cfg"])
            self.assertEqual(loaded.fmin, 40.0)
            self.assertEqual(loaded.fmax, 16_000.0)
            self.assertEqual(loaded.vocoder_type, "pc_nsf_hifigan")

    def test_artist_index_excludes_heldout_and_active_only_mix(self) -> None:
        audio_p = Path("audio/lovern.flac")
        if not audio_p.is_file():
            self.skipTest("Missing audio/lovern.flac")
        import soundfile as sf
        info = sf.info(str(audio_p))
        # Dummy fast encoder checking sample boundaries
        class _DummyEnc(nn.Module):
            def forward(self, wav16):
                B, N = wav16.shape
                T = N // 320
                return torch.ones((B, T, 768), device=wav16.device), torch.ones((B, T), dtype=torch.bool, device=wav16.device)
        idx_feats = build_index(audio_p, _DummyEnc(), self.device, AudioConfig(), heldout_tail_sec=180.0)
        self.assertGreater(len(idx_feats), 100)
        self.assertLessEqual(len(idx_feats), int((info.frames / info.samplerate - 180.0 + 1.0) * 50))
        ai = ArtistIndex(idx_feats[:64].float(), 768, self.device)
        x = torch.zeros((1, 10, 768), device=self.device)
        x[:, :5] = 1.0
        act = torch.tensor([[True] * 5 + [False] * 5], device=self.device)
        mixed = ai.mix(x, 0.5, act_mask=act)
        self.assertEqual(float(mixed[:, 5:].abs().max().item()), 0.0)

    def test_artist_index_protect_and_ood_gate(self) -> None:
        torch.manual_seed(29)
        bank = torch.randn((16, 32), device=self.device)
        bank[0].zero_()
        bank[0, 0] = 8.0
        ai = ArtistIndex(bank, 32, self.device)

        q0 = bank[0].clone()
        q1 = bank[0].clone() + 0.25 * bank[1]
        q2 = -bank[0].clone()
        q = torch.stack([q0, q1, q2], dim=0).unsqueeze(0)
        act = torch.ones((1, 3), dtype=torch.bool, device=self.device)
        vuv = torch.tensor([[1.0, 0.0, 1.0]], device=self.device)

        out_p1 = ai.mix(q, 0.8, act_mask=act, vuv_mask=vuv, protect=1.0, ood_sim_lo=0.45, ood_sim_hi=0.62)
        out_p8 = ai.mix(q, 0.8, act_mask=act, vuv_mask=vuv, protect=0.8, ood_sim_lo=0.45, ood_sim_hi=0.62)
        self.assertLess(float((out_p1[0, 1] - q[0, 1]).abs().max().item()), 1e-5)
        self.assertGreater(float((out_p8[0, 1] - q[0, 1]).abs().max().item()), 1e-3)
        self.assertLess(float((out_p8[0, 2] - q[0, 2]).abs().max().item()), 1e-5)
        cos_f0 = float(torch.nn.functional.cosine_similarity(out_p8[0, 0], bank[0], dim=0).item())
        self.assertGreater(cos_f0, 0.90)

    def test_check_catastrophic_anti_collapse_guards(self) -> None:
        healthy = {"val_seen_l1": 0.27, "silence_db": -103.5, "z_erank": 120.0, "phonetic_margin_cross": 0.93}
        self.assertIsNone(check_catastrophic(healthy, 4000))
        self.assertIsNotNone(check_catastrophic({**healthy, "val_seen_l1": float("nan")}, 100))
        self.assertIsNotNone(check_catastrophic({**healthy, "silence_db": -35.0}, 4000))
        self.assertIsNone(check_catastrophic({**healthy, "silence_db": -35.0, "z_erank": 10.0, "phonetic_margin_cross": 0.4}, 2000))
        self.assertIn("z_erank", check_catastrophic({**healthy, "z_erank": 18.5}, 4000))
        self.assertIn("phonetic_margin_cross", check_catastrophic({**healthy, "phonetic_margin_cross": 0.55}, 4000))

    def test_vectorized_hubert_and_resample_parity(self) -> None:
        enc_dir = self.assets_dir / "contentvec"
        if not enc_dir.is_dir():
            self.skipTest("Missing assets/contentvec")
        torch.manual_seed(0)
        ext = MaskedHubertExtractor(enc_dir, layer=7, do_normalize=False, dtype=torch.float32).to(self.device)
        B, N = 16, 55918
        wav = 0.2 * torch.randn((B, N), device=self.device)
        lens = torch.tensor(
            [16321, 21455, 25000, 29873, 33111, 38420, 41234, 44999, 48001, 51200, N, N, N, N, 19876, 36543],
            device=self.device,
        )
        with torch.no_grad():
            h_vec, m_vec = ext(wav, lens)
            for i in range(B):
                hi, mi = ext(wav[i : i + 1, : int(lens[i].item())])
                t_v = int(mi.sum().item())
                self.assertEqual(int(m_vec[i].sum().item()), t_v)
                self.assertTrue(torch.equal(m_vec[i, :t_v], torch.ones(t_v, dtype=torch.bool, device=self.device)))
                self.assertFalse(bool(m_vec[i, t_v:].any()))
                diff = (h_vec[i, :t_v] - hi[0]).abs()
                self.assertLess(float(diff.mean().item()), 2e-4)
                self.assertLess(float(diff.max().item()), 1e-2)

        # Verify vectorized resample_content_to_mel parity and gradient flow
        T_mel = AudioConfig().crop_frames
        vm = torch.cat([torch.full((4,), T_mel, device=self.device), torch.randint(85, T_mel - 1, (B - 4,), device=self.device)])
        c50 = torch.randn((B, h_vec.shape[1], 64), device=self.device, requires_grad=True)
        out_vec, om_vec = resample_content_to_mel(c50, m_vec, T_mel, valid_mel_frames=vm)
        self.assertEqual(out_vec.shape, (B, T_mel, 64))
        for i in range(B):
            v50 = int(m_vec[i].sum().item())
            vmi = int(vm[i].item())
            ref = torch.nn.functional.interpolate(
                c50[i : i + 1, :v50].transpose(1, 2), size=vmi, mode="linear", align_corners=False
            ).transpose(1, 2)
            self.assertTrue(bool(om_vec[i, :vmi].all()))
            self.assertFalse(bool(om_vec[i, vmi:].any()))
            self.assertLess(float((out_vec[i, :vmi] - ref[0]).abs().max().item()), 1e-4)
            if vmi < T_mel:
                self.assertEqual(float(out_vec[i, vmi:].abs().max().item()), 0.0)
        out_vec.sum().backward()
        self.assertIsNotNone(c50.grad)
        self.assertTrue(torch.isfinite(c50.grad).all())

        # Verify PilotShardDataset seek-crop on pilot_data if present
        pilot_idx = Path("pilot_data/pilot_index.json")
        if pilot_idx.is_file():
            ds = PilotShardDataset("pilot_data", split="train", cfg=AudioConfig())
            for k in (0, len(ds) // 2, len(ds) - 1):
                item = ds[(k, 42 + k)]
                self.assertEqual(tuple(item["wav_44"].shape), (AudioConfig().crop_samples,))
                self.assertTrue(torch.isfinite(item["wav_44"]).all())
                self.assertTrue(torch.isfinite(item["wav_16"]).all())
                self.assertTrue(torch.isfinite(item["f0_100"]).all())

        # Verify torch.compile(Nvc2Cfm) forward/backward and clean unwrapped state_dict
        acfg = AudioConfig()
        mcfg = ModelConfig(num_speakers=4, dit_layers=2, convnext_layers=1)
        cfm_raw = Nvc2Cfm(mcfg).to(self.device)
        cfm_compiled = torch.compile(cfm_raw)
        x_t = torch.randn((2, acfg.n_mels, acfg.crop_frames), device=self.device)
        t_v = torch.tensor([0.3, 0.7], device=self.device)
        cond = torch.randn((2, acfg.crop_frames, mcfg.content_dim), device=self.device)
        f0 = torch.full((2, acfg.crop_frames), 220.0, device=self.device)
        feats = encode_f0_features(f0, torch.ones_like(f0), harmonics=mcfg.f0_harmonics)
        rms = extract_log_rms_86hz(0.2 * torch.randn((2, acfg.crop_samples), device=self.device), acfg)
        hm = torch.zeros((2, acfg.n_mels, acfg.crop_frames), device=self.device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            pred = cfm_compiled(x_t, t_v, cond, feats, rms, torch.tensor([0, 1], device=self.device), harm_mel=hm)
        pred.float().square().mean().backward()
        self.assertFalse(any("_orig_mod." in k for k in cfm_raw.state_dict().keys()))

    def test_gpu_pitch_shift_and_degrade_alignment_and_speed(self) -> None:
        import time
        acfg = AudioConfig()
        B, N = 16, round(acfg.crop_samples * acfg.analysis_sr / acfg.sr)
        t = torch.arange(N, device=self.device, dtype=torch.float32) / 16_000.0
        env = ((t >= 0.4) & (t <= 2.2)).float()
        wav = (0.2 * torch.sin(2.0 * math.pi * 200.0 * t) * env).unsqueeze(0).repeat(B, 1)
        valid = torch.full((B,), N, device=self.device, dtype=torch.long)
        valid[-1] = N // 2
        shifts = torch.linspace(-8.0, 8.0, B, device=self.device)

        _ = gpu_pitch_shift(wav, shifts, valid)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        out_p = gpu_pitch_shift(wav, shifts, valid)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        self.assertEqual(out_p.shape, (B, N))
        self.assertTrue(bool(torch.isfinite(out_p).all()))
        self.assertEqual(float(out_p[-1, N // 2 :].abs().max().item()), 0.0)
        if self.device.type == "cuda":
            self.assertLess(elapsed_ms, 25.0, f"gpu_pitch_shift took {elapsed_ms:.2f}ms")

        # Verify timing alignment lag <= 1 frame (20ms at 50Hz) and shifted peak frequency
        for b_idx, exp_ratio in [(0, 2.0 ** (-8.0 / 12.0)), (14, 2.0 ** ((14 / 15 * 16 - 8) / 12.0))]:
            e0 = wav[b_idx].unfold(0, 400, 320).square().mean(-1).cpu().numpy()
            e1 = out_p[b_idx].unfold(0, 400, 320).square().mean(-1).cpu().numpy()
            lags = range(-4, 5)
            best_lag = min(lags, key=lambda l: -float(np.dot(np.roll(e0, l)[4:-4], e1[4:-4])))
            self.assertLessEqual(abs(best_lag), 1)
            spec = torch.fft.rfft(out_p[b_idx, int(0.6 * 16_000) : int(1.6 * 16_000)]).abs()
            peak_hz = float(spec.argmax().item())
            self.assertLess(abs(peak_hz - 200.0 * exp_ratio), 12.0)

        wav8 = torch.cat([wav[:1], wav[:1]], dim=0)[:8]
        if wav8.shape[0] < 8:
            wav8 = wav[:1].repeat(8, 1)
        valid8 = torch.full((8,), N // 2, device=self.device, dtype=torch.long)
        wav8[:, N // 2 :] = 0.0
        kinds8 = torch.arange(8, device=self.device, dtype=torch.long)
        out_deg = gpu_acoustic_degrade(wav8, valid8, kinds=kinds8)
        self.assertEqual(out_deg.shape, (8, N))
        self.assertTrue(bool(torch.isfinite(out_deg).all()))
        self.assertEqual(float(out_deg[:, N // 2 :].abs().max().item()), 0.0)
        for k in range(8):
            diff_k = float((out_deg[k, : N // 2] - wav8[k, : N // 2]).abs().mean().item())
            self.assertGreater(diff_k, 1e-4, f"Degrade mode {k} barely altered signal: {diff_k}")

        f0_in = torch.full((4, 60), 220.0, device=self.device)
        vuv_in = torch.ones((4, 60), device=self.device)
        f0_keep, vuv_keep = apply_f0_dropout(f0_in, vuv_in, prob=0.0)
        self.assertTrue(torch.equal(f0_keep, f0_in))
        self.assertTrue(torch.equal(vuv_keep, vuv_in))
        f0_drop, vuv_drop = apply_f0_dropout(f0_in, vuv_in, prob=1.0, min_span=3, max_span=10)
        self.assertTrue(torch.all(f0_in == 220.0))  # input must remain unmutated
        for r in range(4):
            zero_cnt = int((f0_drop[r] == 0.0).sum().item())
            self.assertGreaterEqual(zero_cnt, 3)
            self.assertLessEqual(zero_cnt, 20)
            self.assertTrue(torch.equal(f0_drop[r] == 0.0, vuv_drop[r] == 0.0))

        out_full = gpu_timbre_perturb(wav, valid, pitch_shift_range=(-6.0, 6.0), degrade_prob=0.5)
        self.assertEqual(out_full.shape, (B, N))
        self.assertTrue(bool(torch.isfinite(out_full).all()))

        mask_half = torch.arange(B, device=self.device) < (B // 2)
        out_masked = gpu_timbre_perturb(wav, valid, apply_mask=mask_half, pitch_shift_range=(-6.0, 6.0), degrade_prob=1.0)
        self.assertTrue(torch.equal(out_masked[~mask_half], wav[~mask_half]))

    def test_gpu_formant_preserving_pitch_shift_vowel_formants(self) -> None:
        from .perturb import _log_mag_envelope

        n = 16_000
        sr = 16_000.0
        t = torch.arange(n, device=self.device, dtype=torch.float32) / sr
        f0 = 150.0
        formants = [(700.0, 90.0, 1.0), (1200.0, 120.0, 0.75), (2600.0, 180.0, 0.45)]
        vowel = torch.zeros_like(t)
        for k in range(1, 50):
            fk = f0 * k
            h_env = 1.0 / (k ** 0.7)
            tf = sum(w / (1.0 + ((fk - cf) / bw) ** 2) for cf, bw, w in formants) + 0.03
            vowel = vowel + (h_env * tf) * torch.sin(2.0 * math.pi * fk * t)
        vowel = vowel * (0.15 / float(vowel.square().mean().sqrt().item()))
        wav = vowel.unsqueeze(0).repeat(2, 1)
        shifts = torch.tensor([5.0, 0.0], device=self.device)

        raw = gpu_pitch_shift(wav, shifts)
        fp = gpu_formant_preserving_pitch_shift(wav, shifts)
        self.assertTrue(torch.equal(fp[1], wav[1]))

        # F0 shifted +5 st (~200 Hz)
        seg_fp = fp[0, 2000:14000]
        freqs = torch.fft.rfftfreq(len(seg_fp), d=1.0 / sr, device=self.device)
        spec_lo = torch.fft.rfft(seg_fp).abs()
        mask_lo = (freqs >= 120.0) & (freqs <= 260.0)
        peak_hz = float(freqs[mask_lo][spec_lo[mask_lo].argmax()].item())
        self.assertLess(abs(peak_hz - 150.0 * (2.0 ** (5.0 / 12.0))), 12.0)

        # Formant envelope error strictly < 0.5 * raw gpu_pitch_shift error
        win = torch.hann_window(512, device=self.device)
        def smooth_env(sig: torch.Tensor) -> torch.Tensor:
            lm = torch.log(torch.stft(sig.unsqueeze(0), 512, 128, 512, win, center=True, return_complex=True).abs().clamp_min(1e-6))
            return _log_mag_envelope(lm)[0, 4:145, 16:-16].mean(dim=-1)

        e_orig = smooth_env(wav[0])
        err_raw = float((smooth_env(raw[0]) - e_orig).abs().mean().item())
        err_fp = float((smooth_env(fp[0]) - e_orig).abs().mean().item())
        self.assertLess(err_fp, 0.5 * err_raw, f"err_fp={err_fp:.4f} vs err_raw={err_raw:.4f}")

    def test_v3_spectral_loss_band_and_whisper_guard(self) -> None:
        acfg = AudioConfig()
        mel_ext = BigVGANMelExtractor(acfg).to(self.device)
        spec_v3 = Nvc2SpectralLoss(mel_ext, v3_spectral=True).to(self.device)
        B, T = 1, 32
        mel_tgt = torch.full((B, 128, T), (-4.3 - acfg.mel_mean) / acfg.mel_std, device=self.device)
        f0 = torch.full((B, T), 240.0, device=self.device)
        vuv = torch.ones((B, T), device=self.device)
        f0[:, T // 2 :] = 0.0
        vuv[:, T // 2 :] = 0.0
        mask = torch.ones((B, T), dtype=torch.bool, device=self.device)
        t = torch.zeros((B,), device=self.device)
        u_tgt = torch.zeros_like(mel_tgt)

        # Excess in 6-8 kHz should hit band_4_8k, NOT hiss_voiced (now 8-16 kHz)
        v_mid = torch.zeros_like(mel_tgt)
        sl_6_8 = slice(int((mel_ext.mel_centers_hz < 6000.0).sum()), int((mel_ext.mel_centers_hz < 8000.0).sum()))
        v_mid[:, sl_6_8, :] = 2.0 * math.log(10.0) / (20.0 * acfg.mel_std)
        loss, terms = spec_v3(v_mid, u_tgt, mel_tgt, t, mask, f0, vuv)
        self.assertEqual(set(terms.keys()), {"contrast", "interharmonic", "delta", "band_4_8k", "hiss_voiced", "unvoiced_hf", "whisper_low"})
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(float(terms["band_4_8k"].item()), 0.01)
        self.assertLess(float(terms["hiss_voiced"].item()), 1e-6)

        # Excess in 100-900 Hz on unvoiced frames triggers whisper_low
        v_unv = torch.zeros_like(mel_tgt)
        v_unv[:, spec_v3.band_low_unv, :] = 2.0 * math.log(10.0) / (20.0 * acfg.mel_std)
        _, terms_u = spec_v3(v_unv, u_tgt, mel_tgt, t, mask, f0, vuv)
        self.assertGreater(float(terms_u["whisper_low"].item()), 0.01)

    def test_v25_spectral_loss_modes(self) -> None:
        acfg = AudioConfig()
        mel_ext = BigVGANMelExtractor(acfg).to(self.device)
        B, T = 1, 32
        mel_tgt = torch.full((B, 128, T), (-4.3 - acfg.mel_mean) / acfg.mel_std, device=self.device)
        f0 = torch.full((B, T), 240.0, device=self.device)
        vuv = torch.ones((B, T), device=self.device)
        f0[:, T // 2 :] = 0.0
        vuv[:, T // 2 :] = 0.0
        mask = torch.ones((B, T), dtype=torch.bool, device=self.device)
        t = torch.zeros((B,), device=self.device)
        u_tgt = torch.zeros_like(mel_tgt)
        sl_6_8 = slice(int((mel_ext.mel_centers_hz < 6000.0).sum()), int((mel_ext.mel_centers_hz < 8000.0).sum()))

        spec_v2 = Nvc2SpectralLoss(mel_ext, spectral_mode="v2").to(self.device)
        spec_v25 = Nvc2SpectralLoss(mel_ext, spectral_mode="v25").to(self.device)
        spec_v3 = Nvc2SpectralLoss(mel_ext, spectral_mode="v3").to(self.device)

        v_pred = torch.zeros_like(mel_tgt, requires_grad=True)
        with torch.no_grad():
            delta_val = 4.0 * math.log(10.0) / (20.0 * acfg.mel_std)
        add = torch.zeros_like(mel_tgt)
        add[:, sl_6_8, :] = delta_val

        loss_v2, terms_v2 = spec_v2(v_pred + add, u_tgt, mel_tgt, t, mask, f0, vuv)
        self.assertEqual(set(terms_v2.keys()), {"contrast", "interharmonic", "delta", "hiss_voiced", "unvoiced_hf"})
        self.assertGreater(float(terms_v2["hiss_voiced"].item()), 0.01)
        loss_v2.backward()
        self.assertIsNotNone(v_pred.grad)
        self.assertTrue(bool(torch.isfinite(v_pred.grad).all()))

        v_pred25 = torch.zeros_like(mel_tgt, requires_grad=True)
        loss_v25, terms_v25 = spec_v25(v_pred25 + add, u_tgt, mel_tgt, t, mask, f0, vuv)
        self.assertEqual(set(terms_v25.keys()), {"contrast", "interharmonic", "delta", "band_4_8k", "hiss_voiced", "unvoiced_hf", "whisper_low"})
        self.assertGreater(float(terms_v25["hiss_voiced"].item()), 0.01)
        self.assertGreater(float(terms_v25["band_4_8k"].item()), 0.01)
        loss_v25.backward()
        self.assertIsNotNone(v_pred25.grad)
        self.assertTrue(bool(torch.isfinite(v_pred25.grad).all()))

        _, terms_v3 = spec_v3(add, u_tgt, mel_tgt, t, mask, f0, vuv)
        self.assertLess(float(terms_v3["hiss_voiced"].item()), 1e-6)

        v_unv = torch.zeros_like(mel_tgt, requires_grad=True)
        add_u = torch.zeros_like(mel_tgt)
        add_u[:, spec_v25.band_low_unv, :] = delta_val
        loss_u, terms_u = spec_v25(v_unv + add_u, u_tgt, mel_tgt, t, mask, f0, vuv)
        self.assertGreater(float(terms_u["whisper_low"].item()), 0.01)
        loss_u.backward()
        self.assertIsNotNone(v_unv.grad)
        self.assertTrue(bool(torch.isfinite(v_unv.grad).all()))

    def test_v3_cfm_spk_norm_film_grad_ckpt_and_v2_compat(self) -> None:
        acfg = AudioConfig()
        mcfg = ModelConfig(
            num_speakers=4, dit_layers=2, convnext_layers=1, model_dim=128, num_heads=4, ffn_hidden=256,
            use_spk_norm=True, use_cond_film=True, grad_checkpoint=True,
        )
        cfm = Nvc2Cfm(mcfg).to(self.device)
        B, T = 2, 32
        x_t = torch.randn((B, 128, T), device=self.device)
        t_v = torch.tensor([0.3, 0.7], device=self.device)
        cond = torch.randn((B, T, mcfg.content_dim), device=self.device)
        f0 = torch.full((B, T), 220.0, device=self.device)
        feats = encode_f0_features(f0, torch.ones_like(f0), harmonics=mcfg.f0_harmonics)
        rms = torch.zeros((B, T), device=self.device)
        v_pred = cfm(x_t, t_v, cond, feats, rms, None)
        v_pred.square().mean().backward()
        for n, p in cfm.named_parameters():
            if not n.startswith("spk_emb."):
                self.assertIsNotNone(p.grad, f"Missing grad {n}")
        self.assertIsNotNone(cfm.spk_emb.weight.grad)
        out_s = cfm.sample(cond, feats, rms, torch.tensor([0, 4], device=self.device), steps=2, cfg_scale=0.5, seed=1)
        self.assertTrue(bool(torch.isfinite(out_s).all()))

        mcfg_film = ModelConfig(
            num_speakers=4, dit_layers=2, convnext_layers=1, model_dim=128, num_heads=4, ffn_hidden=256,
            use_spk_norm=False, use_cond_film=True, grad_checkpoint=False,
        )
        cfm_film = Nvc2Cfm(mcfg_film).to(self.device).eval()
        with torch.no_grad():
            v_none = cfm_film(x_t, t_v, cond, feats, rms, None)
            null_sids = torch.full((B,), mcfg_film.num_speakers, dtype=torch.long, device=self.device)
            v_null = cfm_film(x_t, t_v, cond, feats, rms, null_sids)
        self.assertTrue(torch.allclose(v_none, v_null, atol=1e-6))

        v2_ckpt = Path("/home/kanoyo/Проекты/gem-rvc-rs/assets/pretrained_nvc2/nvc_v2.pt")
        if not v2_ckpt.is_file():
            v2_ckpt = Path("/home/kanoyo/Проекты/gem-rvc-rs/assets/pretrained_nvc2/ckpt_60000.pt")
        if v2_ckpt.is_file():
            b2 = torch.load(str(v2_ckpt), map_location="cpu", weights_only=False)
            mc2 = ModelConfig.from_dict(b2["model_cfg"])
            self.assertFalse(mc2.use_spk_norm)
            self.assertFalse(mc2.use_cond_film)
            m2 = Nvc2Cfm(mc2)
            m2.load_state_dict(b2["cfm"], strict=True)

    def test_hierarchical_group_sampler_proportions(self) -> None:
        rows = (
            [{"local_sid": i % 4, "group": "speech_multi"} for i in range(400)]
            + [{"local_sid": 10 + (i % 2), "group": "singing"} for i in range(100)]
            + [{"local_sid": 20, "group": "singing_extreme"} for _ in range(2)]
        )
        sampler = HierarchicalGroupSampler(rows, num_samples=4000, seed=7)
        counts = {"speech_multi": 0, "singing": 0, "singing_extreme": 0}
        for idx, _ in sampler:
            counts[rows[idx]["group"]] += 1
        self.assertGreater(counts["singing"] / 4000.0, 0.45)
        self.assertLess(counts["singing_extreme"] / 4000.0, 0.08)

    def test_praat_psola_pitch_shift_edge_cases_and_batch(self) -> None:
        sr = 16_000
        N = sr * 2
        rng = np.random.default_rng(123)
        t = np.arange(N, dtype=np.float32) / float(sr)
        cases = {
            "zeros": np.zeros(N, dtype=np.float32),
            "sub_thr_silence": (rng.standard_normal(N) * 1e-6).astype(np.float32),
            "white_noise": (rng.standard_normal(N) * 0.05).astype(np.float32),
            "sine_120hz": (0.2 * np.sin(2.0 * np.pi * 120.0 * t)).astype(np.float32),
            "sine_600hz": (0.2 * np.sin(2.0 * np.pi * 600.0 * t)).astype(np.float32),
        }
        for name, wav_np in cases.items():
            y0 = praat_psola_pitch_shift(wav_np, 0.05, sr=sr)
            self.assertEqual(y0.shape, (N,), name)
            self.assertTrue(np.array_equal(y0, wav_np), name)
            rms_in = float(np.sqrt(np.mean(wav_np.astype(np.float64) ** 2) + 1e-12))
            for st in (-8.0, -6.0, 6.0, 8.0):
                y = praat_psola_pitch_shift(wav_np, st, sr=sr)
                self.assertEqual(y.shape, (N,), f"{name}@{st}")
                self.assertEqual(y.dtype, np.float32)
                self.assertTrue(np.isfinite(y).all(), f"{name}@{st}")
                if rms_in >= 1e-4:
                    rms_out = float(np.sqrt(np.mean(y.astype(np.float64) ** 2) + 1e-12))
                    self.assertGreaterEqual(rms_out / rms_in, 0.45)
                    self.assertLessEqual(rms_out / rms_in, 2.05)

        wav_t = torch.stack([
            torch.from_numpy(cases["sine_120hz"]),
            torch.from_numpy(cases["sine_600hz"]),
            torch.from_numpy(cases["sine_120hz"]),
        ], dim=0).to(self.device)
        wav_t[1, N // 2 :] = 0.5  # sentinel past valid_16 that must be zeroed after shift
        valid = torch.tensor([N, N // 2, N], device=self.device, dtype=torch.long)
        shifts = torch.tensor([-6.0, 6.0, 0.0], device=self.device)
        batched = praat_psola_pitch_shift_batch(wav_t, shifts, valid_samples_16k=valid, sr=sr)
        self.assertEqual(batched.shape, wav_t.shape)
        self.assertEqual(batched.device, wav_t.device)
        self.assertTrue(torch.isfinite(batched).all())
        self.assertEqual(float(batched[1, N // 2 :].abs().max().item()), 0.0)
        self.assertTrue(torch.equal(batched[2], wav_t[2]))

    def test_inject_silence_syncs_wav16_and_wav16_ps(self) -> None:
        acfg = AudioConfig()
        B = 24
        n16 = round(acfg.crop_samples * acfg.analysis_sr / acfg.sr)
        wav44 = torch.full((B, acfg.crop_samples), 0.2)
        wav16 = torch.full((B, n16), 0.2)
        wav16_ps = torch.full((B, n16), -0.2)
        v44 = torch.full((B,), acfg.crop_samples, dtype=torch.long)
        v16 = torch.full((B,), n16, dtype=torch.long)
        vm = torch.full((B,), acfg.crop_frames, dtype=torch.long)
        f0 = torch.full((B, 350), 220.0)
        vuv = torch.ones((B, 350))
        inject_silence_batch(wav44, wav16, v44, v16, vm, f0, vuv, acfg, prob=1.0, wav_16_ps=wav16_ps)
        for b in range(B):
            if float(wav16[b].abs().max().item()) == 0.0:
                self.assertEqual(float(wav16_ps[b].abs().max().item()), 0.0)
            elif float(wav16[b].abs().max().item()) < 0.01:
                self.assertTrue(torch.equal(wav16[b], wav16_ps[b]))
            else:
                zero_f0 = f0[b] == 0.0
                self.assertTrue(bool(zero_f0.any()))
                # Inside [s16, e16) room-tone cutout (>= 0.35s = 5600 samples), both streams match bit-identically;
                # outside (fade tails and untouched frames), both streams scale identically with opposite signs.
                eq_mask = wav16[b] == wav16_ps[b]
                self.assertGreaterEqual(int(eq_mask.sum().item()), int(0.34 * 16_000))
                diff_mask = ~eq_mask
                self.assertTrue(bool(diff_mask.any()))
                self.assertTrue(torch.allclose(wav16_ps[b, diff_mask], -wav16[b, diff_mask], atol=1e-6))

    def test_hierarchical_group_sampler_speaker_cap(self) -> None:
        # 780-speaker distribution mimicking dataset_v3 where 5 russian speakers must not exceed max_spk_oversample * 5/780
        rows = (
            [{"local_sid": i, "group": "russian"} for i in range(5) for _ in range(80)]
            + [{"local_sid": 5 + i, "group": "speech_multi"} for i in range(466) for _ in range(8)]
            + [{"local_sid": 471 + i, "group": "singing"} for i in range(205) for _ in range(8)]
            + [{"local_sid": 676 + i, "group": "expressive"} for i in range(82) for _ in range(8)]
            + [{"local_sid": 758 + i, "group": "singing_extreme"} for i in range(22) for _ in range(2)]
        )
        max_spk_oversample = 4.0
        sampler = HierarchicalGroupSampler(rows, max_spk_oversample=max_spk_oversample, num_samples=1000, seed=11)
        ru_prob = float(sum(p for r, p in zip(rows, sampler.probs) if r["group"] == "russian"))
        # Uncapped share was 0.08; speaker share is 5/780 so spk_cap=4*(5/780)=0.02564, renormalized <= 0.03
        self.assertLess(ru_prob, 0.03)
        self.assertGreater(ru_prob, 0.015)

    def test_datasets_wav16_ps_and_valid16_zero_padding(self) -> None:
        import io
        import json
        import soundfile as sf

        acfg = AudioConfig()
        target_16_len = int(round(acfg.crop_samples * (acfg.analysis_sr / float(acfg.sr))))
        n_short_44 = acfg.sr + acfg.sr // 2  # 1.5s short clip so valid_16 < target_16_len
        t = np.arange(n_short_44, dtype=np.float32) / float(acfg.sr)
        wav_short = (0.2 * np.sin(2.0 * np.pi * 180.0 * t)).astype(np.float32)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "shards").mkdir()
            (root / "prosody").mkdir()
            buf = io.BytesIO()
            sf.write(buf, wav_short, acfg.sr, format="FLAC")
            raw = buf.getvalue()
            (root / "shards" / "s0.bin").write_bytes(raw)
            n_f0 = int(round((n_short_44 / float(acfg.sr)) * 100.0)) + 10
            torch.save([(np.full(n_f0, 180.0, dtype=np.float32), np.full(n_f0, 255, dtype=np.uint8))], root / "prosody" / "s0.pt")
            meta = {
                "num_speakers": 1,
                "clips": [{
                    "clip_idx": 0, "speaker": "spk0", "local_sid": 0, "split": "train", "group": "singing",
                    "shard_name": "s0.bin", "offset": 0, "nbytes": len(raw), "n_samples": n_short_44,
                }],
            }
            (root / "pilot_index.json").write_text(json.dumps(meta))
            ds = PilotShardDataset(root, split="train", cfg=acfg, metadata=meta, pitch_perturb_range=(4.0, 6.0), pitch_perturb_prob=1.0)
            item = ds[(0, 99)]
            self.assertIn("wav_16_ps", item)
            self.assertEqual(tuple(item["wav_16_ps"].shape), (target_16_len,))
            v16 = item["valid_16"]
            self.assertLess(v16, target_16_len)
            self.assertEqual(float(item["wav_16_ps"][v16:].abs().max().item()), 0.0)
            self.assertGreater(float((item["wav_16_ps"][:v16] - item["wav_16"][:v16]).abs().max().item()), 1e-3)
            for fd in ds._shard_fds.values():
                fd.close()

            rmvpe_path = self.assets_dir / "rmvpe" / "rmvpe.pt"
            if rmvpe_path.is_file():
                n_art = 12 * acfg.sr
                ta = np.arange(n_art, dtype=np.float32) / float(acfg.sr)
                wav_art = (0.2 * np.sin(2.0 * np.pi * 200.0 * ta)).astype(np.float32)
                art_wav = root / "artist.wav"
                sf.write(art_wav, wav_art, acfg.sr)
                ads = SingleArtistDataset(
                    art_wav, rmvpe_path, cfg=acfg, heldout_tail_sec=2.0, epoch_samples=4, device=self.device,
                    pitch_perturb_range=(4.0, 6.0), pitch_perturb_prob=1.0,
                )
                aitem = ads[0]
                self.assertIn("wav_16_ps", aitem)
                self.assertEqual(tuple(aitem["wav_16_ps"].shape), (target_16_len,))
                self.assertGreater(float((aitem["wav_16_ps"] - aitem["wav_16"]).abs().max().item()), 1e-3)

    def _write_tiny_pilot_fixture(self, pilot_dir: Path, acfg: AudioConfig) -> None:
        import io
        import json
        import soundfile as sf

        (pilot_dir / "shards").mkdir(parents=True)
        (pilot_dir / "prosody").mkdir(parents=True)
        n_samp = 4 * acfg.sr
        t = np.arange(n_samp, dtype=np.float32) / float(acfg.sr)
        wav_a = (0.2 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
        wav_b = (0.2 * np.sin(2.0 * np.pi * 330.0 * t)).astype(np.float32)

        with open(pilot_dir / "shards" / "s0.bin", "wb") as f:
            ranges = []
            for wav in (wav_a, wav_b):
                buf = io.BytesIO()
                sf.write(buf, wav, acfg.sr, format="FLAC")
                raw = buf.getvalue()
                off = f.tell()
                f.write(raw)
                ranges.append((off, len(raw)))
        n_f0 = int(round((n_samp / float(acfg.sr)) * 100.0)) + 10
        torch.save([
            (np.full(n_f0, 220.0, dtype=np.float32), np.full(n_f0, 255, dtype=np.uint8)),
            (np.full(n_f0, 330.0, dtype=np.float32), np.full(n_f0, 255, dtype=np.uint8)),
        ], pilot_dir / "prosody" / "s0.pt")
        meta = {
            "num_speakers": 2,
            "speaker_ids": ["spk0", "spk1"],
            "clips": [
                {"clip_idx": 0, "speaker": "spk0", "local_sid": 0, "split": "train", "group": "singing", "shard_name": "s0.bin", "offset": ranges[0][0], "nbytes": ranges[0][1], "n_samples": n_samp},
                {"clip_idx": 1, "speaker": "spk1", "local_sid": 1, "split": "train", "group": "speech_multi", "shard_name": "s0.bin", "offset": ranges[1][0], "nbytes": ranges[1][1], "n_samples": n_samp},
                {"clip_idx": 0, "speaker": "spk0", "local_sid": 0, "split": "val_seen", "group": "singing", "shard_name": "s0.bin", "offset": ranges[0][0], "nbytes": ranges[0][1], "n_samples": n_samp},
                {"clip_idx": 1, "speaker": "spk1", "local_sid": -1, "split": "val_unseen", "group": "speech_multi", "shard_name": "s0.bin", "offset": ranges[1][0], "nbytes": ranges[1][1], "n_samples": n_samp},
            ],
        }
        (pilot_dir / "pilot_index.json").write_text(json.dumps(meta))

    def test_init_from_freeze_bottleneck_preserves_bn_and_updates_cfm(self) -> None:
        from dataclasses import asdict
        from .train import main as train_main

        assets_dir = self.assets_dir if (self.assets_dir / "contentvec").is_dir() else Path("/home/kanoyo/rvc_cfm_work/assets")
        vocoder_dir = self.vocoder_dir if self.vocoder_dir.is_dir() else Path("/home/kanoyo/rvc_cfm_work/vocoders/pc_nsf_hifigan_2025")
        if not (assets_dir / "contentvec").is_dir() or not vocoder_dir.is_dir():
            self.skipTest("Missing contentvec or pc_nsf_hifigan_2025 assets")

        acfg = AudioConfig()
        mcfg = ModelConfig(
            num_speakers=2,
            dit_layers=2,
            convnext_layers=1,
            model_dim=128,
            num_heads=4,
            ffn_hidden=256,
            use_spk_norm=False,
            use_cond_film=False,
            grad_checkpoint=False,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pilot_dir = root / "pilot"
            self._write_tiny_pilot_fixture(pilot_dir, acfg)

            init_bn = InvBottleneck(in_dim=mcfg.content_in_dim, bottleneck_dim=mcfg.bottleneck_dim, out_dim=mcfg.content_dim, use_bn=mcfg.use_bn_bottleneck)
            init_cfm = Nvc2Cfm(mcfg)
            init_bn_sd = {k: v.detach().clone() for k, v in init_bn.state_dict().items()}
            init_cfm_sd = {k: v.detach().clone() for k, v in init_cfm.state_dict().items()}
            init_ckpt = root / "init.pt"
            atomic_save({
                "step": 60,
                "audio_cfg": asdict(acfg),
                "model_cfg": asdict(mcfg),
                "speaker_ids": ["spk0", "spk1"],
                "bottleneck": init_bn_sd,
                "cfm": init_cfm_sd,
            }, init_ckpt)

            out_dir = root / "out"
            prev_prec = torch.get_float32_matmul_precision()
            prev_bench = torch.backends.cudnn.benchmark
            try:
                train_main([
                    "--pilot-dir", str(pilot_dir),
                    "--assets-dir", str(assets_dir),
                    "--vocoder-dir", str(vocoder_dir),
                    "--out-dir", str(out_dir),
                    "--init-from", str(init_ckpt),
                    "--freeze-bottleneck",
                    "--max-steps", "2",
                    "--batch-size", "2",
                    "--grad-accum", "1",
                    "--lr", "1e-3",
                    "--min-lr", "1e-3",
                    "--warmup-steps", "1",
                    "--val-every", "2",
                    "--save-every", "2",
                    "--num-workers", "0",
                    "--model-dim", "128",
                    "--dit-layers", "2",
                    "--num-heads", "4",
                    "--ffn-hidden", "256",
                    "--convnext-layers", "1",
                    "--spectral-mode", "v25",
                    "--sampler", "hierarchical",
                ])

                final_blob = torch.load(str(out_dir / "ckpt_00002.pt"), map_location="cpu", weights_only=False)
                self.assertEqual(final_blob["step"], 2)
                for k, orig in init_bn_sd.items():
                    self.assertTrue(torch.equal(final_blob["bottleneck"][k], orig), f"Frozen bottleneck changed at {k}")
                cfm_delta = max(
                    float((final_blob["cfm"][k] - orig).abs().max().item())
                    for k, orig in init_cfm_sd.items()
                    if orig.is_floating_point()
                )
                self.assertGreater(cfm_delta, 1e-5)

                with self.assertRaises(ValueError):
                    train_main(["--out-dir", str(out_dir), "--init-from", str(init_ckpt), "--resume", str(out_dir / "training.pt")])
            finally:
                torch.set_float32_matmul_precision(prev_prec)
                torch.backends.cudnn.benchmark = prev_bench

    def test_plan_content_windows_and_cfm_initial_noise_determinism(self) -> None:
        from .infer import CONTENT_STRIDE_SAMPLES_16K, CONTENT_WIN_SAMPLES_16K, plan_content_windows

        for n_short in (400, 200_000, CONTENT_WIN_SAMPLES_16K, CONTENT_WIN_SAMPLES_16K + 319):
            self.assertEqual(plan_content_windows(n_short), [(0, n_short)])

        for n_long in (CONTENT_WIN_SAMPLES_16K + 320, 736_100, 1_200_000):
            wins = plan_content_windows(n_long)
            self.assertGreaterEqual(len(wins), 2)
            t50_full = (n_long - 400) // 320 + 1
            prev_s = -1
            covered_end = 0
            for idx, (s, e) in enumerate(wins):
                self.assertEqual(s % 320, 0)
                self.assertGreater(s if idx > 0 else 1, prev_s)
                self.assertGreaterEqual(e - s, CONTENT_WIN_SAMPLES_16K)
                f_off = s // 320
                t_w = (e - s - 400) // 320 + 1
                self.assertLessEqual(f_off, covered_end)
                covered_end = max(covered_end, f_off + t_w)
                if idx + 1 < len(wins):
                    self.assertLessEqual(s + CONTENT_STRIDE_SAMPLES_16K, wins[idx + 1][0] + CONTENT_STRIDE_SAMPLES_16K)
                prev_s = s
            self.assertEqual(wins[-1][1], n_long)
            self.assertEqual(covered_end, t50_full)

        mcfg = ModelConfig(
            num_speakers=4, model_dim=64, dit_layers=2, num_heads=4,
            ffn_hidden=128, convnext_layers=1, adaln_bottleneck=32,
        )
        cfm = Nvc2Cfm(mcfg).to(self.device).eval()
        B, T = 1, 16
        content = torch.randn((B, T, mcfg.content_dim), device=self.device)
        f0_feats = torch.randn((B, T, 3 + 2 * mcfg.f0_harmonics), device=self.device)
        rms = torch.randn((B, T), device=self.device)
        spk = torch.zeros((B,), device=self.device, dtype=torch.long)
        mask = torch.ones((B, T), device=self.device, dtype=torch.bool)
        mask[:, -2:] = False
        noise = torch.randn((B, mcfg.n_mels, T), device=self.device)
        noise_orig = noise.clone()

        out_a = cfm.sample(content, f0_feats, rms, spk, mask=mask, steps=2, seed=1, temperature=0.7, initial_noise=noise)
        out_b = cfm.sample(content, f0_feats, rms, spk, mask=mask, steps=2, seed=999, temperature=0.7, initial_noise=noise)
        self.assertTrue(torch.equal(noise, noise_orig))
        self.assertLess((out_a - out_b).abs().max().item(), 1e-6)

        with self.assertRaises(ValueError):
            cfm.sample(content, f0_feats, rms, spk, steps=2, initial_noise=torch.zeros((B, mcfg.n_mels, T + 1), device=self.device))

    def test_train_stop_step_resume_and_encoder_do_normalize_auto(self) -> None:
        import json
        import os
        from .train import main as train_main

        assets_dir = self.assets_dir if (self.assets_dir / "contentvec").is_dir() else Path("/home/kanoyo/rvc_cfm_work/assets")
        vocoder_dir = self.vocoder_dir if self.vocoder_dir.is_dir() else Path("/home/kanoyo/rvc_cfm_work/vocoders/pc_nsf_hifigan_2025")
        if not (assets_dir / "contentvec").is_dir() or not vocoder_dir.is_dir():
            self.skipTest("Missing contentvec or pc_nsf_hifigan_2025 assets")

        acfg = AudioConfig()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pilot_dir = root / "pilot"
            self._write_tiny_pilot_fixture(pilot_dir, acfg)

            fake_assets = root / "assets"
            enc_dir = fake_assets / "custom_hubert"
            enc_dir.mkdir(parents=True)
            src_enc_dir = (assets_dir / "contentvec").resolve()
            for fname in os.listdir(src_enc_dir):
                os.symlink(src_enc_dir / fname, enc_dir / fname)
            (enc_dir / "preprocessor_config.json").write_text(json.dumps({"do_normalize": True}))

            out_dir = root / "out"
            common_args = [
                "--pilot-dir", str(pilot_dir),
                "--assets-dir", str(fake_assets),
                "--vocoder-dir", str(vocoder_dir),
                "--out-dir", str(out_dir),
                "--encoder", "custom_hubert",
                "--encoder-layer", "9",
                "--do-normalize", "auto",
                "--content-norm", "frame_ln",
                "--max-steps", "4",
                "--batch-size", "2",
                "--grad-accum", "1",
                "--lr", "1e-3",
                "--min-lr", "1e-3",
                "--warmup-steps", "1",
                "--val-every", "4",
                "--save-every", "4",
                "--num-workers", "0",
                "--model-dim", "128",
                "--dit-layers", "2",
                "--num-heads", "4",
                "--ffn-hidden", "256",
                "--convnext-layers", "1",
                "--spectral-mode", "v25",
                "--sampler", "hierarchical",
                "--degrade-prob", "0.35",
                "--f0-drop-prob", "0.10",
            ]
            prev_prec = torch.get_float32_matmul_precision()
            prev_bench = torch.backends.cudnn.benchmark
            try:
                train_main(common_args + ["--stop-step", "2"])
                self.assertTrue((out_dir / "ckpt_00002.pt").is_file())
                self.assertFalse((out_dir / "ckpt_00004.pt").is_file())
                c2 = torch.load(str(out_dir / "ckpt_00002.pt"), map_location="cpu", weights_only=False)
                self.assertEqual(c2["step"], 2)
                self.assertEqual(c2["model_cfg"]["encoder_name"], "custom_hubert")
                self.assertEqual(c2["model_cfg"]["encoder_layer"], 9)
                self.assertTrue(c2["model_cfg"]["do_normalize"])
                self.assertEqual(c2["model_cfg"]["content_norm"], "frame_ln")

                # Resume without --stop-step must accept identical signature and finish step 4
                train_main(common_args + ["--resume", str(out_dir / "training.pt")])
                self.assertTrue((out_dir / "ckpt_00004.pt").is_file())
                c4 = torch.load(str(out_dir / "ckpt_00004.pt"), map_location="cpu", weights_only=False)
                self.assertEqual(c4["step"], 4)
            finally:
                torch.set_float32_matmul_precision(prev_prec)
                torch.backends.cudnn.benchmark = prev_bench

    def test_parse_group_weights_and_sampler_override(self) -> None:
        from nvc2.dataset import HierarchicalGroupSampler
        from nvc2.train import _parse_group_weights

        self.assertIsNone(_parse_group_weights(None))
        self.assertIsNone(_parse_group_weights("   "))
        parsed = _parse_group_weights("singing=0.38, russian=0.20, expressive=0.20, speech_multi=0.18, singing_extreme=0.04")
        self.assertEqual(
            parsed,
            {"singing": 0.38, "russian": 0.20, "expressive": 0.20, "speech_multi": 0.18, "singing_extreme": 0.04},
        )
        for bad in ("singing", "singing=0", "singing=-1", "singing=nan", "singing=inf", "=0.5"):
            with self.assertRaises(ValueError):
                _parse_group_weights(bad)

        rows = []
        sid = 0
        for grp in ("singing", "russian", "speech_multi"):
            for _ in range(10):
                rows.append({"local_sid": sid, "group": grp})
                sid += 1
        s_def = HierarchicalGroupSampler(rows, power=0.35, num_samples=1000, seed=7)
        s_ru = HierarchicalGroupSampler(rows, group_weights={"singing": 0.2, "russian": 0.7, "speech_multi": 0.1}, power=0.35, num_samples=1000, seed=7)

        def group_mass(sampler):
            out = {}
            for r, p in zip(rows, sampler.probs):
                out[r["group"]] = out.get(r["group"], 0.0) + float(p)
            return out

        m_def = group_mass(s_def)
        m_ru = group_mass(s_ru)
        self.assertAlmostEqual(m_ru["russian"], 0.7, places=5)
        self.assertAlmostEqual(m_ru["singing"], 0.2, places=5)
        self.assertAlmostEqual(m_ru["speech_multi"], 0.1, places=5)
        self.assertGreater(m_ru["russian"], m_def["russian"] * 4.0)

    def test_finetune_medoid_spk_init_avoids_rmsnorm_ood(self) -> None:
        from dataclasses import asdict
        from .finetune import load_pretrained_for_finetune

        torch.manual_seed(17)
        audio_cfg = AudioConfig()
        mcfg = ModelConfig(
            content_in_dim=32,
            bottleneck_dim=16,
            content_dim=32,
            f0_embed_dim=16,
            rms_embed_dim=8,
            model_dim=32,
            num_heads=4,
            convnext_layers=1,
            dit_layers=2,
            ffn_hidden=64,
            adaln_bottleneck=16,
            n_mels=16,
            num_speakers=8,
            use_cond_film=True,
        )
        bn = InvBottleneck(
            in_dim=mcfg.content_in_dim,
            bottleneck_dim=mcfg.bottleneck_dim,
            out_dim=mcfg.content_dim,
            use_bn=mcfg.use_bn_bottleneck,
        )
        cfm = Nvc2Cfm(mcfg)
        with torch.no_grad():
            # Create a shared mean direction amplified by spk_proj so RMSNorm(mean(spk)) explodes OOD.
            mu = torch.zeros(mcfg.model_dim)
            mu[0] = 0.08
            eps = torch.randn(mcfg.num_speakers, mcfg.model_dim) * 0.25
            eps[:, 0] = eps[:, 0].clamp(-0.02, 0.02)
            # Make one speaker lie closer to the projected mean (the exact medoid).
            eps[3] = 0.0
            real_spk = mu.unsqueeze(0) + eps
            null_spk = torch.randn(1, mcfg.model_dim) * 0.2
            cfm.spk_emb.weight.copy_(torch.cat([real_spk, null_spk], dim=0))
            cfm.spk_proj[0].weight.fill_(1.0)
            proj_w = torch.eye(mcfg.model_dim) * 0.5
            proj_w[0, 0] = 6.0
            cfm.spk_proj[1].weight.copy_(proj_w)
            cfm.spk_proj[1].bias.zero_()

            h_real = cfm.spk_proj(cfm._norm_spk_vec(real_spk))
            expected_medoid = int((h_real - h_real.mean(dim=0, keepdim=True)).norm(dim=1).argmin().item())
            bad_mean_raw = real_spk.mean(dim=0, keepdim=True)
            bad_mean = bad_mean_raw * (real_spk.norm(dim=1).mean() / bad_mean_raw.norm().clamp_min(1e-6))
            h_bad = cfm.spk_proj(cfm._norm_spk_vec(bad_mean))

        with tempfile.TemporaryDirectory() as td:
            ckpt_path = Path(td) / "pretrain.pt"
            atomic_save(
                {
                    "step": 100,
                    "audio_cfg": asdict(audio_cfg),
                    "model_cfg": asdict(mcfg),
                    "bottleneck": bn.state_dict(),
                    "cfm": cfm.state_dict(),
                },
                ckpt_path,
            )
            _, ft_mcfg, _, ft_cfm, _, ref_null_id = load_pretrained_for_finetune(
                ckpt_path, torch.device("cpu"), grad_checkpoint=False, load_ref_cfm=False,
            )
            self.assertEqual(ft_mcfg.num_speakers, 1)
            self.assertEqual(ref_null_id, mcfg.num_speakers)
            with torch.no_grad():
                self.assertTrue(torch.allclose(ft_cfm.spk_emb.weight[0], real_spk[expected_medoid], atol=1e-6))
                self.assertTrue(torch.allclose(ft_cfm.spk_emb.weight[1], null_spk[0], atol=1e-6))
                h_init = ft_cfm.spk_proj(ft_cfm._norm_spk_vec(ft_cfm.spk_emb.weight[0:1]))
                self.assertLess(float(h_init.norm().item()), float(h_bad.norm().item()) * 0.6)
                self.assertAlmostEqual(float(h_init.norm().item()), float(h_real[expected_medoid].norm().item()), places=5)

    def test_timbre_perceiver_xattn_decoupled_adaln_and_baked_ft(self) -> None:
        from dataclasses import asdict
        from .finetune import load_pretrained_for_finetune

        torch.manual_seed(23)
        audio_cfg = AudioConfig(n_mels=128)
        mcfg = ModelConfig(
            content_in_dim=32,
            bottleneck_dim=16,
            content_dim=32,
            f0_embed_dim=16,
            rms_embed_dim=8,
            model_dim=64,
            num_heads=4,
            convnext_layers=1,
            dit_layers=2,
            ffn_hidden=128,
            adaln_bottleneck=32,
            n_mels=128,
            num_speakers=4,
            use_decoupled_adaln=True,
            use_timbre_xattn=True,
            timbre_tokens=8,
            use_timbre_perceiver=True,
        )
        bn = InvBottleneck(32, 16, 32, use_bn=True)
        cfm = Nvc2Cfm(mcfg)
        B, T = 2, 24
        x_t = torch.randn(B, 128, T)
        t = torch.tensor([0.25, 0.75])
        c = torch.randn(B, T, 32)
        f0_f = torch.randn(B, T, 3 + 2 * mcfg.f0_harmonics)
        rms = torch.randn(B, T)
        hm = torch.randn(B, 128, T)
        mel_ref = torch.randn(B, 128, 30)
        ref_mask = torch.ones(B, 30, dtype=torch.bool)
        ref_mask[1, :] = False  # all-silent reference clip must not produce NaN
        drop = torch.tensor([False, True])

        v = cfm(x_t, t, c, f0_f, rms, None, harm_mel=hm, mel_ref=mel_ref, ref_mask=ref_mask, spk_drop_mask=drop)
        self.assertEqual(tuple(v.shape), (B, 128, T))
        self.assertTrue(bool(torch.isfinite(v).all()))
        v.square().mean().backward()
        self.assertIsNotNone(cfm.timbre_perceiver.latents.grad)
        self.assertIsNotNone(cfm.null_timbre_tokens.grad)

        with torch.no_grad():
            s_std = cfm.sample(c, f0_f, rms, None, harm_mel=hm, steps=2, cfg_scale=0.8, cfg_mode="std", mel_ref=mel_ref, ref_mask=ref_mask, seed=42)
            s_apg = cfm.sample(c, f0_f, rms, None, harm_mel=hm, steps=2, cfg_scale=1.2, cfg_mode="apg", mel_ref=mel_ref, ref_mask=ref_mask, seed=42)
            self.assertTrue(bool(torch.isfinite(s_std).all()) and bool(torch.isfinite(s_apg).all()))

        with tempfile.TemporaryDirectory() as td:
            ckpt_path = Path(td) / "perceiver_pretrain.pt"
            atomic_save(
                {
                    "step": 100,
                    "audio_cfg": asdict(audio_cfg),
                    "model_cfg": asdict(mcfg),
                    "bottleneck": bn.state_dict(),
                    "cfm": cfm.state_dict(),
                },
                ckpt_path,
            )
            wav_art = (0.1 * np.random.default_rng(7).standard_normal(audio_cfg.crop_samples * 3)).astype(np.float32)
            _, ft_mcfg, _, ft_cfm, ref_cfm, _ = load_pretrained_for_finetune(
                ckpt_path,
                torch.device("cpu"),
                load_ref_cfm=True,
                artist_wav_44=wav_art,
                artist_active_starts=[0, audio_cfg.crop_samples],
            )
            self.assertTrue(ft_mcfg.use_baked_timbre_tokens)
            self.assertFalse(ft_mcfg.use_timbre_perceiver)
            self.assertEqual(tuple(ft_cfm.baked_timbre_tokens.shape), (2, 8, 64))
            v_ft = ft_cfm(x_t, t, c, f0_f, rms, torch.tensor([0, 1]), harm_mel=hm)
            v_ref = ref_cfm(x_t.bfloat16(), t, c.bfloat16(), f0_f.bfloat16(), rms.bfloat16(), None, harm_mel=hm.bfloat16())
            self.assertTrue(bool(torch.isfinite(v_ft).all()) and bool(torch.isfinite(v_ref).all()))

        # Verify scaled_schedules caps GRL/inv ramp at 600..3000 on 100k-120k runs
        tc120 = TrainConfig(max_steps=120_000).scaled_schedules()
        self.assertEqual(tc120.grl_start_step, 600)
        self.assertEqual(tc120.grl_end_step, 3000)
        self.assertEqual(tc120.inv_start_step, 600)
        self.assertEqual(tc120.inv_end_step, 3000)
        # Verify anti-collapse guards trigger on all V3 failure signatures (calibrated on real checkpoints)
        self.assertIsNone(check_catastrophic({"silence_db": -95.0, "dv_cnt": 0.11}, step=4000))
        self.assertIsNotNone(check_catastrophic({"silence_db": -95.0, "dv_cnt": 0.06}, step=8000))
        self.assertIsNotNone(check_catastrophic({"silence_db": -95.0, "dv_cnt": 0.25, "dv_spk": 0.01}, step=8000))
        self.assertIsNotNone(check_catastrophic({"silence_db": -95.0, "dv_cnt": 0.25, "dv_cfg": 0.02}, step=8000))
        self.assertIsNotNone(check_catastrophic({"silence_db": -95.0, "dv_cnt": 0.25, "spk_std": 0.02}, step=8000))
        self.assertIsNone(
            check_catastrophic(
                {"silence_db": -95.0, "dv_cnt": 0.18, "dv_spk": 0.08, "dv_cfg": 0.09, "spk_std": 0.35},
                step=8000,
            )
        )
        # Verify train.py rejects legacy unsafe V3 flags unless explicitly overridden
        from .train import main as train_main
        with self.assertRaises(ValueError):
            train_main(["--pilot-dir", "/tmp", "--assets-dir", "/tmp", "--vocoder-dir", "/tmp", "--out-dir", "/tmp", "--cond-film"])
        with self.assertRaises(ValueError):
            train_main(["--pilot-dir", "/tmp", "--assets-dir", "/tmp", "--vocoder-dir", "/tmp", "--out-dir", "/tmp", "--degrade-prob", "0.25"])

    def test_build_dataset_v6_assemble_and_colab_sync(self) -> None:
        import io
        import json
        import soundfile as sf
        from .build_dataset_v6 import _ShardWriter, cmd_assemble
        from .colab_pretrain import _stage_tree, _sync_run_to_drive

        acfg = AudioConfig()
        sr = acfg.sr
        n_samp = acfg.crop_samples + sr // 2
        t = np.arange(n_samp, dtype=np.float32) / float(sr)
        wav = (0.18 * np.sin(2.0 * math.pi * 220.0 * t)).astype(np.float32)
        buf = io.BytesIO()
        sf.write(buf, wav, sr, format="FLAC", subtype="PCM_16")
        flac_bytes = buf.getvalue()

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ds_dir = root / "ds_v6"
            (ds_dir / "meta" / "sources").mkdir(parents=True)
            (ds_dir / "prosody").mkdir(parents=True)
            writer = _ShardWriter("test_src", ds_dir / "shards", 10_000_000)

            # 6 train/val_seen speakers (enough for 24-clip TransferCheck) + 1 single-clip speaker (must be dropped) + 1 unseen speaker
            for spk_i in range(6):
                spk = f"spk_{spk_i:02d}"
                grp = "singing" if spk_i < 2 else ("russian" if spk_i < 4 else "expressive")
                for clip_j in range(4):
                    writer.add(flac_bytes, clip_id=f"{spk}_tr_{clip_j}", speaker=spk, split="train", group=grp, lang="ru", n_samples=n_samp)
                for clip_j in range(4):
                    writer.add(flac_bytes, clip_id=f"{spk}_vs_{clip_j}", speaker=spk, split="val_seen", group=grp, lang="ru", n_samples=n_samp)
            writer.add(flac_bytes, clip_id="lonely_tr_0", speaker="lonely_spk", split="train", group="russian", lang="ru", n_samples=n_samp)
            writer.add(flac_bytes, clip_id="unseen_0", speaker="unseen_spk", split="val_unseen", group="russian", lang="ru", n_samples=n_samp)
            rows = writer.finalize()

            with open(ds_dir / "meta" / "sources" / "test_src.jsonl", "w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")

            n_f0 = int(round(n_samp * 100.0 / sr))
            f0 = np.full(n_f0, 220.0, dtype=np.float16)
            vuv = np.full(n_f0, 255, dtype=np.uint8)
            pros_map = {int(r["clip_idx"]): (f0, vuv) for r in rows}
            torch.save(pros_map, str(ds_dir / "prosody" / "v6_test_src_000.pt"))

            import argparse
            ns = argparse.Namespace(
                out_dir=ds_dir,
                ruslan_max_sec=36_000.0,
                expresso_max_spk_sec=14_400.0,
                group_weights="singing=0.36,singing_extreme=0.04,russian=0.26,expressive=0.22,speech_multi=0.12",
                require_balalaika=False,
            )
            cmd_assemble(ns)
            rep = json.loads((ds_dir / "dataset_balanced_v6_report.json").read_text(encoding="utf-8"))
            self.assertEqual(rep["train_speakers"], 6)
            self.assertEqual(rep["dropped_lt2_speakers"], 1)
            self.assertEqual(rep["train_speakers_with_lt2_clips"], 0)
            self.assertEqual(rep["transfer_check_clips"], 24)
            self.assertGreaterEqual(rep["return_ref_smoke_clips"], 20)

            # Verify Colab staging and Drive sync helpers
            stage_dst = root / "stage" / "dataset"
            _stage_tree(ds_dir, stage_dst, workers=2, label="test_v6")
            self.assertTrue((stage_dst / "pilot_index.json").is_file())
            self.assertTrue((stage_dst / "shards" / "v6_test_src_000.bin").is_file())

            local_run = root / "local_run"
            drive_run = root / "drive_run"
            local_run.mkdir()
            (local_run / "train_log.jsonl").write_text('{"step": 1}\n', encoding="utf-8")
            (local_run / "latest.pt").write_bytes(b"ckpt-bytes")
            (local_run / "training.pt").write_bytes(b"state-bytes")
            _sync_run_to_drive(local_run, drive_run)
            self.assertEqual((drive_run / "latest.pt").read_bytes(), b"ckpt-bytes")
            self.assertEqual((drive_run / "training.pt").read_bytes(), b"state-bytes")
            self.assertIn('"step": 1', (drive_run / "train_log.jsonl").read_text(encoding="utf-8"))

    def test_bottleneck_ib_noise_and_gpu_pitch_perturb(self) -> None:
        torch.manual_seed(7)
        bn = InvBottleneck(in_dim=768, bottleneck_dim=64, out_dim=512).to(self.device)
        h = torch.randn((2, 32, 768), device=self.device)
        m = torch.ones((2, 32), dtype=torch.bool, device=self.device)
        bn.train()
        c_clean, _, z_clean = bn(h, m, update_stats=False, noise_std=0.0)
        c_noisy, _, z_noisy = bn(h, m, update_stats=False, noise_std=0.25)
        self.assertTrue(torch.allclose(z_clean, z_noisy, atol=1e-6))
        self.assertGreater(float((c_clean - c_noisy).abs().max().item()), 1e-2)
        bn.eval()
        c_eval_a, _, _ = bn(h, m, update_stats=False, noise_std=0.25)
        c_eval_b, _, _ = bn(h, m, update_stats=False, noise_std=0.0)
        self.assertTrue(torch.allclose(c_eval_a, c_eval_b, atol=1e-6))

        t = torch.linspace(0, 1.0, 16_000, device=self.device)
        wav = (0.3 * torch.sin(2.0 * math.pi * 220.0 * t)).unsqueeze(0).repeat(2, 1)
        out = gpu_timbre_perturb(
            wav,
            warp_range=(0.74, 1.35),
            eq_db_range=8.0,
            pitch_shift_range=(-7.0, 7.0),
            pitch_shift_prob=1.0,
        )
        self.assertEqual(out.shape, wav.shape)
        self.assertTrue(torch.isfinite(out).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)
