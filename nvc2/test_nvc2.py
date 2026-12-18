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
    gpu_pitch_shift,
    gpu_timbre_perturb,
    praat_psola_pitch_shift,
    praat_psola_pitch_shift_batch,
)
from .pitch import encode_f0_features
from .retrieval import ArtistIndex, build_index
from .validation import check_catastrophic
from .vocoder import decode_pc_nsf_context_trim, interp_f0_uv, load_pc_nsf_hifigan_fp32


class Nvc2Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.assets_dir = Path("assets")
        self.vocoder_dir = Path("vocoders/pc_nsf_hifigan_2025")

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

        f0_mix = torch.tensor([[0.0, 200.0, 0.0, 0.0, 400.0, 0.0]], device=self.device)
        f0_int = interp_f0_uv(f0_mix)
        self.assertTrue(bool((f0_int > 150.0).all()))
        self.assertAlmostEqual(float(f0_int[0, 0].item()), 200.0, places=3)
        self.assertAlmostEqual(float(f0_int[0, 2].item()), 200.0 * (2.0 ** (1.0 / 3.0)), places=2)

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
        B, T, D = 2, 100, 32
        h = torch.randn((B, T, D), device=self.device) * 3.0 + 2.0
        wav16 = torch.zeros((B, 100 * 320 + 80), device=self.device)
        wav16[0, : 50 * 320] = 0.1  # active first half only
        m50 = torch.ones((B, T), dtype=torch.bool, device=self.device)
        out, act = active_instance_norm(h, wav16, None, m50, rms_db_thr=-45.0)
        self.assertFalse(bool(act[1].any()))
        self.assertLess(float(out[1].abs().max().item()), 1e-6)
        self.assertLess(float(out[0, ~act[0]].abs().max().item()), 1e-6)
        mean_act = out[0, act[0]].mean(dim=0).abs().max().item()
        std_err = (out[0, act[0]].std(dim=0, unbiased=False) - 1.0).abs().max().item()
        self.assertLess(float(mean_act), 1e-4)
        self.assertLess(float(std_err), 1e-3)

    def test_active_frame_norm_sustained_vowel_and_chunk_invariance(self) -> None:
        torch.manual_seed(7)
        base_vec = torch.randn((32,), device=self.device) * 2.0 + 1.5
        h_full = base_vec.view(1, 1, 32).expand(1, 100, 32).clone()
        wav_full = torch.zeros((1, 100 * 320 + 80), device=self.device)
        wav_full[0, : 60 * 320] = 0.15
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

        out_deg = gpu_acoustic_degrade(wav, valid)
        self.assertEqual(out_deg.shape, (B, N))
        self.assertTrue(bool(torch.isfinite(out_deg).all()))
        self.assertEqual(float(out_deg[-1, N // 2 :].abs().max().item()), 0.0)

        out_full = gpu_timbre_perturb(wav, valid, pitch_shift_range=(-6.0, 6.0), degrade_prob=0.5)
        self.assertEqual(out_full.shape, (B, N))
        self.assertTrue(bool(torch.isfinite(out_full).all()))

        mask_half = torch.arange(B, device=self.device) < (B // 2)
        out_masked = gpu_timbre_perturb(wav, valid, apply_mask=mask_half, pitch_shift_range=(-6.0, 6.0), degrade_prob=1.0)
        self.assertTrue(torch.equal(out_masked[~mask_half], wav[~mask_half]))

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

    def test_init_from_freeze_bottleneck_preserves_bn_and_updates_cfm(self) -> None:
        import json
        import soundfile as sf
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
        n_samp = 4 * acfg.sr
        t = np.arange(n_samp, dtype=np.float32) / float(acfg.sr)
        wav_a = (0.2 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
        wav_b = (0.2 * np.sin(2.0 * np.pi * 330.0 * t)).astype(np.float32)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pilot_dir = root / "pilot"
            (pilot_dir / "shards").mkdir(parents=True)
            (pilot_dir / "prosody").mkdir(parents=True)

            with open(pilot_dir / "shards" / "s0.bin", "wb") as f:
                ranges = []
                for wav in (wav_a, wav_b):
                    import io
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

            clips = [
                {"clip_idx": 0, "speaker": "spk0", "local_sid": 0, "split": "train", "group": "singing", "shard_name": "s0.bin", "offset": ranges[0][0], "nbytes": ranges[0][1], "n_samples": n_samp},
                {"clip_idx": 1, "speaker": "spk1", "local_sid": 1, "split": "train", "group": "speech_multi", "shard_name": "s0.bin", "offset": ranges[1][0], "nbytes": ranges[1][1], "n_samples": n_samp},
                {"clip_idx": 0, "speaker": "spk0", "local_sid": 0, "split": "val_seen", "group": "singing", "shard_name": "s0.bin", "offset": ranges[0][0], "nbytes": ranges[0][1], "n_samples": n_samp},
                {"clip_idx": 1, "speaker": "spk1", "local_sid": -1, "split": "val_unseen", "group": "speech_multi", "shard_name": "s0.bin", "offset": ranges[1][0], "nbytes": ranges[1][1], "n_samples": n_samp},
            ]
            meta = {"num_speakers": 2, "speaker_ids": ["spk0", "spk1"], "clips": clips}
            (pilot_dir / "pilot_index.json").write_text(json.dumps(meta))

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


if __name__ == "__main__":
    unittest.main(verbosity=2)
