"""Fixed cross-speaker validation for NVC v2 pretraining."""

from __future__ import annotations

import math
import random
from pathlib import Path

import numpy as np
import soxr
import torch
import torch.nn.functional as F
import torchaudio

# PyTorch/torchaudio >= 2.9 removed list_audio_backends(), which speechbrain==1.0.3 checks on import.
if not hasattr(torchaudio, "list_audio_backends"):
    torchaudio.list_audio_backends = lambda: ["soundfile"]
if not hasattr(torchaudio, "set_audio_backend"):
    torchaudio.set_audio_backend = lambda *_args, **_kwargs: None

from speechbrain.lobes.features import Fbank
from speechbrain.lobes.models.ECAPA_TDNN import ECAPA_TDNN
from speechbrain.processing.features import InputNormalization
from torch.utils.data import default_collate

from .content import normalize_content, resample_content_to_mel
from .bottleneck import effective_rank
from .engine import decode_bigvgan_fp32
from .mel import build_harmonic_mel_comb, extract_log_rms_86hz
from .perturb import gpu_timbre_perturb, praat_psola_pitch_shift_batch
from .pitch import align_f0_vuv_to_mel, encode_f0_features
from .vocoder import decode_pc_nsf_fp32


def load_ecapa(assets_dir: Path, device: torch.device):
    ec = ECAPA_TDNN(
        input_size=80,
        channels=[1024, 1024, 1024, 1024, 3072],
        kernel_sizes=[5, 3, 3, 3, 1],
        dilations=[1, 2, 3, 4, 1],
        attention_channels=128,
        lin_neurons=192,
    ).to(device)
    sd = torch.load(str(assets_dir / "ecapa" / "embedding_model.ckpt"), map_location="cpu", weights_only=True)
    ec.load_state_dict(sd, strict=True)
    ec.eval()
    fbank = Fbank(n_mels=80).to(device)
    norm = InputNormalization(norm_type="sentence", std_norm=False).to(device)

    @torch.no_grad()
    def embed(wav_44: np.ndarray) -> np.ndarray:
        w16 = soxr.resample(wav_44.astype(np.float32), 44_100, 16_000, quality="HQ").astype(np.float32)
        wt = torch.from_numpy(w16).unsqueeze(0).to(device)
        e = ec(norm(fbank(wt), torch.ones(1, device=device))).squeeze().float().cpu().numpy()
        return e / (np.linalg.norm(e) + 1e-8)

    return embed


def check_catastrophic(stats: dict, step: int) -> str | None:
    for key, value in stats.items():
        if isinstance(value, (int, float)) and not math.isfinite(value):
            return f"Non-finite validation metric {key}"
    if step >= 4000 and stats["silence_db"] > -40.0:
        return f"Catastrophic silence regression at step {step}: silence_db={stats['silence_db']:.2f}"
    if step >= 4000 and "z_erank" in stats and float(stats["z_erank"]) < 20.0:
        return f"Dimensional collapse at step {step}: z_erank={stats['z_erank']:.2f}"
    if step >= 4000 and "phonetic_margin_cross" in stats and float(stats["phonetic_margin_cross"]) < 0.60:
        return f"Phonetic collapse at step {step}: phonetic_margin_cross={stats['phonetic_margin_cross']:.4f}"
    if step >= 8000 and "dv_cnt" in stats and float(stats["dv_cnt"]) < 0.08:
        return f"Content conditioning collapse at step {step}: dv_cnt={stats['dv_cnt']:.4f}"
    if step >= 8000 and "dv_spk" in stats and float(stats["dv_spk"]) < 0.025:
        return f"Speaker conditioning collapse at step {step}: dv_spk={stats['dv_spk']:.4f}"
    if step >= 8000 and "dv_cfg" in stats and float(stats["dv_cfg"]) < 0.025:
        return f"CFG null-contrast collapse at step {step}: dv_cfg={stats['dv_cfg']:.4f}"
    if step >= 8000 and "spk_std" in stats and float(stats["spk_std"]) < 0.05:
        return f"Speaker representation collapse at step {step}: spk_std={stats['spk_std']:.4f}"
    return None


def select_transfer_clips(dataset):
    """Same deterministic 24 active vocal clips across 6 speakers as Pass 6 comparison."""
    groups: dict[int, list[int]] = {}
    for i, row in enumerate(dataset.rows):
        if row["split"] == "val_seen" and row["n_samples"] >= dataset.cfg.crop_samples and "vegetative" not in row.get("clip_id", "").lower():
            groups.setdefault(row["local_sid"], []).append(i)
    candidates = sorted(sid for sid, ids in groups.items() if len(ids) >= 4)
    random.Random(42).shuffle(candidates)
    items = []
    for sid in candidates:
        selected = []
        for i in groups[sid]:
            item = dataset[i]
            if item["valid_44"] == dataset.cfg.crop_samples and item["wav_44"].square().mean() > 1e-5 and (item["f0_100"] > 30).float().mean() >= 0.5:
                selected.append(item)
            if len(selected) == 4:
                items.extend(selected)
                break
        if len(items) == 24:
            return items
    raise ValueError("Need 6 val_seen speakers with 4 active vocal full-length clips each")


class TransferCheck:
    """Evaluates cross-speaker ECAPA transfer, leakage, and phoneme warp margin."""

    @torch.no_grad()
    def __init__(self, dataset, assets_dir: Path, extractor, mcfg, device: torch.device) -> None:
        self.cfg = dataset.cfg
        self.mcfg = mcfg
        self.device = device
        self.embed = load_ecapa(assets_dir, device)
        items = select_transfer_clips(dataset)
        refs = np.stack([self.embed(x["wav_44"].numpy()) for i, x in enumerate(items) if i % 4])
        centers = refs.reshape(6, 3, -1).mean(1)
        self.centers = centers / np.linalg.norm(centers, axis=1, keepdims=True).clip(min=1e-8)

        batch = default_collate(items)
        wav = batch["wav_16"].to(device)
        v16 = batch["valid_16"].to(device)
        h_raw, mask = extractor(wav, v16)
        self.h_in, self.act = normalize_content(h_raw, wav, v16, mask, content_norm=mcfg.content_norm, rms_db_thr=mcfg.active_in_rms_db)
        self.mask = mask

        with torch.random.fork_rng(devices=[torch.cuda.current_device()] if device.type == "cuda" else []):
            torch.manual_seed(42)
            warped = gpu_timbre_perturb(wav, v16, warp_range=(0.80, 1.25), eq_db_range=0.0)
            hw_raw, mw = extractor(warped, v16)
            self.w_in, self.w_act = normalize_content(hw_raw, warped, v16, mw, content_norm=mcfg.content_norm, rms_db_thr=mcfg.active_in_rms_db)

            pitched = praat_psola_pitch_shift_batch(wav, torch.full((wav.shape[0],), -6.0), v16)
            hp_raw, mp = extractor(pitched, v16)
            self.p_in, self.p_act = normalize_content(hp_raw, pitched, v16, mp, content_norm=mcfg.content_norm, rms_db_thr=mcfg.active_in_rms_db)

        energy = wav.unfold(1, 400, 320).square().mean(-1)
        t_use = min(self.act.shape[1], energy.shape[1])
        self.active = self.act.clone()
        self.active[:, :t_use] &= energy[:, :t_use] > (0.12 ** 2) * wav.square().mean(1, keepdim=True)
        self.active &= self.w_act
        self.active_p = self.active & self.p_act

        self.sids = batch["sid"][::4].to(device)
        self.ref_wav_44 = batch["wav_44"][1::4].to(device)
        self.rms = extract_log_rms_86hz(batch["wav_44"][::4].to(device), self.cfg, gain_jitter_db=0.0)
        self.f0, self.vuv = align_f0_vuv_to_mel(batch["f0_100"][::4].to(device), batch["vuv_100"][::4].to(device), self.cfg.crop_frames, centered=True)
        self.speaker_ids = self.sids.tolist()

    @torch.no_grad()
    def evaluate(self, bottleneck, cfm, mel_ext, vocoder) -> dict:
        cond, _, z_c = bottleneck(self.h_in, self.act)
        _, _, z_w = bottleneck(self.w_in, self.w_act)
        _, _, z_p6 = bottleneck(self.p_in, self.p_act)
        frames = F.normalize(z_c[self.active], dim=-1)
        same = (frames * F.normalize(z_w[self.active], dim=-1)).sum(-1).mean()
        same_p6 = (F.normalize(z_c[self.active_p], dim=-1) * F.normalize(z_p6[self.active_p], dim=-1)).sum(-1).mean()
        n = len(frames)
        cross = (frames.sum(0).square().sum() - frames.square().sum()) / max(1, n * (n - 1))

        pooled = (z_c * self.active.unsqueeze(-1)).sum(1) / self.active.sum(1, keepdim=True).clamp_min(1)
        by_spk = pooled.view(6, 4, -1)
        centers = (by_spk.sum(1, keepdim=True) - by_spk) / 3.0
        sim = torch.einsum("sfd,tfd->sft", F.normalize(by_spk, dim=-1), F.normalize(centers, dim=-1))
        accuracy = (sim.argmax(-1) == torch.arange(6, device=self.device)[:, None]).float().mean()

        inputs, _ = resample_content_to_mel(cond[::4], self.mask[::4], self.cfg.crop_frames)
        feats = encode_f0_features(self.f0, self.vuv, harmonics=cfm.cfg.f0_harmonics)
        harm_mel = build_harmonic_mel_comb(self.f0, self.vuv, mel_ext) if cfm.cfg.use_harm_comb else None

        use_perc = bool(getattr(cfm.cfg, "use_timbre_perceiver", False))
        mel_ref = None
        ref_mask = None
        tgt_sids = self.sids.roll(-1)
        if use_perc:
            raw_ref = mel_ext(self.ref_wav_44.roll(-1, dims=0))
            mel_ref = mel_ext.normalize(raw_ref)
            ref_mask = raw_ref.amax(dim=1) > -10.5
            tgt_sids = None

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            mels = cfm.sample(
                inputs, feats, self.rms, tgt_sids, harm_mel=harm_mel,
                steps=12, schedule="fine_end", seed=42,
                mel_ref=mel_ref, ref_mask=ref_mask,
            )
            # Anti-collapse sensitivity probes at t=0.5 (detects FiLM/content/CFG collapse early).
            B_p = inputs.shape[0]
            gen_p = torch.Generator(device=self.device).manual_seed(123)
            x_probe = torch.randn((B_p, cfm.cfg.n_mels, self.cfg.crop_frames), device=self.device, generator=gen_p)
            t_probe = torch.full((B_p,), 0.5, device=self.device)
            c_enc = cfm.encode_condition(inputs, feats, self.rms)
            c_enc_roll = cfm.encode_condition(inputs.roll(1, dims=0), feats, self.rms)
            v_tgt = cfm.forward_with_cond(x_probe, t_probe, c_enc, tgt_sids, harm_mel=harm_mel, mel_ref=mel_ref, ref_mask=ref_mask).float()
            v_null = cfm.forward_with_cond(x_probe, t_probe, c_enc, None, harm_mel=harm_mel, mel_ref=None, ref_mask=None).float()
            v_cswap = cfm.forward_with_cond(x_probe, t_probe, c_enc_roll, tgt_sids, harm_mel=harm_mel, mel_ref=mel_ref, ref_mask=ref_mask).float()
            tgt_sids_roll = None if tgt_sids is None else tgt_sids.roll(1, dims=0)
            mel_ref_roll = None if mel_ref is None else mel_ref.roll(1, dims=0)
            ref_mask_roll = None if ref_mask is None else ref_mask.roll(1, dims=0)
            v_sswap = cfm.forward_with_cond(x_probe, t_probe, c_enc, tgt_sids_roll, harm_mel=harm_mel, mel_ref=mel_ref_roll, ref_mask=ref_mask_roll).float()
        dv_cnt = float((v_tgt - v_cswap).square().mean().sqrt().item())
        dv_cfg = float((v_tgt - v_null).square().mean().sqrt().item())
        dv_spk = float((v_tgt - v_sswap).square().mean().sqrt().item())

        # Speaker geometry health probe (detects V3 FiLM speaker variance / null-distance collapse).
        spk_h_tgt, tok_tgt = cfm._resolve_speaker(B_p, self.device, torch.float32, tgt_sids, mel_ref, ref_mask, None)
        spk_h_null, tok_null = cfm._resolve_speaker(B_p, self.device, torch.float32, None, None, None, None)
        if tok_tgt is not None and tok_null is not None:
            spk_std = float(tok_tgt.float().std(dim=0, unbiased=False).mean().item())
            spk_null_dist = float((tok_tgt.float() - tok_null.float()).norm(dim=-1).mean().item())
        else:
            spk_std = float(spk_h_tgt.float().std(dim=0, unbiased=False).mean().item())
            spk_null_dist = float((spk_h_tgt.float() - spk_h_null.float()).norm(dim=-1).mean().item())

        denorm = mel_ext.denormalize(mels.float())
        if mel_ext.cfg.vocoder_type == "pc_nsf_hifigan":
            audio = decode_pc_nsf_fp32(vocoder, denorm, self.f0).cpu().numpy()
        else:
            audio = decode_bigvgan_fp32(vocoder, denorm).cpu().numpy()
        vectors = np.stack([self.embed(x) for x in audio])
        src = (vectors * self.centers).sum(1)
        tgt = (vectors * np.roll(self.centers, -1, axis=0)).sum(1)
        return {
            "to_src": round(float(src.mean()), 5),
            "to_tgt": round(float(tgt.mean()), 5),
            "margin": round(float((tgt - src).mean()), 5),
            "spk_acc_utt_centroid": round(float(accuracy), 5),
            "phonetic_margin_cross": round(float(same - cross), 5),
            "pitch_m6_cos": round(float(same_p6), 5),
            "z_erank": round(effective_rank(z_c, self.active), 2),
            "dv_cnt": round(dv_cnt, 4),
            "dv_spk": round(dv_spk, 4),
            "dv_cfg": round(dv_cfg, 4),
            "spk_std": round(spk_std, 4),
            "spk_null_dist": round(spk_null_dist, 3),
            "pairs": [
                {"source": sid, "target": self.speaker_ids[(i + 1) % 6], "to_src": round(float(src[i]), 5), "to_tgt": round(float(tgt[i]), 5)}
                for i, sid in enumerate(self.speaker_ids)
            ],
        }
