"""Shared EMA, LR/GRL schedules, silence/room-tone pause augmentation, and BigVGAN-v2 FP32 decoding."""

from __future__ import annotations

import copy
import glob
import math
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import AudioConfig


def count_parameters(module: nn.Module, trainable_only: bool = False) -> int:
    return sum(p.numel() for p in module.parameters() if (not trainable_only or p.requires_grad))


class EMAHelper:
    def __init__(self, models: dict[str, nn.Module], decay: float = 0.999) -> None:
        self.decay = decay
        self.shadow: dict[str, dict[str, torch.Tensor]] = {
            mname: {k: v.detach().float().clone() for k, v in m.state_dict().items()}
            for mname, m in models.items()
        }

    @torch.no_grad()
    def update(self, models: dict[str, nn.Module], step: int | None = None) -> None:
        d = min(self.decay, (1.0 + step) / (10.0 + step)) if step is not None else self.decay
        for mname, m in models.items():
            sh = self.shadow[mname]
            for k, v in m.state_dict().items():
                if not v.is_floating_point():
                    sh[k].copy_(v)
                else:
                    sh[k].mul_(d).add_(v.detach().float(), alpha=1.0 - d)

    def copy_to(self, models: dict[str, nn.Module]) -> dict[str, nn.Module]:
        out: dict[str, nn.Module] = {}
        for mname, m in models.items():
            cloned = copy.deepcopy(m).eval()
            ref_dtype = next((p.dtype for p in cloned.parameters()), torch.float32)
            cloned.load_state_dict(
                {k: (v.to(dtype=ref_dtype) if v.is_floating_point() else v) for k, v in self.shadow[mname].items()},
                strict=True,
            )
            out[mname] = cloned
        return out


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_bigvgan_fp32(
    bigvgan_repo: str | Path,
    device: torch.device,
    model_id: str = "nvidia/bigvgan_v2_44khz_128band_512x",
) -> nn.Module:
    parent_dir = str(Path(bigvgan_repo).resolve().parent)
    if parent_dir not in sys.path:
        sys.path.insert(0, parent_dir)
    from bigvgan import bigvgan as bigvgan_mod

    hf_home = os.environ.get("HF_HOME", os.path.expanduser("~/rvc_cfm_work/hf_cache"))
    repo_slug = "models--" + model_id.replace("/", "--")
    snaps = sorted(glob.glob(os.path.join(hf_home, "hub", repo_slug, "snapshots", "*")))
    if snaps:
        snap = snaps[-1]
        h = bigvgan_mod.load_hparams_from_json(os.path.join(snap, "config.json"))
        voc = bigvgan_mod.BigVGAN(h, use_cuda_kernel=False)
        sd = torch.load(os.path.join(snap, "bigvgan_generator.pt"), map_location="cpu", weights_only=False)
        voc.load_state_dict(sd["generator"], strict=True)
    else:
        voc = bigvgan_mod.BigVGAN.from_pretrained(model_id, use_cuda_kernel=False, local_files_only=True)
    voc.remove_weight_norm()
    voc = voc.eval().float().to(device)
    for p in voc.parameters():
        p.requires_grad_(False)
    return voc


@torch.no_grad()
def decode_bigvgan_fp32(
    vocoder: nn.Module,
    log_mel: torch.Tensor,
    chunk_frames: int = 517,
    overlap_frames: int = 43,
    hop_size: int = 512,
    batch_size: int = 4,
) -> torch.Tensor:
    single = log_mel.ndim == 2
    if single:
        log_mel = log_mel.unsqueeze(0)
    if log_mel.shape[0] != 1:
        return torch.cat(
            [decode_bigvgan_fp32(vocoder, log_mel[i : i + 1], chunk_frames, overlap_frames, hop_size, batch_size) for i in range(log_mel.shape[0])],
            dim=0,
        )
    mel = log_mel.float()
    T = mel.shape[2]
    if T <= chunk_frames:
        wav = vocoder(mel).squeeze(1)
        return wav.squeeze(0) if single else wav

    wav_np = decode_bigvgan_context_trim(vocoder, mel[0], sr=44_100, hop_size=hop_size, core_sec=6.0, ctx_frames=16, xfade_ms=15.0)
    out = torch.from_numpy(wav_np).to(device=mel.device, dtype=torch.float32)
    return out if single else out.unsqueeze(0)


@torch.no_grad()
def decode_bigvgan_context_trim(
    vocoder: nn.Module,
    mel_full: torch.Tensor,  # [128, T]
    sr: int = 44_100,
    hop_size: int = 512,
    core_sec: float = 6.0,
    ctx_frames: int = 16,
    xfade_ms: float = 15.0,
) -> np.ndarray:
    """Decode long log-mel with symmetric mel context padding and 15ms waveform crossfade."""
    T_all = mel_full.shape[-1]
    core_f = round(core_sec * sr / hop_size)
    ov_samp = round(xfade_ms * 1e-3 * sr)
    ov_f_extra = int(math.ceil(ov_samp / hop_size))

    out_wav = np.zeros(T_all * hop_size, dtype=np.float64)
    out_w = np.zeros(T_all * hop_size, dtype=np.float64)
    pos_f = 0
    while pos_f < T_all:
        core_end = min(T_all, pos_f + core_f)
        right_extra = ov_f_extra if core_end < T_all else 0
        want_end = min(T_all, core_end + right_extra)
        in_start = max(0, pos_f - ctx_frames)
        in_end = min(T_all, want_end + ctx_frames)

        seg_wav = vocoder(mel_full[:, in_start:in_end].float().unsqueeze(0)).squeeze().cpu().numpy()
        left_trim = (pos_f - in_start) * hop_size
        need_samp = (want_end - pos_f) * hop_size
        seg_trimmed = seg_wav[left_trim : left_trim + need_samp]
        real_n = len(seg_trimmed)

        win = np.ones(real_n, dtype=np.float64)
        if pos_f > 0 and ov_samp > 0 and real_n >= ov_samp:
            win[:ov_samp] = np.sin(np.linspace(0.0, 0.5 * math.pi, ov_samp)) ** 2
        if core_end < T_all and ov_samp > 0:
            boundary_rel = (core_end - pos_f) * hop_size
            fade_end = min(real_n, boundary_rel + ov_samp)
            fade_len = fade_end - boundary_rel
            if fade_len > 0:
                win[boundary_rel:fade_end] = np.cos(np.linspace(0.0, 0.5 * math.pi, fade_len)) ** 2
                win[fade_end:] = 0.0

        dst_start = pos_f * hop_size
        out_wav[dst_start : dst_start + real_n] += seg_trimmed * win
        out_w[dst_start : dst_start + real_n] += win
        pos_f = core_end

    return (out_wav / np.maximum(out_w, 1e-8)).astype(np.float32)


def _room_tone(length: int, device: torch.device, amp: float) -> torch.Tensor:
    white = torch.randn(length, device=device)
    if length < 2:
        return white * amp
    pink = white.clone()
    pink[1:] = 0.65 * white[1:] + 0.35 * white[:-1]
    return pink * amp


@torch.no_grad()
def inject_silence_batch(
    wav_44: torch.Tensor,
    wav_16: torch.Tensor,
    valid_44: torch.Tensor,
    valid_16: torch.Tensor,
    valid_mel: torch.Tensor,
    f0_100: torch.Tensor,
    vuv_100: torch.Tensor,
    cfg: AudioConfig,
    prob: float = 0.12,
    wav_16_ps: torch.Tensor | None = None,
) -> None:
    """40% digital silence, 30% room tone (-58..-78 dB), 30% smooth mid-clip pause cutouts."""
    del valid_mel
    B = wav_44.shape[0]
    mask = torch.rand(B, device=wav_44.device) < prob
    fade_44 = int(0.015 * cfg.sr)
    fade_16 = int(0.015 * cfg.analysis_sr)

    for b in torch.nonzero(mask, as_tuple=False).flatten().tolist():
        v44 = int(valid_44[b].item())
        v16 = int(valid_16[b].item())
        u = random.random()
        if u < 0.40 or v44 < int(1.5 * cfg.sr):
            wav_44[b, :v44].zero_()
            wav_16[b, :v16].zero_()
            if wav_16_ps is not None:
                wav_16_ps[b, :v16].zero_()
            f0_100[b].zero_()
            vuv_100[b].zero_()
        elif u < 0.70:
            amp = 10.0 ** (random.uniform(-78.0, -58.0) / 20.0)
            wav_44[b, :v44] = _room_tone(v44, wav_44.device, amp)
            rt_16 = _room_tone(v16, wav_16.device, amp)
            wav_16[b, :v16] = rt_16
            if wav_16_ps is not None:
                wav_16_ps[b, :v16] = rt_16
            f0_100[b].zero_()
            vuv_100[b].zero_()
        else:
            span_sec = random.uniform(0.35, 1.20)
            span_44 = min(v44 - 2 * fade_44, int(span_sec * cfg.sr))
            s44 = random.randint(fade_44, max(fade_44, v44 - span_44 - fade_44))
            e44 = s44 + span_44
            amp = 10.0 ** (random.uniform(-80.0, -60.0) / 20.0)
            wav_44[b, s44 - fade_44 : s44] *= torch.cos(torch.linspace(0.0, 0.5 * math.pi, fade_44, device=wav_44.device)) ** 2
            wav_44[b, e44 : min(v44, e44 + fade_44)] *= torch.sin(torch.linspace(0.0, 0.5 * math.pi, min(v44, e44 + fade_44) - e44, device=wav_44.device)) ** 2
            wav_44[b, s44:e44] = _room_tone(span_44, wav_44.device, amp)

            s16 = min(v16, int(round(s44 * cfg.analysis_sr / float(cfg.sr))))
            e16 = min(v16, int(round(e44 * cfg.analysis_sr / float(cfg.sr))))
            if e16 > s16:
                f_l = min(fade_16, s16)
                cos_l = (torch.cos(torch.linspace(0.0, 0.5 * math.pi, f_l, device=wav_16.device)) ** 2) if f_l > 0 else None
                f_r = min(fade_16, v16 - e16)
                sin_r = (torch.sin(torch.linspace(0.0, 0.5 * math.pi, f_r, device=wav_16.device)) ** 2) if f_r > 0 else None
                rt_16 = _room_tone(e16 - s16, wav_16.device, amp)
                for target_16 in (wav_16, wav_16_ps):
                    if target_16 is None:
                        continue
                    if cos_l is not None:
                        target_16[b, s16 - f_l : s16] *= cos_l
                    if sin_r is not None:
                        target_16[b, e16 : e16 + f_r] *= sin_r
                    target_16[b, s16:e16] = rt_16

            s100 = min(f0_100.shape[1], int(round(s44 / float(cfg.sr) * 100.0)))
            e100 = min(f0_100.shape[1], int(round(e44 / float(cfg.sr) * 100.0)))
            if e100 > s100:
                f0_100[b, s100:e100] = 0.0
                vuv_100[b, s100:e100] = 0.0


def cosine_warmup_lr(step: int, total_steps: int, warmup_steps: int, max_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return max_lr * float(step + 1) / float(max(1, warmup_steps))
    progress = min(max(float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)), 0.0), 1.0)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def grl_lambda_schedule(step: int, start_step: int, end_step: int, max_lambd: float) -> float:
    if step < start_step:
        return 0.0
    if step >= end_step:
        return max_lambd
    return max_lambd * float(step - start_step) / float(max(1, end_step - start_step))
