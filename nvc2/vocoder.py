"""Self-contained OpenVPI PC-NSF-HiFiGAN vocoder and F0 unvoiced log-interpolation decoder."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Conv1d, ConvTranspose1d
from torch.nn.utils import remove_weight_norm, weight_norm

_LRELU_SLOPE = 0.1


class AttrDict(dict):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.__dict__ = self


def _init_weights(m: nn.Module, mean: float = 0.0, std: float = 0.01) -> None:
    if "Conv" in m.__class__.__name__:
        m.weight.data.normal_(mean, std)
        if getattr(m, "bias", None) is not None:
            m.bias.data.normal_(mean, std)


def _get_padding(kernel_size: int, dilation: int = 1) -> int:
    return int((kernel_size * dilation - dilation) / 2)


class ResBlock1(nn.Module):
    def __init__(self, h: AttrDict, channels: int, kernel_size: int = 3, dilation: tuple[int, ...] = (1, 3, 5)) -> None:
        super().__init__()
        self.h = h
        self.convs1 = nn.ModuleList(
            [
                weight_norm(Conv1d(channels, channels, kernel_size, 1, dilation=d, padding=_get_padding(kernel_size, d)))
                for d in dilation
            ]
        )
        self.convs1.apply(_init_weights)
        self.convs2 = nn.ModuleList(
            [weight_norm(Conv1d(channels, channels, kernel_size, 1, dilation=1, padding=_get_padding(kernel_size, 1))) for _ in dilation]
        )
        self.convs2.apply(_init_weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for c1, c2 in zip(self.convs1, self.convs2):
            xt = F.leaky_relu(x, _LRELU_SLOPE)
            xt = c1(xt)
            xt = F.leaky_relu(xt, _LRELU_SLOPE, True)
            xt = c2(xt)
            x = xt + x
        return x

    def remove_weight_norm(self) -> None:
        for layer in self.convs1:
            remove_weight_norm(layer)
        for layer in self.convs2:
            remove_weight_norm(layer)


class ResBlock2(nn.Module):
    def __init__(self, h: AttrDict, channels: int, kernel_size: int = 3, dilation: tuple[int, ...] = (1, 3)) -> None:
        super().__init__()
        self.h = h
        self.convs = nn.ModuleList(
            [
                weight_norm(Conv1d(channels, channels, kernel_size, 1, dilation=d, padding=_get_padding(kernel_size, d)))
                for d in dilation
            ]
        )
        self.convs.apply(_init_weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for conv in self.convs:
            xt = F.leaky_relu(x, _LRELU_SLOPE)
            xt = conv(xt)
            x = xt + x
        return x

    def remove_weight_norm(self) -> None:
        for layer in self.convs:
            remove_weight_norm(layer)


class SineGen(nn.Module):
    def __init__(
        self,
        samp_rate: int,
        harmonic_num: int = 0,
        sine_amp: float = 0.1,
        noise_std: float = 0.003,
        voiced_threshold: float = 0.0,
    ) -> None:
        super().__init__()
        self.sine_amp = sine_amp
        self.noise_std = noise_std
        self.harmonic_num = harmonic_num
        self.dim = self.harmonic_num + 1
        self.sampling_rate = samp_rate
        self.voiced_threshold = voiced_threshold

    def _f02sine(
        self,
        f0: torch.Tensor,
        upp: int,
        phase_init: float = 0.0,
        rand_ini: torch.Tensor | None = None,
    ) -> torch.Tensor:
        rad = f0 / self.sampling_rate * torch.arange(1, upp + 1, device=f0.device, dtype=f0.dtype)
        rad2 = torch.fmod(rad[..., -1:].float() + 0.5, 1.0) - 0.5
        rad_acc = rad2.cumsum(dim=1).fmod(1.0).to(f0)
        rad = rad + F.pad(rad_acc[:, :-1, :], (0, 0, 1, 0))
        if abs(phase_init) > 0.0:
            rad = rad + phase_init
        rad = rad.reshape(f0.shape[0], -1, 1)
        rad = rad * torch.arange(1, self.dim + 1, device=f0.device, dtype=f0.dtype).reshape(1, 1, -1)
        if rand_ini is None:
            rand_ini_eff = torch.rand(1, 1, self.dim, device=f0.device, dtype=f0.dtype)
            rand_ini_eff[..., 0] = 0
        else:
            rand_ini_eff = rand_ini.to(device=f0.device, dtype=f0.dtype)
        rad = rad + rand_ini_eff
        return torch.sin(2.0 * math.pi * rad)

    @torch.no_grad()
    def forward(
        self,
        f0: torch.Tensor,
        upp: int,
        phase_init: float = 0.0,
        rand_ini: torch.Tensor | None = None,
    ) -> torch.Tensor:
        f0 = f0.unsqueeze(-1)
        sine_waves = self._f02sine(f0, upp, phase_init=phase_init, rand_ini=rand_ini) * self.sine_amp
        uv = (f0 > self.voiced_threshold).float()
        uv = F.interpolate(uv.transpose(2, 1), scale_factor=upp, mode="nearest").transpose(2, 1)
        noise_amp = uv * self.noise_std + (1.0 - uv) * self.sine_amp / 3.0
        noise = noise_amp * torch.randn_like(sine_waves)
        return sine_waves * uv + noise


class SourceModuleHnNSF(nn.Module):
    def __init__(
        self,
        sampling_rate: int,
        harmonic_num: int = 0,
        sine_amp: float = 0.1,
        add_noise_std: float = 0.003,
        voiced_threshold: float = 0.0,
    ) -> None:
        super().__init__()
        self.sine_amp = sine_amp
        self.noise_std = add_noise_std
        self.l_sin_gen = SineGen(sampling_rate, harmonic_num, sine_amp, add_noise_std, voiced_threshold)
        self.l_linear = nn.Linear(harmonic_num + 1, 1)
        self.l_tanh = nn.Tanh()

    def forward(
        self,
        x: torch.Tensor,
        upp: int,
        phase_init: float = 0.0,
        rand_ini: torch.Tensor | None = None,
    ) -> torch.Tensor:
        sine_wavs = self.l_sin_gen(x, upp, phase_init=phase_init, rand_ini=rand_ini)
        return self.l_tanh(self.l_linear(sine_wavs))


class PcNsfHifiganGenerator(nn.Module):
    """Exact state-dict match for OpenVPI NSF-HiFiGAN / PC-NSF-HiFiGAN checkpoints."""

    def __init__(self, h: AttrDict) -> None:
        super().__init__()
        self.h = h
        self.num_kernels = len(h.resblock_kernel_sizes)
        self.num_upsamples = len(h.upsample_rates)
        self.mini_nsf = bool(getattr(h, "mini_nsf", False))
        self.noise_sigma = float(getattr(h, "noise_sigma", 0.0) or 0.0)

        if self.mini_nsf:
            self.source_sr = h.sampling_rate / int(np.prod(h.upsample_rates[2:]))
            self.upp = int(np.prod(h.upsample_rates[:2]))
        else:
            self.source_sr = h.sampling_rate
            self.upp = int(np.prod(h.upsample_rates))
            self.m_source = SourceModuleHnNSF(sampling_rate=h.sampling_rate, harmonic_num=8)
            self.noise_convs = nn.ModuleList()

        self.conv_pre = weight_norm(Conv1d(h.num_mels, h.upsample_initial_channel, 7, 1, padding=3))
        self.ups = nn.ModuleList()
        self.resblocks = nn.ModuleList()
        resblock = ResBlock1 if str(h.resblock) == "1" else ResBlock2
        ch = h.upsample_initial_channel
        for i, (u, k) in enumerate(zip(h.upsample_rates, h.upsample_kernel_sizes)):
            ch //= 2
            self.ups.append(weight_norm(ConvTranspose1d(2 * ch, ch, k, u, padding=(k - u) // 2)))
            for k_r, d_r in zip(h.resblock_kernel_sizes, h.resblock_dilation_sizes):
                self.resblocks.append(resblock(h, ch, k_r, tuple(d_r)))
            if not self.mini_nsf:
                if i + 1 < len(h.upsample_rates):
                    stride_f0 = int(np.prod(h.upsample_rates[i + 1 :]))
                    self.noise_convs.append(Conv1d(1, ch, kernel_size=stride_f0 * 2, stride=stride_f0, padding=stride_f0 // 2))
                else:
                    self.noise_convs.append(Conv1d(1, ch, kernel_size=1))
            elif i == 1:
                self.source_conv = Conv1d(1, ch, 1)
                self.source_conv.apply(_init_weights)

        self.conv_post = weight_norm(Conv1d(ch, 1, 7, 1, padding=3))
        self.ups.apply(_init_weights)
        self.conv_post.apply(_init_weights)

    def fastsinegen(self, f0: torch.Tensor, phase_init: float = 0.0) -> torch.Tensor:
        n = torch.arange(1, self.upp + 1, device=f0.device, dtype=f0.dtype)
        s0 = f0.unsqueeze(-1) / self.source_sr
        ds0 = F.pad(s0[:, 1:, :] - s0[:, :-1, :], (0, 0, 0, 1))
        rad = s0 * n + 0.5 * ds0 * n * (n - 1) / self.upp
        rad2 = torch.fmod(rad[..., -1:].float() + 0.5, 1.0) - 0.5
        rad_acc = rad2.cumsum(dim=1).fmod(1.0).to(f0)
        rad = rad + F.pad(rad_acc[:, :-1, :], (0, 0, 1, 0))
        if abs(phase_init) > 0.0:
            rad = rad + phase_init
        rad = rad.reshape(f0.shape[0], 1, -1)
        return torch.sin(2.0 * math.pi * rad)

    def forward(
        self,
        x: torch.Tensor,
        f0: torch.Tensor,
        phase_init: float = 0.0,
        rand_ini: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.mini_nsf:
            har_source = self.fastsinegen(f0, phase_init=phase_init)
        else:
            har_source = self.m_source(f0, self.upp, phase_init=phase_init, rand_ini=rand_ini).transpose(1, 2)
        x = self.conv_pre(x)
        if self.noise_sigma > 0.0:
            x = x + self.noise_sigma * torch.randn_like(x)
        for i in range(self.num_upsamples):
            x = F.leaky_relu(x, _LRELU_SLOPE, True)
            x = self.ups[i](x)
            if not self.mini_nsf:
                x = x + self.noise_convs[i](har_source)
            elif i == 1:
                x = x + self.source_conv(har_source)
            xs = self.resblocks[i * self.num_kernels](x)
            for j in range(1, self.num_kernels):
                xs = xs + self.resblocks[i * self.num_kernels + j](x)
            x = xs / self.num_kernels
        x = F.leaky_relu(x, inplace=True)
        return torch.tanh(self.conv_post(x))

    def remove_weight_norm(self) -> None:
        for layer in self.ups:
            remove_weight_norm(layer)
        for block in self.resblocks:
            block.remove_weight_norm()
        remove_weight_norm(self.conv_pre)
        remove_weight_norm(self.conv_post)


def resolve_vocoder_dir(path: str | Path) -> Path:
    p = Path(path)
    if (p / "config.json").is_file():
        return p
    if not p.exists():
        raise FileNotFoundError(f"Vocoder path does not exist: {p}")
    matches = sorted(p.rglob("config.json"))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected 1 config.json under {p}, found {len(matches)}: {matches}")
    return matches[0].parent


def load_pc_nsf_hifigan_fp32(ckpt_dir: str | Path, device: torch.device) -> PcNsfHifiganGenerator:
    vdir = resolve_vocoder_dir(ckpt_dir)
    cfg = json.loads((vdir / "config.json").read_text(encoding="utf-8"))
    cfg.setdefault("mini_nsf", False)
    cfg.setdefault("noise_sigma", 0.0)
    gen = PcNsfHifiganGenerator(AttrDict(cfg))
    blob = torch.load(str(vdir / "model.ckpt"), map_location="cpu", weights_only=False)
    gen.load_state_dict(blob["generator"], strict=True)
    gen.remove_weight_norm()
    gen = gen.eval().float().to(device)
    for param in gen.parameters():
        param.requires_grad_(False)
    return gen


def interp_f0_uv(f0: torch.Tensor, max_uv_interp_frames: int = 0) -> torch.Tensor:
    """Log2-interpolate unvoiced F0 gaps; 0 leaves raw 0.0 (default), >0 fills interior gaps <= N frames, <0 fills all."""
    if max_uv_interp_frames == 0:
        f = f0.float()
        return torch.where(f > 0.0, f, torch.zeros_like(f))

    single = f0.ndim == 1
    f0_2d = f0.unsqueeze(0) if single else f0
    arr = f0_2d.detach().float().cpu().numpy().copy()
    changed = False
    for b in range(arr.shape[0]):
        row = arr[b]
        uv = row <= 0.0
        if not uv.any() or uv.all():
            continue
        if max_uv_interp_frames < 0:
            lf = np.log2(np.where(uv, 1.0, row))
            lf[uv] = np.interp(np.where(uv)[0], np.where(~uv)[0], lf[~uv])
            arr[b] = (2.0 ** lf).astype(np.float32)
            changed = True
            continue
        n = len(row)
        i = 0
        while i < n:
            if not uv[i]:
                i += 1
                continue
            j = i
            while j < n and uv[j]:
                j += 1
            if i > 0 and j < n and (j - i) <= max_uv_interp_frames:
                la = math.log2(float(row[i - 1]))
                lb = math.log2(float(row[j]))
                span = float(j - i + 1)
                for k in range(i, j):
                    frac = float(k - i + 1) / span
                    row[k] = 2.0 ** (la + (lb - la) * frac)
                changed = True
            i = j
    out = torch.from_numpy(arr).to(device=f0.device, dtype=torch.float32) if changed else f0_2d.float()
    return out.squeeze(0) if single else out


@torch.no_grad()
def decode_pc_nsf_fp32(
    vocoder: PcNsfHifiganGenerator,
    log_mel: torch.Tensor,
    f0_86: torch.Tensor,
    chunk_frames: int = 517,
    hop_size: int = 512,
    max_uv_interp_frames: int = 0,
) -> torch.Tensor:
    single = log_mel.ndim == 2
    if single:
        log_mel = log_mel.unsqueeze(0)
    if f0_86.ndim == 1:
        f0_86 = f0_86.unsqueeze(0).expand(log_mel.shape[0], -1)

    mel = log_mel.float()
    T = mel.shape[2]
    if T <= chunk_frames:
        f0_in = interp_f0_uv(f0_86, max_uv_interp_frames=max_uv_interp_frames)
        wav = vocoder(mel, f0_in).squeeze(1)
        return wav.squeeze(0) if single else wav

    if mel.shape[0] > 1:
        items = [
            decode_pc_nsf_fp32(
                vocoder,
                mel[i],
                f0_86[i],
                chunk_frames=chunk_frames,
                hop_size=hop_size,
                max_uv_interp_frames=max_uv_interp_frames,
            )
            for i in range(mel.shape[0])
        ]
        return torch.stack(items, dim=0)

    wav_np = decode_pc_nsf_context_trim(
        vocoder,
        mel[0],
        f0_86[0],
        sr=44_100,
        hop_size=hop_size,
        core_sec=6.0,
        ctx_frames=16,
        xfade_ms=15.0,
        max_uv_interp_frames=max_uv_interp_frames,
    )
    out = torch.from_numpy(wav_np).to(device=mel.device, dtype=torch.float32)
    return out if single else out.unsqueeze(0)


def _compute_vocoder_phase_prefix(
    f0_interp: torch.Tensor,
    source_sr: float,
    upp: int,
    mini_nsf: bool,
) -> list[float]:
    """Precompute cumulative cycle offset entering each frame in float64 for seamless chunk phase."""
    f0_64 = f0_interp.reshape(-1).double()
    t_all = int(f0_64.shape[0])
    if t_all <= 1:
        return [0.0] * t_all
    s0 = f0_64 / float(source_sr)
    if mini_nsf:
        ds0 = F.pad(s0[1:] - s0[:-1], (0, 1))
        last_rad = s0 * float(upp) + 0.5 * ds0 * float(upp - 1)
    else:
        last_rad = s0 * float(upp)
    rad2 = torch.fmod(last_rad + 0.5, 1.0) - 0.5
    rad_acc = torch.fmod(rad2.cumsum(dim=0), 1.0)
    prefix = F.pad(rad_acc[:-1], (1, 0))
    return prefix.cpu().tolist()


@torch.no_grad()
def decode_pc_nsf_context_trim(
    vocoder: PcNsfHifiganGenerator,
    mel_full: torch.Tensor,  # [128, T]
    f0_full: torch.Tensor,   # [T]
    sr: int = 44_100,
    hop_size: int = 512,
    core_sec: float = 6.0,
    ctx_frames: int = 16,
    xfade_ms: float = 15.0,
    max_uv_interp_frames: int = 0,
) -> np.ndarray:
    """Decode long log-mel + F0 with symmetric mel/F0 context padding, phase continuity, and 15ms crossfade."""
    T_all = mel_full.shape[-1]
    f0_interp = interp_f0_uv(f0_full.reshape(-1), max_uv_interp_frames=max_uv_interp_frames).to(
        device=mel_full.device, dtype=torch.float32
    )
    if f0_interp.shape[0] < T_all:
        f0_interp = F.pad(f0_interp, (0, T_all - f0_interp.shape[0]))
    elif f0_interp.shape[0] > T_all:
        f0_interp = f0_interp[:T_all]

    phase_prefix = _compute_vocoder_phase_prefix(
        f0_interp, vocoder.source_sr, vocoder.upp, vocoder.mini_nsf
    )
    rand_ini: torch.Tensor | None = None
    if not vocoder.mini_nsf:
        dim = vocoder.m_source.l_sin_gen.dim
        rand_ini = torch.rand(1, 1, dim, device=mel_full.device, dtype=torch.float32)
        rand_ini[..., 0] = 0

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

        seg_mel = mel_full[:, in_start:in_end].float().unsqueeze(0)
        seg_f0 = f0_interp[in_start:in_end].float().unsqueeze(0)
        seg_wav = vocoder(
            seg_mel, seg_f0, phase_init=float(phase_prefix[in_start]), rand_ini=rand_ini
        ).squeeze().cpu().numpy()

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
