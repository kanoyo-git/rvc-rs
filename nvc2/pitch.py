"""Pure PyTorch 100 Hz RMVPE pitch extractor and mel-centered F0/VUV encoding."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SR_16K = 16_000
RMVPE_FFT = 1024
RMVPE_HOP = 160
RMVPE_BINS = 360
RMVPE_CENTS_OFFSET = 1997.379408437619


def _rmvpe_mel_filterbank() -> torch.Tensor:
    def to_mel(hz: float) -> float:
        return 2595.0 * math.log10(1.0 + hz / 700.0)

    def to_hz(mel: float) -> float:
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    low = to_mel(30.0)
    step = (to_mel(8000.0) - low) / 129.0
    freqs = [to_hz(low + i * step) for i in range(130)]
    fb = np.zeros((128, RMVPE_FFT // 2 + 1), dtype=np.float32)
    hz_bins = np.arange(RMVPE_FFT // 2 + 1, dtype=np.float64) * (SR_16K / RMVPE_FFT)
    for m in range(128):
        f0, f1, f2 = freqs[m], freqs[m + 1], freqs[m + 2]
        lower = (hz_bins - f0) / (f1 - f0)
        upper = (f2 - hz_bins) / (f2 - f1)
        fb[m] = (np.maximum(0.0, np.minimum(lower, upper)) * 2.0 / (f2 - f0)).astype(np.float32)
    return torch.from_numpy(fb)


class ConvBlockRes(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, momentum: float = 0.01) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, 1, 1, bias=False),
            nn.BatchNorm2d(out_channels, eps=1e-5, momentum=momentum),
            nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False),
            nn.BatchNorm2d(out_channels, eps=1e-5, momentum=momentum),
            nn.ReLU(),
        )
        if in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, 1)
            self.is_shortcut = True
        else:
            self.is_shortcut = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv(x)
        return out + (self.shortcut(x) if self.is_shortcut else x)


class ResEncoderBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, n_blocks: int = 4, momentum: float = 0.01) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            ConvBlockRes(in_c, out_c, momentum),
            *[ConvBlockRes(out_c, out_c, momentum) for _ in range(n_blocks - 1)],
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.conv(x)
        return F.avg_pool2d(h, kernel_size=(2, 2)), h


class Encoder(nn.Module):
    def __init__(self, in_channels: int = 1, n_layers: int = 5, n_blocks: int = 4, momentum: float = 0.01) -> None:
        super().__init__()
        self.bn = nn.BatchNorm2d(in_channels, eps=1e-5, momentum=momentum)
        layers, c, out_c = [], in_channels, 16
        for _ in range(n_layers):
            layers.append(ResEncoderBlock(c, out_c, n_blocks, momentum))
            c, out_c = out_c, out_c * 2
        self.layers = nn.ModuleList(layers)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        x = self.bn(x)
        skips = []
        for layer in self.layers:
            x, skip = layer(x)
            skips.append(skip)
        return x, skips


class ResIntermediateBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, n_blocks: int = 4, momentum: float = 0.01) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            ConvBlockRes(in_c, out_c, momentum),
            *[ConvBlockRes(out_c, out_c, momentum) for _ in range(n_blocks - 1)],
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Intermediate(nn.Module):
    def __init__(self, in_c: int = 256, out_c: int = 512, n_layers: int = 4, n_blocks: int = 4, momentum: float = 0.01) -> None:
        super().__init__()
        layers = [ResIntermediateBlock(in_c, out_c, n_blocks, momentum)]
        layers.extend(ResIntermediateBlock(out_c, out_c, n_blocks, momentum) for _ in range(n_layers - 1))
        self.layers = nn.ModuleList(layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


class ResDecoderBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, n_blocks: int = 4, momentum: float = 0.01) -> None:
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.ConvTranspose2d(in_c, out_c, kernel_size=3, stride=2, padding=1, output_padding=1, bias=False),
            nn.BatchNorm2d(out_c, eps=1e-5, momentum=momentum),
            nn.ReLU(),
        )
        self.conv2 = nn.Sequential(
            ConvBlockRes(out_c * 2, out_c, momentum),
            *[ConvBlockRes(out_c, out_c, momentum) for _ in range(n_blocks - 1)],
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        return self.conv2(torch.cat([self.conv1(x), skip], dim=1))


class Decoder(nn.Module):
    def __init__(self, in_c: int = 512, n_layers: int = 5, n_blocks: int = 4, momentum: float = 0.01) -> None:
        super().__init__()
        layers, c = [], in_c
        for _ in range(n_layers):
            out_c = c // 2
            layers.append(ResDecoderBlock(c, out_c, n_blocks, momentum))
            c = out_c
        self.layers = nn.ModuleList(layers)

    def forward(self, x: torch.Tensor, skips: list[torch.Tensor]) -> torch.Tensor:
        for layer, skip in zip(self.layers, reversed(skips)):
            x = layer(x, skip)
        return x


class DeepUnet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = Encoder(1, 5, 4, momentum=0.01)
        self.intermediate = Intermediate(256, 512, 4, 4, momentum=0.01)
        self.decoder = Decoder(512, 5, 4, momentum=0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, skips = self.encoder(x)
        return self.decoder(self.intermediate(x), skips)


class BiGRU(nn.Module):
    def __init__(self, input_features: int, hidden_features: int, num_layers: int) -> None:
        super().__init__()
        self.gru = nn.GRU(input_features, hidden_features, num_layers=num_layers, batch_first=True, bidirectional=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.gru(x)[0]


class E2E(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.unet = DeepUnet()
        self.cnn = nn.Conv2d(16, 3, kernel_size=3, padding=1)
        self.fc = nn.Sequential(BiGRU(3 * 128, 256, 1), nn.Linear(512, RMVPE_BINS), nn.Sigmoid())

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        x = self.cnn(self.unet(mel.transpose(1, 2).unsqueeze(1)))
        return self.fc(x.transpose(1, 2).flatten(2, 3))


class RMVPEExtractor(nn.Module):
    def __init__(self, ckpt_path: str | Path, threshold: float = 0.03) -> None:
        super().__init__()
        self.threshold = threshold
        self.model = E2E()
        sd = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
        if isinstance(sd, dict) and "model" in sd:
            sd = sd["model"]
        self.model.load_state_dict(sd, strict=True)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.register_buffer("mel_basis", _rmvpe_mel_filterbank(), persistent=False)
        self.register_buffer("hann_window", torch.hann_window(RMVPE_FFT).float(), persistent=False)
        self.register_buffer("cents_mapping", 20.0 * torch.arange(RMVPE_BINS, dtype=torch.float32) + RMVPE_CENTS_OFFSET, persistent=False)

    @torch.no_grad()
    def forward(self, wav_16k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        single = wav_16k.ndim == 1
        if single:
            wav_16k = wav_16k.unsqueeze(0)
        x = wav_16k.float()
        half = RMVPE_FFT // 2
        if x.shape[-1] <= half:
            x = F.pad(x, (0, half + 1 - x.shape[-1]))
        x = F.pad(x.unsqueeze(1), (half, half), mode="reflect").squeeze(1)
        spec = torch.stft(x, RMVPE_FFT, hop_length=RMVPE_HOP, win_length=RMVPE_FFT, window=self.hann_window, center=False, return_complex=True)
        mag = torch.sqrt(torch.view_as_real(spec).pow(2).sum(-1) + 1e-12)
        mel = torch.matmul(self.mel_basis, mag).clamp_min(1e-5).log()
        n_frames = mel.shape[2]
        pad_t = (32 - (n_frames % 32)) % 32
        if pad_t > 0:
            mel = F.pad(mel, (0, pad_t))

        sal = self.model(mel)[:, :n_frames, :]
        p_max, center = sal.max(dim=-1)
        offsets = torch.arange(-4, 5, device=sal.device, dtype=torch.long)
        idx = (center.unsqueeze(-1) + offsets).clamp(0, RMVPE_BINS - 1)
        in_bounds = (center.unsqueeze(-1) + offsets >= 0) & (center.unsqueeze(-1) + offsets < RMVPE_BINS)
        weights = torch.gather(sal, dim=-1, index=idx) * in_bounds.to(sal.dtype)
        avg_cents = (weights * self.cents_mapping[idx]).sum(dim=-1) / weights.sum(dim=-1).clamp_min(1e-12)
        f0 = torch.where(p_max > self.threshold, 10.0 * torch.pow(2.0, avg_cents / 1200.0), torch.zeros_like(p_max))
        return (f0.squeeze(0), p_max.squeeze(0)) if single else (f0, p_max)


def align_f0_vuv_to_mel(
    f0_100: torch.Tensor,
    vuv_100: torch.Tensor,
    target_frames: int,
    valid_mel_frames: torch.Tensor | None = None,
    *,
    centered: bool = True,
    offset: float = 0.0,
    mode: str = "loglin",
) -> tuple[torch.Tensor, torch.Tensor]:
    if mode not in ("loglin", "nearest"):
        raise ValueError(f"Unsupported F0 alignment mode={mode!r}; expected 'loglin' or 'nearest'")
    single = f0_100.ndim == 1
    if single:
        f0_100 = f0_100.unsqueeze(0)
        vuv_100 = vuv_100.unsqueeze(0)

    if centered:
        max_f0_idx = max(0, f0_100.shape[-1] - 1)
        pos = ((torch.arange(target_frames, device=f0_100.device, dtype=torch.float32) + float(offset)) * (512 * 100 / 44_100)).clamp(
            0.0, float(max_f0_idx)
        )
        i0 = pos.floor().long()
        i1 = pos.ceil().long().clamp(max=max_f0_idx)
        frac = pos - i0.float()
        vuv_86 = torch.lerp(vuv_100[:, i0].float(), vuv_100[:, i1].float(), frac)
        near = f0_100[:, pos.round().long().clamp(max=max_f0_idx)].float()
        if mode == "loglin":
            f0_a = f0_100[:, i0].float()
            f0_b = f0_100[:, i1].float()
            both_v = (f0_a > 30.0) & (f0_b > 30.0)
            lin = torch.pow(
                2.0,
                torch.lerp(torch.log2(f0_a.clamp_min(30.0)), torch.log2(f0_b.clamp_min(30.0)), frac),
            )
            f0_86 = torch.where(both_v, lin, near)
        else:
            f0_86 = near
        if valid_mel_frames is not None:
            mask = torch.arange(target_frames, device=f0_100.device)[None] < valid_mel_frames[:, None]
            f0_86 = f0_86.masked_fill(~mask, 0.0)
            vuv_86 = vuv_86.masked_fill(~mask, 0.0)
    else:
        vuv_86 = F.interpolate(vuv_100.unsqueeze(1).float(), size=target_frames, mode="linear", align_corners=False).squeeze(1)
        f0_86 = F.interpolate(f0_100.unsqueeze(1).float(), size=target_frames, mode="nearest").squeeze(1)

    voiced = f0_86 > 30.0
    if not centered:
        voiced &= vuv_86 >= 0.35
    f0_86 = torch.where(voiced, f0_86, torch.zeros_like(f0_86))
    return (f0_86.squeeze(0), vuv_86.squeeze(0)) if single else (f0_86, vuv_86)


def encode_f0_features(f0_86: torch.Tensor, vuv_86: torch.Tensor, harmonics: int = 8) -> torch.Tensor:
    voiced = (f0_86 > 30.0).to(torch.float32)
    log_f0 = torch.log2(f0_86.clamp_min(30.0) / 220.0) * voiced
    freqs = (2.0 ** torch.arange(harmonics, device=f0_86.device, dtype=torch.float32)).view(1, 1, harmonics)
    phases = math.pi * log_f0.unsqueeze(-1) * freqs
    return torch.cat(
        [
            voiced.unsqueeze(-1),
            vuv_86.clamp(0.0, 1.0).unsqueeze(-1),
            log_f0.unsqueeze(-1),
            torch.sin(phases) * voiced.unsqueeze(-1),
            torch.cos(phases) * voiced.unsqueeze(-1),
        ],
        dim=-1,
    )


def apply_f0_dropout(
    f0_86: torch.Tensor,
    vuv_86: torch.Tensor,
    prob: float,
    min_span: int = 3,
    max_span: int = 10,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mask 1-2 short spans (3..10 frames) in `f0_86`/`vuv_86` to simulate tracker dropouts."""
    if prob <= 0.0 or f0_86.shape[-1] < min_span:
        return f0_86.clone(), vuv_86.clone()
    f0_out = f0_86.clone()
    vuv_out = vuv_86.clone()
    B, T = f0_out.shape
    hi_span = max(min_span, min(max_span, T))
    for row in range(B):
        if float(torch.rand((), device=f0_out.device).item()) >= prob:
            continue
        n_spans = 2 if (T >= 2 * hi_span and float(torch.rand((), device=f0_out.device).item()) < 0.5) else 1
        for _ in range(n_spans):
            span = int(torch.randint(min_span, hi_span + 1, (1,), device=f0_out.device).item())
            s0 = int(torch.randint(0, max(1, T - span + 1), (1,), device=f0_out.device).item())
            f0_out[row, s0 : s0 + span] = 0.0
            vuv_out[row, s0 : s0 + span] = 0.0
    return f0_out, vuv_out
