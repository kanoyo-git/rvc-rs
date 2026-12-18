"""44.1 kHz BigVGAN-v2 mel extractor, speaker-free harmonic comb, and 86.13 Hz log-RMS."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from librosa.filters import mel as librosa_mel_fn

from .config import AudioConfig

# log(10**(-42/20)): below -42 dB raw RMS we skip jitter so pauses keep exact level grounding
_QUIET_LOG_RMS_THR = -42.0 * math.log(10.0) / 20.0


class BigVGANMelExtractor(nn.Module):
    """Exact PyTorch replica of BigVGAN-v2 44.1 kHz 128-mel with per-channel stats."""

    def __init__(self, cfg: AudioConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or AudioConfig()
        mel_basis = librosa_mel_fn(
            sr=self.cfg.sr,
            n_fft=self.cfg.n_fft,
            n_mels=self.cfg.n_mels,
            fmin=self.cfg.fmin,
            fmax=self.cfg.fmax,
        )
        basis_t = torch.from_numpy(mel_basis).float()
        self.register_buffer("mel_basis", basis_t, persistent=False)
        self.register_buffer("hann_window", torch.hann_window(self.cfg.win_size).float(), persistent=False)

        norm_b = F.normalize(basis_t, p=1, dim=1)
        grid = torch.arange(basis_t.shape[1], dtype=torch.float32) * (self.cfg.sr / self.cfg.n_fft)
        self.register_buffer("mel_centers_hz", norm_b @ grid, persistent=False)

        if len(self.cfg.mel_mean_128) == self.cfg.n_mels and len(self.cfg.mel_std_128) == self.cfg.n_mels:
            m_mean = torch.tensor(self.cfg.mel_mean_128, dtype=torch.float32).view(1, self.cfg.n_mels, 1)
            m_std = torch.tensor(self.cfg.mel_std_128, dtype=torch.float32).clamp_min(1.0).view(1, self.cfg.n_mels, 1)
        else:
            m_mean = torch.full((1, self.cfg.n_mels, 1), float(self.cfg.mel_mean), dtype=torch.float32)
            m_std = torch.full((1, self.cfg.n_mels, 1), max(1.0, float(self.cfg.mel_std)), dtype=torch.float32)
        self.register_buffer("mel_mean", m_mean, persistent=False)
        self.register_buffer("mel_std", m_std, persistent=False)

    def forward(self, wav_44: torch.Tensor) -> torch.Tensor:
        """Return raw natural log-mel [B, n_mels, T] without normalization."""
        single = wav_44.ndim == 1
        if single:
            wav_44 = wav_44.unsqueeze(0)
        wav = wav_44.float()
        pad_l = (self.cfg.n_fft - self.cfg.hop_size) // 2
        pad_r = (self.cfg.n_fft - self.cfg.hop_size + 1) // 2
        if wav.shape[-1] <= max(pad_l, pad_r):
            wav = F.pad(wav, (0, max(pad_l, pad_r) + 1 - wav.shape[-1]))
        y = F.pad(wav.unsqueeze(1), (pad_l, pad_r), mode="reflect").squeeze(1)
        spec = torch.stft(
            y,
            self.cfg.n_fft,
            hop_length=self.cfg.hop_size,
            win_length=self.cfg.win_size,
            window=self.hann_window,
            center=False,
            pad_mode="reflect",
            normalized=False,
            onesided=True,
            return_complex=True,
        )
        mag = spec.abs()
        mel = torch.matmul(self.mel_basis, mag)
        log_mel = torch.log(torch.clamp(mel, min=1e-5))
        return log_mel.squeeze(0) if single else log_mel

    def normalize(self, log_mel: torch.Tensor) -> torch.Tensor:
        if log_mel.ndim == 2:
            return (log_mel - self.mel_mean[0]) / self.mel_std[0]
        return (log_mel - self.mel_mean) / self.mel_std

    def denormalize(self, norm_mel: torch.Tensor) -> torch.Tensor:
        if norm_mel.ndim == 2:
            return norm_mel * self.mel_std[0] + self.mel_mean[0]
        return norm_mel * self.mel_std + self.mel_mean


def build_harmonic_mel_comb(
    f0_86: torch.Tensor,
    vuv_86: torch.Tensor,
    mel_ext: BigVGANMelExtractor,
) -> torch.Tensor:
    """Deterministic speaker-free [B, 128, T] harmonic comb in [0, 1] projected into mel bands."""
    single = f0_86.ndim == 1
    if single:
        f0_86 = f0_86.unsqueeze(0)
        vuv_86 = vuv_86.unsqueeze(0)

    cfg = mel_ext.cfg
    df = cfg.sr / cfg.n_fft
    n_bins = int(12_000.0 / df) + 1
    grid = (torch.arange(n_bins, device=f0_86.device, dtype=torch.float32) * df).view(1, n_bins, 1)

    pitch = f0_86.float().clamp_min(40.0).unsqueeze(1)
    k = (grid / pitch).round().clamp_min(1.0)
    offset = grid - k * pitch
    width = 18.0 + 0.005 * grid
    comb = torch.exp(-0.5 * (offset / width).square()) * k.pow(-0.75) * (grid >= 0.5 * pitch).float()

    basis = mel_ext.mel_basis[:, :n_bins]
    mel_comb = torch.einsum("mn,bnt->bmt", basis, comb)
    log_norm = (torch.log(mel_comb.clamp_min(1e-6)).clamp(-12.0, 0.0) + 12.0) / 12.0

    voiced = ((vuv_86.float() - 0.05) / 0.4).clamp(0.0, 1.0) * (f0_86 > 40.0).float()
    out = log_norm * voiced.unsqueeze(1)
    return out.squeeze(0) if single else out


def extract_log_rms_86hz(
    wav_44: torch.Tensor,
    cfg: AudioConfig | None = None,
    gain_jitter_db: float = 0.0,
) -> torch.Tensor:
    """Extract smooth log-RMS aligned to 86.13 Hz mel grid, guarding quiet pauses from jitter."""
    cfg = cfg or AudioConfig()
    single = wav_44.ndim == 1
    if single:
        wav_44 = wav_44.unsqueeze(0)
    wav = wav_44.float()
    pad = (cfg.win_size - cfg.hop_size) // 2
    if wav.shape[-1] <= pad:
        wav = F.pad(wav, (0, pad + 1 - wav.shape[-1]))
    y = F.pad(wav.unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)
    frames = y.unfold(dimension=-1, size=cfg.win_size, step=cfg.hop_size)
    rms = torch.sqrt(frames.square().mean(dim=-1) + 1e-10)
    log_rms = torch.log(rms)

    if gain_jitter_db > 0.0:
        B = wav.shape[0]
        shift_db = torch.empty((B, 1), device=wav.device).uniform_(-gain_jitter_db, gain_jitter_db)
        shift_log = shift_db * (math.log(10.0) / 20.0)
        active = log_rms >= _QUIET_LOG_RMS_THR
        log_rms = torch.where(active, log_rms + shift_log, log_rms)

    rms_norm = (log_rms.clamp(-10.0, 0.0) + 5.0) / 2.5
    return rms_norm.squeeze(0) if single else rms_norm


MelExtractor = BigVGANMelExtractor
