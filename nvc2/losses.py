"""Energy-balanced Rectified Flow loss and symmetric physical-dB spectral losses."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from .mel import BigVGANMelExtractor


def energy_balanced_flow_loss(
    v_pred: torch.Tensor,
    u_tgt: torch.Tensor,
    mel_mask: torch.Tensor,
    mel_centers_hz: torch.Tensor,
    w_mse: float = 0.25,
    hf_lambda: float = 0.0,
    t: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute time-frequency balanced flow matching loss + unweighted valid L1."""
    mask_f = mel_mask.unsqueeze(1).to(torch.float32)  # [B, 1, T]
    diff = v_pred.float() - u_tgt.float()
    denom_plain = (mask_f.sum() * v_pred.shape[1]).clamp_min(1.0)
    raw_l1 = (diff.abs() * mask_f).sum() / denom_plain

    freq_ramp = ((mel_centers_hz.float().to(v_pred.device) - 3000.0) / 9000.0).clamp(0.0, 1.0).view(1, -1, 1)
    t_scale = t.float().view(-1, 1, 1) if t is not None else 1.0
    weight = (1.0 + hf_lambda * t_scale * freq_ramp) * mask_f
    denom_w = weight.sum().clamp_min(1.0)

    l1_w = (diff.abs() * weight).sum() / denom_w
    mse_w = (diff.square() * weight).sum() / denom_w
    return l1_w + w_mse * mse_w, raw_l1


class Nvc2SpectralLoss(nn.Module):
    """Normalized log-mel spectral supervision up to 5 kHz + 4-16 kHz balance & whisper guards."""

    v2_weights = {
        "contrast": 0.30,
        "interharmonic": 0.22,
        "delta": 0.18,
        "hiss_voiced": 0.16,
        "unvoiced_hf": 0.10,
    }
    v25_weights = {
        "contrast": 0.30,
        "interharmonic": 0.22,
        "delta": 0.18,
        "hiss_voiced": 0.16,
        "unvoiced_hf": 0.10,
        "band_4_8k": 0.06,
        "whisper_low": 0.10,
    }
    v3_weights = {
        "contrast": 0.30,
        "interharmonic": 0.22,
        "delta": 0.18,
        "band_4_8k": 0.14,
        "hiss_voiced": 0.14,
        "unvoiced_hf": 0.10,
        "whisper_low": 0.10,
    }

    def __init__(self, mel_ext: BigVGANMelExtractor, v3_spectral: bool = False, spectral_mode: str | None = None) -> None:
        super().__init__()
        mode = spectral_mode if spectral_mode is not None else ("v3" if v3_spectral else "v2")
        if mode not in ("v2", "v25", "v3"):
            raise ValueError(f"Unsupported spectral_mode: {mode}")
        self.spectral_mode = mode
        self.v3_spectral = mode == "v3"
        self.weights = dict({"v2": self.v2_weights, "v25": self.v25_weights, "v3": self.v3_weights}[mode])
        cfg = mel_ext.cfg
        self.std_scalar = float(cfg.mel_std)
        self.scale = 2.0 * self.std_scalar
        self.tol_1db = math.log(10.0) / (20.0 * self.std_scalar)
        basis = F.normalize(mel_ext.mel_basis, p=1, dim=1)
        grid = torch.arange(basis.shape[1], device=basis.device, dtype=torch.float32) * (cfg.sr / cfg.n_fft)
        centers = basis @ grid

        n_low = int((centers <= 5000.0).sum())
        end_bin = int((basis[:n_low].sum(0) > 0).nonzero()[-1].item()) + 1
        self.register_buffer("basis_low", basis[:n_low, :end_bin].contiguous(), persistent=False)
        self.register_buffer("grid_low", grid[:end_bin], persistent=False)
        self.register_buffer("centers_low", centers[:n_low, None], persistent=False)

        lo_6 = int((centers < 6000.0).sum())
        lo_4 = int((centers < 4000.0).sum())
        lo_8 = int((centers < 8000.0).sum())
        lo_100 = int((centers < 100.0).sum())
        hi_900 = int((centers <= 900.0).sum())
        self.band_4_8 = slice(lo_4, lo_8)
        self.band_6_16 = slice(lo_6, int(len(centers)))
        self.band_8_16 = slice(lo_8, int(len(centers)))
        self.band_low_unv = slice(lo_100, hi_900)
        assert self.band_6_16.stop > self.band_6_16.start, f"Empty band_6_16 slice: {self.band_6_16}"
        self.register_buffer("mel_mean", mel_ext.mel_mean.detach().clone(), persistent=False)
        self.register_buffer("mel_std", mel_ext.mel_std.detach().clone(), persistent=False)

    def _band_norm(self, x_norm: torch.Tensor) -> torch.Tensor:
        return torch.logsumexp(x_norm * self.scale, dim=1) / self.scale

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        mel_target: torch.Tensor,
        t: torch.Tensor,
        mask: torch.Tensor,
        f0: torch.Tensor,
        salience: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        # Use physical log-mel threshold to separate active voice from silence while computing losses in normalized units
        raw_tgt = mel_target.float() * self.mel_std + self.mel_mean
        err_norm = (1.0 - t.float()[:, None, None]) * (pred.float() - target.float())

        active = mask & (raw_tgt.amax(dim=1) > -10.5)
        voiced_w = active.float() * (f0 > 65.0).float() * ((salience - 0.05) / 0.4).clamp(0.0, 1.0)
        unvoiced_w = active.float() * (1.0 - voiced_w)
        pitch = f0[:, None].clamp_min(1.0)
        phase = self.basis_low @ torch.cos((2.0 * torch.pi * self.grid_low[:, None]) / pitch)
        resolved = voiced_w[:, None] * (self.centers_low >= pitch * 0.65).float()
        peaks = resolved * phase.abs()
        gaps = resolved * (-phase).relu()

        low_err = err_norm[:, : self.basis_low.shape[0]]
        envelope = F.avg_pool1d(low_err.transpose(1, 2), 7, stride=1, padding=3, count_include_pad=False).transpose(1, 2)

        def weighted(val: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            ws = w.sum()
            return ((val * w).sum() / ws.clamp_min(1e-6)) * (ws > 1e-6).to(val.dtype)

        pair_v = torch.minimum(voiced_w[:, 1:], voiced_w[:, :-1])
        hi_slice = self.band_8_16 if self.spectral_mode == "v3" else self.band_6_16
        hi_tgt = mel_target.float()[:, hi_slice]
        diff_hi = self._band_norm(hi_tgt + err_norm[:, hi_slice]) - self._band_norm(hi_tgt)

        terms = {
            "contrast": weighted((low_err - envelope).abs(), peaks),
            "interharmonic": weighted((low_err - self.tol_1db).relu(), gaps),
            "delta": weighted(err_norm.diff(dim=-1).abs().mean(dim=1), pair_v),
            "hiss_voiced": weighted((diff_hi - self.tol_1db).relu(), voiced_w),
            "unvoiced_hf": weighted(diff_hi.abs(), unvoiced_w),
        }
        if self.spectral_mode in ("v25", "v3"):
            mid_tgt = mel_target.float()[:, self.band_4_8]
            diff_mid = self._band_norm(mid_tgt + err_norm[:, self.band_4_8]) - self._band_norm(mid_tgt)
            low_u_tgt = mel_target.float()[:, self.band_low_unv]
            diff_low_u = self._band_norm(low_u_tgt + err_norm[:, self.band_low_unv]) - self._band_norm(low_u_tgt)
            terms["band_4_8k"] = weighted(diff_mid.abs(), active.float())
            terms["whisper_low"] = weighted((diff_low_u - self.tol_1db).relu(), unvoiced_w)

        loss = sum(self.weights[k] * v for k, v in terms.items())
        return loss, {k: v.detach() for k, v in terms.items()}
