"""ContentVec L7 early-exit extractor, active-frame normalization, and grid alignment."""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import HubertModel


class MaskedHubertExtractor(nn.Module):
    """Frozen content extractor supporting safe early exit for post-LN encoders."""

    def __init__(
        self,
        model_dir: str | Path,
        layer: int = 7,
        do_normalize: bool | None = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.model_dir = Path(model_dir)
        self.layer = int(layer)
        self.dtype = dtype

        if do_normalize is None:
            pre = self.model_dir / "preprocessor_config.json"
            if pre.is_file():
                do_normalize = bool(json.loads(pre.read_text(encoding="utf-8")).get("do_normalize", False))
            else:
                do_normalize = False
        self.do_normalize = bool(do_normalize)

        self.hubert = HubertModel.from_pretrained(str(self.model_dir), local_files_only=True)
        n_total = len(self.hubert.encoder.layers)
        if not bool(getattr(self.hubert.config, "do_stable_layer_norm", False)) and 1 <= self.layer < n_total:
            self.hubert.encoder.layers = nn.ModuleList(list(self.hubert.encoder.layers)[: self.layer])
            self._truncated = True
        else:
            self._truncated = False

        self.hubert.eval()
        for p in self.hubert.parameters():
            p.requires_grad_(False)
        self.hubert.to(dtype=dtype)

    def _masked_wave_norm(self, wav_16k: torch.Tensor, valid_samples: torch.Tensor) -> torch.Tensor:
        B, N = wav_16k.shape
        idx = torch.arange(N, device=wav_16k.device).unsqueeze(0)
        sample_mask = idx < valid_samples.unsqueeze(1)
        x = wav_16k.float() * sample_mask.float()
        if not self.do_normalize:
            return x
        denom = valid_samples.clamp_min(1).float().unsqueeze(1)
        mean = x.sum(dim=1, keepdim=True) / denom
        var = ((x - mean) * sample_mask.float()).square().sum(dim=1, keepdim=True) / denom
        normed = (x - mean) * torch.rsqrt(var + 1e-5)
        return torch.where(sample_mask, normed, torch.zeros_like(normed))

    @torch.no_grad()
    def forward(
        self,
        wav_16k: torch.Tensor,
        valid_samples_16k: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, N = wav_16k.shape
        dev = wav_16k.device
        all_full = valid_samples_16k is None
        if valid_samples_16k is None:
            valid_samples_16k = torch.full((B,), N, device=dev, dtype=torch.long).clamp(min=400, max=N)
        else:
            valid_samples_16k = valid_samples_16k.to(device=dev, dtype=torch.long).clamp(min=400, max=N)
            all_full = bool((valid_samples_16k == N).all().item())

        x_norm = self._masked_wave_norm(wav_16k, valid_samples_16k)
        if all_full:
            out = self.hubert(x_norm.to(self.dtype), output_hidden_states=not self._truncated)
            out_h = (out.last_hidden_state if self._truncated else out.hidden_states[self.layer]).float()
            feat_mask = torch.ones((B, out_h.shape[1]), device=dev, dtype=torch.bool)
            return out_h, feat_mask

        hub = self.hubert
        x = x_norm.unsqueeze(1).to(self.dtype)
        cur_len = valid_samples_16k
        for layer in hub.feature_extractor.conv_layers:
            k, s = layer.conv.kernel_size[0], layer.conv.stride[0]
            x = layer.conv(x)
            cur_len = torch.div(cur_len - k, s, rounding_mode="floor") + 1
            m = (torch.arange(x.shape[-1], device=dev).unsqueeze(0) < cur_len.unsqueeze(1)).unsqueeze(1)
            x.masked_fill_(~m, 0.0)
            ln = getattr(layer, "layer_norm", None)
            if isinstance(ln, nn.GroupNorm):
                denom = cur_len.clamp_min(1).float().view(B, 1, 1)
                mu = x.sum(dim=-1, keepdim=True, dtype=torch.float32) / denom
                ex2 = x.square().sum(dim=-1, keepdim=True, dtype=torch.float32) / denom
                inv_std = torch.rsqrt((ex2 - mu.square()).clamp_min(0.0) + ln.eps)
                w = ln.weight.float().view(1, -1, 1) if ln.weight is not None else 1.0
                b = ln.bias.float().view(1, -1, 1) if ln.bias is not None else 0.0
                scale = (inv_std * w).to(x.dtype)
                shift = (b - mu * inv_std * w).to(x.dtype)
                x = x * scale + shift
                x.masked_fill_(~m, 0.0)
            elif isinstance(ln, nn.LayerNorm):
                x = ln(x.transpose(-2, -1)).transpose(-2, -1)
                x.masked_fill_(~m, 0.0)
            x = layer.activation(x)

        feat_mask = torch.arange(x.shape[-1], device=dev).unsqueeze(0) < cur_len.unsqueeze(1)
        hs = hub.feature_projection(x.transpose(1, 2))
        hs.masked_fill_(~feat_mask.unsqueeze(-1), 0.0)
        if self._truncated:
            enc_out = hub.encoder(hs, attention_mask=feat_mask)
            out_h = enc_out.last_hidden_state.float()
        else:
            captured: dict[str, torch.Tensor] = {}

            def _hook(_mod, _inp, out):
                captured["h"] = out[0] if isinstance(out, tuple) else out

            handle = hub.encoder.layers[self.layer - 1].register_forward_hook(_hook) if self.layer >= 1 else None
            try:
                enc_out = hub.encoder(hs, attention_mask=feat_mask, output_hidden_states=True)
            finally:
                if handle is not None:
                    handle.remove()
            if enc_out.hidden_states is not None:
                out_h = enc_out.hidden_states[self.layer].float()
            elif "h" in captured:
                out_h = captured["h"].float()
            else:
                out_h = enc_out.last_hidden_state.float()
        out_h.masked_fill_(~feat_mask.unsqueeze(-1), 0.0)
        return out_h, feat_mask


def _compute_active_mask(
    wav_16k: torch.Tensor,
    valid_samples_16k: torch.Tensor | None,
    m50: torch.Tensor,
    rms_db_thr: float = -45.0,
) -> torch.Tensor:
    B, T50 = m50.shape
    device = m50.device
    padded = F.pad(wav_16k.float(), (0, 400 - wav_16k.shape[1])) if wav_16k.shape[1] < 400 else wav_16k.float()
    if valid_samples_16k is not None:
        s_idx = torch.arange(padded.shape[1], device=device).unsqueeze(0)
        padded = padded * (s_idx < valid_samples_16k.unsqueeze(1)).float()

    frames = padded.unfold(dimension=1, size=400, step=320)
    t_avail = min(T50, frames.shape[1])
    seg = frames[:, :t_avail]
    # 160-4000 Hz voice-band energy (40 Hz/bin -> bins 4..100 inclusive) with RMS-normalized Hann
    # window so DC and 60 Hz 808 sub-bass bleed do not falsely open the active content gate.
    hann = torch.hann_window(400, periodic=True, device=device, dtype=torch.float32)
    w_norm = hann * torch.rsqrt(hann.square().mean())
    spec = torch.fft.rfft(seg * w_norm, dim=-1)
    bp = spec[..., 4:101]
    mean_sq = (2.0 / (400.0 * 400.0)) * (bp.real.square() + bp.imag.square()).sum(dim=-1)
    thr_sq = 10.0 ** (rms_db_thr / 10.0)

    act_mask = torch.zeros_like(m50)
    act_mask[:, :t_avail] = m50[:, :t_avail] & (mean_sq > thr_sq)
    return act_mask & (act_mask.sum(dim=1, keepdim=True) >= 5)


@torch.no_grad()
def active_instance_norm(
    h50: torch.Tensor,
    wav_16k: torch.Tensor,
    valid_samples_16k: torch.Tensor | None,
    m50: torch.Tensor,
    rms_db_thr: float = -45.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-utterance channel InstanceNorm strictly over >rms_db_thr active frames; zero silent frames."""
    B, T50, D = h50.shape
    act_mask = _compute_active_mask(wav_16k, valid_samples_16k, m50, rms_db_thr=rms_db_thr)
    out = torch.zeros((B, T50, D), device=h50.device, dtype=torch.float32)
    for b in range(B):
        m_b = act_mask[b]
        if not bool(m_b.any()):
            continue
        vals = h50[b, m_b].float()
        mu = vals.mean(dim=0, keepdim=True)
        std = vals.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-3)
        out[b, m_b] = (vals - mu) / std
    return out, act_mask


@torch.no_grad()
def active_frame_norm(
    h50: torch.Tensor,
    wav_16k: torch.Tensor,
    valid_samples_16k: torch.Tensor | None,
    m50: torch.Tensor,
    rms_db_thr: float = -45.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Chunk-invariant frame-wise LayerNorm strictly over >rms_db_thr active frames; zero silent frames."""
    act_mask = _compute_active_mask(wav_16k, valid_samples_16k, m50, rms_db_thr=rms_db_thr)
    normed = F.layer_norm(h50.float(), (h50.shape[-1],))
    out = torch.where(act_mask.unsqueeze(-1), normed, torch.zeros_like(normed))
    return out, act_mask


@torch.no_grad()
def normalize_content(
    h50: torch.Tensor,
    wav_16k: torch.Tensor,
    valid_samples_16k: torch.Tensor | None,
    m50: torch.Tensor,
    content_norm: str = "frame_ln",
    rms_db_thr: float = -45.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    if content_norm == "frame_ln":
        return active_frame_norm(h50, wav_16k, valid_samples_16k, m50, rms_db_thr=rms_db_thr)
    if content_norm == "active_in":
        return active_instance_norm(h50, wav_16k, valid_samples_16k, m50, rms_db_thr=rms_db_thr)
    if content_norm == "none":
        return h50.float(), m50
    raise ValueError(f"Unknown content_norm={content_norm!r}; expected 'frame_ln', 'active_in', or 'none'")


def _interpolate_frames(features: torch.Tensor, size: int) -> torch.Tensor:
    if features.is_cuda and features.requires_grad and torch.are_deterministic_algorithms_enabled():
        basis = torch.eye(features.shape[1], device=features.device, dtype=features.dtype)
        weights = F.interpolate(basis[None], size=size, mode="linear", align_corners=False)
        return weights.transpose(1, 2) @ features
    return F.interpolate(features.transpose(1, 2), size=size, mode="linear", align_corners=False).transpose(1, 2)


def resample_content_to_mel(
    feat_50: torch.Tensor,
    feat_mask_50: torch.Tensor,
    target_mel_frames: int,
    valid_mel_frames: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Align valid 50 Hz features onto target 86.13 Hz mel frames."""
    B, T50, D = feat_50.shape
    dev = feat_50.device
    if valid_mel_frames is None:
        return _interpolate_frames(feat_50, target_mel_frames), torch.ones((B, target_mel_frames), device=dev, dtype=torch.bool)

    valid_50 = feat_mask_50.sum(dim=1).long().clamp(min=1, max=T50)
    vm = valid_mel_frames.to(device=dev, dtype=torch.long).clamp(min=1, max=target_mel_frames)
    t_idx = torch.arange(target_mel_frames, device=dev, dtype=torch.float32).unsqueeze(0)
    mask = t_idx < vm.unsqueeze(1)
    src_pos = ((t_idx + 0.5) * (valid_50.float().unsqueeze(1) / vm.float().unsqueeze(1)) - 0.5).clamp(min=0.0)
    src_pos = torch.minimum(src_pos, (valid_50 - 1).float().unsqueeze(1))
    i0 = src_pos.floor().long()
    i1 = torch.minimum(i0 + 1, (valid_50 - 1).unsqueeze(1))
    w1 = (src_pos - i0.float()).to(feat_50.dtype).unsqueeze(-1)
    b_idx = torch.arange(B, device=dev).unsqueeze(1)
    out = (feat_50[b_idx, i0] * (1.0 - w1) + feat_50[b_idx, i1] * w1) * mask.unsqueeze(-1).to(feat_50.dtype)
    return out, mask
