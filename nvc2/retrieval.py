"""Active-frame InstanceNorm artist feature index built strictly from non-heldout prefix."""

from __future__ import annotations

import math
from pathlib import Path

import soundfile as sf
import soxr
import torch
import torch.nn.functional as F

from .config import AudioConfig
from .content import normalize_content


@torch.no_grad()
def build_index(
    path: Path,
    encoder,
    device: torch.device,
    cfg: AudioConfig,
    heldout_tail_sec: float,
    rms_db_thr: float = -45.0,
    content_norm: str = "frame_ln",
) -> torch.Tensor:
    """Build FP16 artist feature bank in normalized content space excluding held-out tail."""
    if not math.isfinite(heldout_tail_sec) or heldout_tail_sec <= 0:
        raise ValueError("Expected a positive held-out duration")
    with sf.SoundFile(str(path)) as src:
        train_samples = len(src) - math.ceil(heldout_tail_sec * src.samplerate)
        seconds = train_samples // (6 * src.samplerate) * 6
        if seconds < 6:
            raise ValueError("Need at least six training seconds before the held-out tail")
        wav = src.read(seconds * src.samplerate, dtype="float32", always_2d=True).mean(axis=1)
        wav = soxr.resample(wav, src.samplerate, cfg.analysis_sr, quality="HQ").astype("float32")
    windows = torch.from_numpy(wav.astype("float32")).reshape(-1, 6 * cfg.analysis_sr)
    rows = []
    for batch in windows.split(8):
        wb = batch.to(device)
        h50, m50 = encoder(wb)
        h50_in, act50 = normalize_content(h50, wb, None, m50, content_norm=content_norm, rms_db_thr=rms_db_thr)
        if bool(act50.any()):
            rows.append(h50_in[act50].half().cpu())
    return torch.cat(rows, dim=0)


class ArtistIndex:
    """Top-8 inverse-distance cosine retrieval strictly on active frames."""

    def __init__(self, features: torch.Tensor, dim: int, device: torch.device) -> None:
        if features.ndim != 2 or features.shape[1] != dim or len(features) < 8:
            raise ValueError("Invalid artist index dimensions")
        if not features.is_floating_point() or not torch.isfinite(features).all():
            raise ValueError("Expected finite artist features")
        dtype = torch.float16 if device.type == "cuda" else torch.float32
        self.values = features.to(device=device, dtype=dtype)
        self.keys = F.normalize(self.values.float(), dim=1).to(dtype).T.contiguous()

    def mix(self, features: torch.Tensor, rate: float, act_mask: torch.Tensor | None = None) -> torch.Tensor:
        if not 0.0 <= rate <= 1.0:
            raise ValueError("Retrieval rate must be in [0, 1]")
        if rate == 0.0:
            return features
        flat_feat = features.flatten(0, 1)
        chunks = []
        for batch in flat_feat.split(256):
            scores = F.normalize(batch.float(), dim=1).to(self.keys.dtype) @ self.keys
            sim, ids = scores.topk(8, dim=1)
            weight = (1.0001 - sim.float()).clamp_min(1e-4).pow(-2)
            weight = weight / weight.sum(dim=1, keepdim=True)
            chunks.append((self.values[ids].float() * weight.unsqueeze(-1)).sum(dim=1))
        retrieved = torch.cat(chunks, dim=0).reshape_as(features)
        mixed = torch.lerp(features, retrieved.to(features.dtype), rate)
        if act_mask is not None:
            return torch.where(act_mask.unsqueeze(-1), mixed, features)
        return mixed
