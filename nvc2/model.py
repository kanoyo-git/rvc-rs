"""NVC v2 Conditional Flow Matching DiT with harmonic comb conditioning and native CFG."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as ckpt_util

from .bottleneck import RMSNorm
from .config import ModelConfig


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, base: float = 10_000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq)
        return torch.cos(freqs).to(dtype), torch.sin(freqs).to(dtype)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., ::2], x[..., 1::2]
    c = cos.unsqueeze(0).unsqueeze(0)
    s = sin.unsqueeze(0).unsqueeze(0)
    return torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1).flatten(-2)


class ConvNeXt1DBlock(nn.Module):
    def __init__(self, dim: int, kernel_size: int = 7, mult: int = 2) -> None:
        super().__init__()
        self.dwconv = nn.Conv1d(dim, dim, kernel_size=kernel_size, padding=kernel_size // 2, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, dim * mult)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(dim * mult, dim)
        self.gamma = nn.Parameter(1e-2 * torch.ones(dim))

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        res = x
        h = x.transpose(1, 2)
        if mask is not None:
            h = h * mask.unsqueeze(1).to(h.dtype)
        h = self.dwconv(h).transpose(1, 2)
        h = self.pwconv2(self.act(self.pwconv1(self.norm(h)))) * self.gamma
        out = res + h
        return out * mask.unsqueeze(-1).to(out.dtype) if mask is not None else out


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.w_gate_up = nn.Linear(dim, hidden_dim * 2, bias=False)
        self.w_down = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(F.silu(gate) * up)


class DiTBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        ffn_hidden: int,
        adaln_bottleneck: int,
        use_skip: bool = False,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.skip_proj = nn.Linear(dim * 2, dim) if use_skip else None
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.attn_out = nn.Linear(dim, dim, bias=False)

        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.mlp = SwiGLU(dim, ffn_hidden)

        self.adaln = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim, adaln_bottleneck),
            nn.SiLU(),
            nn.Linear(adaln_bottleneck, dim * 6),
        )
        nn.init.zeros_(self.adaln[-1].weight)
        nn.init.zeros_(self.adaln[-1].bias)

    def forward(
        self,
        x: torch.Tensor,
        cond_g: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_bias: torch.Tensor | None = None,
        skip: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.skip_proj is not None and skip is not None:
            x = self.skip_proj(torch.cat([x, skip], dim=-1))

        s_msa, b_msa, g_msa, s_mlp, b_mlp, g_mlp = self.adaln(cond_g).unsqueeze(1).chunk(6, dim=-1)
        h = self.norm1(x) * (1.0 + s_msa) + b_msa
        B, T, C = h.shape
        qkv = self.qkv(h).view(B, T, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q = apply_rope(self.q_norm(qkv[0]), cos, sin)
        k = apply_rope(self.k_norm(qkv[1]), cos, sin)
        attn = F.scaled_dot_product_attention(q, k, qkv[2], attn_mask=attn_bias)
        x = x + g_msa * self.attn_out(attn.transpose(1, 2).contiguous().view(B, T, C))
        return x + g_mlp * self.mlp(self.norm2(x) * (1.0 + s_mlp) + b_mlp)


class TimestepEmbedder(nn.Module):
    def __init__(self, dim: int, freq_dim: int = 256) -> None:
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.freq_dim // 2
        freqs = torch.exp(-math.log(10_000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
        return self.mlp(torch.cat([torch.cos(args), torch.sin(args)], dim=-1))


class Nvc2Cfm(nn.Module):
    """36.6M RoPE UViT-DiT flow model with harmonic comb conditioning and native null-speaker CFG."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        D = cfg.model_dim

        self.f0_proj = nn.Linear(3 + 2 * cfg.f0_harmonics, cfg.f0_embed_dim)
        self.rms_proj = nn.Linear(1, cfg.rms_embed_dim)
        self.cond_in = nn.Linear(cfg.content_dim + cfg.f0_embed_dim + cfg.rms_embed_dim, D)
        self.cond_blocks = nn.ModuleList(
            ConvNeXt1DBlock(D, kernel_size=cfg.convnext_kernel, mult=cfg.convnext_mult)
            for _ in range(cfg.convnext_layers)
        )

        self.t_embed = TimestepEmbedder(D)
        # Index cfg.num_speakers is reserved as the null speaker token for single-model native CFG
        self.spk_emb = nn.Embedding(cfg.num_speakers + 1, D)
        nn.init.normal_(self.spk_emb.weight, std=0.1)
        self.spk_proj = nn.Sequential(RMSNorm(D), nn.Linear(D, D))
        if cfg.use_cond_film:
            self.cond_spk_film = nn.Sequential(nn.SiLU(), nn.Linear(D, D * 2))
            nn.init.zeros_(self.cond_spk_film[-1].weight)
            nn.init.zeros_(self.cond_spk_film[-1].bias)
        else:
            self.cond_spk_film = None

        x_in_mel = cfg.n_mels * 2 if cfg.use_harm_comb else cfg.n_mels
        self.in_proj = nn.Linear(x_in_mel + D, D)
        self.rope = RotaryEmbedding(D // cfg.num_heads)
        self.blocks = nn.ModuleList(
            DiTBlock(
                D,
                num_heads=cfg.num_heads,
                ffn_hidden=cfg.ffn_hidden,
                adaln_bottleneck=cfg.adaln_bottleneck,
                use_skip=(i >= cfg.dit_layers // 2),
            )
            for i in range(cfg.dit_layers)
        )
        self.final_norm = nn.LayerNorm(D, elementwise_affine=False, eps=1e-6)
        self.final_adaln = nn.Sequential(
            nn.SiLU(),
            nn.Linear(D, cfg.adaln_bottleneck),
            nn.SiLU(),
            nn.Linear(cfg.adaln_bottleneck, D * 2),
        )
        nn.init.zeros_(self.final_adaln[-1].weight)
        nn.init.zeros_(self.final_adaln[-1].bias)
        self.out_proj = nn.Linear(D, cfg.n_mels)

    def encode_condition(
        self,
        content_512: torch.Tensor,
        f0_feats: torch.Tensor,
        rms_norm: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = self.cond_in(torch.cat([content_512, self.f0_proj(f0_feats), self.rms_proj(rms_norm.unsqueeze(-1))], dim=-1))
        for blk in self.cond_blocks:
            h = blk(h, mask=mask)
        return h

    def _norm_spk_vec(self, speaker: torch.Tensor) -> torch.Tensor:
        if not self.cfg.use_spk_norm:
            return speaker
        scale = math.sqrt(float(self.cfg.model_dim))
        return F.normalize(speaker.float(), dim=-1) * scale

    def forward_with_cond(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        cond: torch.Tensor,
        spk_id: torch.Tensor | None,
        harm_mel: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B = x_t.shape[0]
        if spk_id is None:
            null_idx = torch.full((B,), self.cfg.num_speakers, device=x_t.device, dtype=torch.long)
            speaker = self.spk_emb(null_idx)
        else:
            speaker = self.spk_emb(spk_id)
        speaker = self._norm_spk_vec(speaker)
        spk_h = self.spk_proj(speaker)

        cond_eff = cond
        if self.cond_spk_film is not None:
            s_c, b_c = self.cond_spk_film(spk_h).unsqueeze(1).chunk(2, dim=-1)
            cond_eff = cond * (1.0 + s_c.to(cond.dtype)) + b_c.to(cond.dtype)
            if mask is not None:
                cond_eff = cond_eff * mask.unsqueeze(-1).to(cond_eff.dtype)

        if self.cfg.use_harm_comb:
            hm = harm_mel if harm_mel is not None else torch.zeros_like(x_t)
            x_in = torch.cat([x_t.transpose(1, 2), hm.transpose(1, 2), cond_eff], dim=-1)
        else:
            x_in = torch.cat([x_t.transpose(1, 2), cond_eff], dim=-1)
        x = self.in_proj(x_in)
        _, T, _ = x.shape

        cond_g = (self.t_embed(t) + spk_h).to(x.dtype)
        cos, sin = self.rope(T, x.device, x.dtype)

        attn_bias = None
        if mask is not None:
            attn_bias = torch.zeros((B, 1, 1, T), device=x.device, dtype=x.dtype)
            attn_bias.masked_fill_(~mask.unsqueeze(1).unsqueeze(1), float("-inf"))

        use_ckpt = self.cfg.grad_checkpoint and self.training and torch.is_grad_enabled()
        skips: list[torch.Tensor] = []
        half = len(self.blocks) // 2
        for i, blk in enumerate(self.blocks):
            skip_t = None if i < half else skips[len(self.blocks) - 1 - i]
            if use_ckpt:
                x = ckpt_util.checkpoint(
                    lambda inp, cg, c, s, ab, sk, _b=blk: _b(inp, cg, c, s, attn_bias=ab, skip=sk),
                    x, cond_g, cos, sin, attn_bias, skip_t,
                    use_reentrant=False,
                )
            else:
                x = blk(x, cond_g, cos, sin, attn_bias=attn_bias, skip=skip_t)
            if i < half:
                skips.append(x)

        shift, scale = self.final_adaln(cond_g).unsqueeze(1).chunk(2, dim=-1)
        v = self.out_proj(self.final_norm(x) * (1.0 + scale) + shift).transpose(1, 2)
        if mask is not None:
            v = v * mask.unsqueeze(1).to(v.dtype)
        return v

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        content_512: torch.Tensor,
        f0_feats: torch.Tensor,
        rms_norm: torch.Tensor,
        spk_id: torch.Tensor | None,
        harm_mel: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        cond = self.encode_condition(content_512, f0_feats, rms_norm, mask=mask)
        return self.forward_with_cond(x_t, t, cond, spk_id, harm_mel=harm_mel, mask=mask)

    @torch.no_grad()
    def sample(
        self,
        content_512: torch.Tensor,
        f0_feats: torch.Tensor,
        rms_norm: torch.Tensor,
        spk_id: torch.Tensor | None,
        harm_mel: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        steps: int = 12,
        method: str = "midpoint",
        schedule: str = "fine_end",
        seed: int | None = None,
        cfg_scale: float | torch.Tensor = 0.0,
        temperature: float | torch.Tensor = 1.0,
        ref_cfm: Nvc2Cfm | None = None,
    ) -> torch.Tensor:
        if steps < 1 or method not in ("euler", "midpoint", "heun"):
            raise ValueError("Expected positive steps and euler, midpoint or heun")
        if schedule not in ("cos_early", "linear", "fine_end"):
            raise ValueError(f"Unknown ODE schedule {schedule}")
        if isinstance(temperature, torch.Tensor):
            if not bool(torch.isfinite(temperature).all()) or bool((temperature <= 0).any()):
                raise ValueError("Noise temperature must be finite and positive")
        elif not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("Noise temperature must be finite and positive")

        is_vec = isinstance(cfg_scale, torch.Tensor)
        has_cfg = bool((cfg_scale != 0).any().item()) if is_vec else bool(cfg_scale)

        cond = self.encode_condition(content_512, f0_feats, rms_norm, mask=mask)
        B, T, _ = cond.shape
        ref_model = ref_cfm if ref_cfm is not None else self
        if has_cfg:
            ref_cond = cond if ref_cfm is None else ref_model.encode_condition(content_512, f0_feats, rms_norm, mask=mask)
            null_id = torch.full((B,), ref_model.cfg.num_speakers, device=cond.device, dtype=torch.long)
        else:
            ref_cond = None
            null_id = None
        g_tensor = cfg_scale.to(device=cond.device, dtype=cond.dtype) if is_vec else float(cfg_scale)

        def velocity(state: torch.Tensor, t_vec: torch.Tensor) -> torch.Tensor:
            v_cond = self.forward_with_cond(state, t_vec, cond, spk_id, harm_mel=harm_mel, mask=mask)
            if not has_cfg:
                return v_cond
            v_uncond = ref_model.forward_with_cond(state, t_vec, ref_cond, null_id, harm_mel=harm_mel, mask=mask)
            return v_cond + g_tensor * (v_cond - v_uncond)

        gen = torch.Generator(device=cond.device).manual_seed(seed) if seed is not None else None
        x = torch.randn((B, self.cfg.n_mels, T), device=cond.device, dtype=cond.dtype, generator=gen)
        if isinstance(temperature, torch.Tensor):
            t_noise = temperature.to(device=x.device, dtype=x.dtype)
            if t_noise.ndim == 1:
                t_noise = t_noise.view(1, -1, 1)
            x = x * t_noise
        elif temperature != 1.0:
            x = x * float(temperature)
        if mask is not None:
            x = x * mask.unsqueeze(1).to(x.dtype)

        s = torch.linspace(0.0, 1.0, steps + 1, device=cond.device, dtype=torch.float32)
        if schedule == "fine_end":
            ts = torch.sin(0.5 * math.pi * s)
        elif schedule == "cos_early":
            ts = 1.0 - torch.cos(0.5 * math.pi * s)
        else:
            ts = s

        for i in range(steps):
            t0 = ts[i].expand(B)
            t1 = ts[i + 1].expand(B)
            dt = t1[0] - t0[0]
            if method == "euler":
                x = x + dt * velocity(x, t0)
            elif method == "midpoint":
                v0 = velocity(x, t0)
                xm = x + 0.5 * dt * v0
                x = x + dt * velocity(xm, 0.5 * (t0 + t1))
            else:
                v0 = velocity(x, t0)
                v1 = velocity(x + dt * v0, t1)
                x = x + 0.5 * dt * (v0 + v1)
        return x
