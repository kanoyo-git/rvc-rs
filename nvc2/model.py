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


class PerceiverResamplerLayer(nn.Module):
    """Position-invariant cross-attention layer distilling variable-length mel into timbre tokens."""

    def __init__(self, dim: int, num_heads: int, ffn_mult: int = 2) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.norm_q = RMSNorm(dim)
        self.norm_kv = RMSNorm(dim)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.kv_proj = nn.Linear(dim, dim * 2, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.norm_ffn = RMSNorm(dim)
        self.ffn = SwiGLU(dim, dim * ffn_mult)

    def forward(
        self,
        latents: torch.Tensor,
        kv_in: torch.Tensor,
        kv_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, K, C = latents.shape
        T_r = kv_in.shape[1]
        q = self.q_norm(
            self.q_proj(self.norm_q(latents)).view(B, K, self.num_heads, self.head_dim).transpose(1, 2)
        )
        kv = self.kv_proj(self.norm_kv(kv_in)).view(B, T_r, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        k = self.k_norm(kv[0])
        v = kv[1]
        attn_bias = None
        if kv_mask is not None:
            attn_bias = torch.zeros((B, 1, 1, T_r), device=latents.device, dtype=q.dtype)
            attn_bias.masked_fill_(~kv_mask.unsqueeze(1).unsqueeze(1), float("-inf"))
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)
        latents = latents + self.out_proj(out.transpose(1, 2).contiguous().view(B, K, C))
        return latents + self.ffn(self.norm_ffn(latents))


class TimbrePerceiver(nn.Module):
    """Reference log-mel encoder distilling arbitrary speaker audio into K timbre tokens."""

    def __init__(
        self,
        n_mels: int,
        dim: int,
        num_tokens: int = 16,
        num_heads: int = 8,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        self.num_tokens = int(num_tokens)
        self.conv1 = nn.Conv1d(n_mels, dim, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(dim, dim, kernel_size=3, stride=2, padding=1)
        self.in_norm = RMSNorm(dim)
        self.latents = nn.Parameter(torch.randn(1, self.num_tokens, dim) * 0.02)
        self.layers = nn.ModuleList(PerceiverResamplerLayer(dim, num_heads) for _ in range(num_layers))
        self.out_norm = RMSNorm(dim)

    def forward(self, mel_ref: torch.Tensor, ref_mask: torch.Tensor | None = None) -> torch.Tensor:
        # mel_ref: [B, n_mels, T_ref], ref_mask: [B, T_ref] bool (active non-silent frames)
        B = mel_ref.shape[0]
        h = F.silu(self.conv1(mel_ref))
        if ref_mask is not None:
            h = h * ref_mask.unsqueeze(1).to(h.dtype)
        h = self.conv2(h)  # [B, D, ceil(T_ref / 2)]
        kv = self.in_norm(h.transpose(1, 2))
        kv_mask = None
        if ref_mask is not None:
            T_half = kv.shape[1]
            m_f = F.max_pool1d(ref_mask.float().unsqueeze(1), kernel_size=2, stride=2, ceil_mode=True).squeeze(1)
            kv_mask = m_f[:, :T_half] > 0.5
            # Guard against all-silent reference clips branchlessly (torch.compile safe).
            empty = ~kv_mask.any(dim=1, keepdim=True)
            first_col = torch.zeros_like(kv_mask)
            first_col[:, 0:1] = empty
            kv_mask = kv_mask | first_col
        latents = self.latents.expand(B, -1, -1).to(dtype=kv.dtype)
        for layer in self.layers:
            latents = layer(latents, kv, kv_mask=kv_mask)
        return self.out_norm(latents)


class DiTBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        ffn_hidden: int,
        adaln_bottleneck: int,
        use_skip: bool = False,
        use_timbre_xattn: bool = False,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.use_timbre_xattn = bool(use_timbre_xattn)

        self.skip_proj = nn.Linear(dim * 2, dim) if use_skip else None
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.attn_out = nn.Linear(dim, dim, bias=False)

        if self.use_timbre_xattn:
            self.norm_ca = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
            self.ca_q = nn.Linear(dim, dim, bias=False)
            self.ca_kv = nn.Linear(dim, dim * 2, bias=False)
            self.ca_q_norm = RMSNorm(self.head_dim)
            self.ca_k_norm = RMSNorm(self.head_dim)
            self.ca_out = nn.Linear(dim, dim, bias=False)
        else:
            self.norm_ca = None

        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.mlp = SwiGLU(dim, ffn_hidden)

        n_adaln = 7 if self.use_timbre_xattn else 6
        self.adaln = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim, adaln_bottleneck),
            nn.SiLU(),
            nn.Linear(adaln_bottleneck, dim * n_adaln),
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
        timbre_kv: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.skip_proj is not None and skip is not None:
            x = self.skip_proj(torch.cat([x, skip], dim=-1))

        if self.use_timbre_xattn:
            s_msa, b_msa, g_msa, g_ca, s_mlp, b_mlp, g_mlp = self.adaln(cond_g).unsqueeze(1).chunk(7, dim=-1)
        else:
            s_msa, b_msa, g_msa, s_mlp, b_mlp, g_mlp = self.adaln(cond_g).unsqueeze(1).chunk(6, dim=-1)
            g_ca = None

        h = self.norm1(x) * (1.0 + s_msa) + b_msa
        B, T, C = h.shape
        qkv = self.qkv(h).view(B, T, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q = apply_rope(self.q_norm(qkv[0]), cos, sin)
        k = apply_rope(self.k_norm(qkv[1]), cos, sin)
        attn = F.scaled_dot_product_attention(q, k, qkv[2], attn_mask=attn_bias)
        x = x + g_msa * self.attn_out(attn.transpose(1, 2).contiguous().view(B, T, C))

        if self.use_timbre_xattn and timbre_kv is not None and g_ca is not None:
            K = timbre_kv.shape[1]
            h_ca = self.norm_ca(x)
            q_ca = self.ca_q_norm(self.ca_q(h_ca).view(B, T, self.num_heads, self.head_dim).transpose(1, 2))
            kv_ca = self.ca_kv(timbre_kv.to(h_ca.dtype)).view(B, K, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
            k_ca = self.ca_k_norm(kv_ca[0])
            ca = F.scaled_dot_product_attention(q_ca, k_ca, kv_ca[1])
            x = x + g_ca * self.ca_out(ca.transpose(1, 2).contiguous().view(B, T, C))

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
        return self.mlp(torch.cat([torch.cos(args), torch.sin(args)], dim=-1).to(self.mlp[0].weight.dtype))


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
        if cfg.use_decoupled_adaln:
            self.t_cond_norm = RMSNorm(D)
            self.spk_cond_norm = RMSNorm(D)
        else:
            self.t_cond_norm = None
            self.spk_cond_norm = None

        self.timbre_perceiver = None
        self.null_timbre_tokens = None
        self.baked_timbre_tokens = None
        self.spk_to_tokens = None
        self.timbre_token_norm = None
        if cfg.use_timbre_perceiver:
            self.spk_emb = None
            self.timbre_perceiver = TimbrePerceiver(
                cfg.n_mels,
                D,
                num_tokens=cfg.timbre_tokens,
                num_heads=cfg.num_heads,
                num_layers=2,
            )
            self.null_timbre_tokens = nn.Parameter(torch.randn(1, cfg.timbre_tokens, D) * 0.02)
        elif cfg.use_baked_timbre_tokens:
            self.spk_emb = None
            self.baked_timbre_tokens = nn.Parameter(torch.randn(cfg.num_speakers + 1, cfg.timbre_tokens, D) * 0.02)
        else:
            # Index cfg.num_speakers is reserved as the null speaker token for single-model native CFG
            self.spk_emb = nn.Embedding(cfg.num_speakers + 1, D)
            nn.init.normal_(self.spk_emb.weight, std=0.1)
            if cfg.use_timbre_xattn:
                self.spk_to_tokens = nn.Sequential(RMSNorm(D), nn.Linear(D, cfg.timbre_tokens * D))
                self.timbre_token_norm = RMSNorm(D)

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
        ca_every = max(1, int(cfg.timbre_xattn_every))
        has_xattn = bool(cfg.use_timbre_xattn or cfg.use_timbre_perceiver or cfg.use_baked_timbre_tokens)
        self.blocks = nn.ModuleList(
            DiTBlock(
                D,
                num_heads=cfg.num_heads,
                ffn_hidden=cfg.ffn_hidden,
                adaln_bottleneck=cfg.adaln_bottleneck,
                use_skip=(i >= cfg.dit_layers // 2),
                use_timbre_xattn=(has_xattn and (i % ca_every == 0)),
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

    def _resolve_speaker(
        self,
        B: int,
        device: torch.device,
        dtype: torch.dtype,
        spk_id: torch.Tensor | None,
        mel_ref: torch.Tensor | None = None,
        ref_mask: torch.Tensor | None = None,
        spk_drop_mask: torch.Tensor | None = None,
        timbre_tokens_override: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return (spk_h [B, D], timbre_kv [B, K, D] | None)."""
        if self.timbre_perceiver is not None:
            assert self.null_timbre_tokens is not None
            if timbre_tokens_override is not None:
                toks = timbre_tokens_override.to(device=device, dtype=dtype)
                if toks.shape[0] == 1 and B > 1:
                    toks = toks.expand(B, -1, -1)
            elif mel_ref is None:
                toks = self.null_timbre_tokens.expand(B, -1, -1).to(device=device, dtype=dtype)
            else:
                toks = self.timbre_perceiver(mel_ref.to(dtype=dtype), ref_mask=ref_mask)
                if spk_drop_mask is not None:
                    null_t = self.null_timbre_tokens.expand(B, -1, -1).to(device=device, dtype=toks.dtype)
                    toks = torch.where(spk_drop_mask.view(B, 1, 1), null_t, toks)
            spk_h = self.spk_proj(toks.mean(dim=1))
            return spk_h, toks

        if self.baked_timbre_tokens is not None:
            if timbre_tokens_override is not None:
                toks = timbre_tokens_override.to(device=device, dtype=dtype)
                if toks.shape[0] == 1 and B > 1:
                    toks = toks.expand(B, -1, -1)
            else:
                idx = (
                    torch.full((B,), self.cfg.num_speakers, device=device, dtype=torch.long)
                    if spk_id is None
                    else spk_id
                )
                toks = self.baked_timbre_tokens[idx].to(dtype=dtype)
            spk_h = self.spk_proj(toks.mean(dim=1))
            return spk_h, toks

        assert self.spk_emb is not None
        if spk_id is None:
            null_idx = torch.full((B,), self.cfg.num_speakers, device=device, dtype=torch.long)
            speaker = self.spk_emb(null_idx)
        else:
            speaker = self.spk_emb(spk_id)
        speaker = self._norm_spk_vec(speaker)
        spk_h = self.spk_proj(speaker)
        timbre_kv = None
        if self.spk_to_tokens is not None and self.timbre_token_norm is not None:
            raw_tok = self.spk_to_tokens(speaker).view(B, self.cfg.timbre_tokens, self.cfg.model_dim)
            timbre_kv = self.timbre_token_norm(raw_tok)
        return spk_h, timbre_kv

    def forward_with_cond(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        cond: torch.Tensor,
        spk_id: torch.Tensor | None,
        harm_mel: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        mel_ref: torch.Tensor | None = None,
        ref_mask: torch.Tensor | None = None,
        spk_drop_mask: torch.Tensor | None = None,
        timbre_tokens_override: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B = x_t.shape[0]
        spk_h, timbre_kv = self._resolve_speaker(
            B,
            x_t.device,
            cond.dtype,
            spk_id,
            mel_ref=mel_ref,
            ref_mask=ref_mask,
            spk_drop_mask=spk_drop_mask,
            timbre_tokens_override=timbre_tokens_override,
        )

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

        t_h = self.t_embed(t)
        if self.t_cond_norm is not None and self.spk_cond_norm is not None:
            cond_g = (self.t_cond_norm(t_h) + self.spk_cond_norm(spk_h)).to(x.dtype)
        else:
            cond_g = (t_h + spk_h).to(x.dtype)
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
                    lambda inp, cg, c, s, ab, sk, tkv, _b=blk: _b(inp, cg, c, s, attn_bias=ab, skip=sk, timbre_kv=tkv),
                    x, cond_g, cos, sin, attn_bias, skip_t, timbre_kv,
                    use_reentrant=False,
                )
            else:
                x = blk(x, cond_g, cos, sin, attn_bias=attn_bias, skip=skip_t, timbre_kv=timbre_kv)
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
        mel_ref: torch.Tensor | None = None,
        ref_mask: torch.Tensor | None = None,
        spk_drop_mask: torch.Tensor | None = None,
        timbre_tokens_override: torch.Tensor | None = None,
    ) -> torch.Tensor:
        cond = self.encode_condition(content_512, f0_feats, rms_norm, mask=mask)
        return self.forward_with_cond(
            x_t,
            t,
            cond,
            spk_id,
            harm_mel=harm_mel,
            mask=mask,
            mel_ref=mel_ref,
            ref_mask=ref_mask,
            spk_drop_mask=spk_drop_mask,
            timbre_tokens_override=timbre_tokens_override,
        )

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
        cfg_mode: str = "std",
        apg_eta: float = 0.0,
        temperature: float | torch.Tensor = 1.0,
        ref_cfm: Nvc2Cfm | None = None,
        initial_noise: torch.Tensor | None = None,
        mel_ref: torch.Tensor | None = None,
        ref_mask: torch.Tensor | None = None,
        timbre_tokens_override: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if steps < 1 or method not in ("euler", "midpoint", "heun"):
            raise ValueError("Expected positive steps and euler, midpoint or heun")
        if schedule not in ("cos_early", "linear", "fine_end"):
            raise ValueError(f"Unknown ODE schedule {schedule}")
        if cfg_mode not in ("std", "apg"):
            raise ValueError(f"Unknown cfg_mode {cfg_mode}")
        if isinstance(temperature, torch.Tensor):
            if not bool(torch.isfinite(temperature).all()) or bool((temperature <= 0).any()):
                raise ValueError("Noise temperature must be finite and positive")
        elif not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("Noise temperature must be finite and positive")

        is_vec = isinstance(cfg_scale, torch.Tensor)
        has_cfg = bool((cfg_scale != 0).any().item()) if is_vec else bool(cfg_scale)

        cond = self.encode_condition(content_512, f0_feats, rms_norm, mask=mask)
        B, T, _ = cond.shape
        # Pre-encode reference mel once outside the ODE loop when using TimbrePerceiver.
        cached_tok = timbre_tokens_override
        if cached_tok is None and self.timbre_perceiver is not None and mel_ref is not None:
            cached_tok = self.timbre_perceiver(mel_ref.to(dtype=cond.dtype), ref_mask=ref_mask)

        ref_model = ref_cfm if ref_cfm is not None else self
        if has_cfg:
            ref_cond = cond if ref_cfm is None else ref_model.encode_condition(content_512, f0_feats, rms_norm, mask=mask)
            null_id = None if ref_model.timbre_perceiver is not None else torch.full((B,), ref_model.cfg.num_speakers, device=cond.device, dtype=torch.long)
        else:
            ref_cond = None
            null_id = None
        g_tensor = cfg_scale.to(device=cond.device, dtype=cond.dtype) if is_vec else float(cfg_scale)

        def velocity(state: torch.Tensor, t_vec: torch.Tensor) -> torch.Tensor:
            v_cond = self.forward_with_cond(
                state, t_vec, cond, spk_id, harm_mel=harm_mel, mask=mask, timbre_tokens_override=cached_tok,
            )
            if not has_cfg:
                return v_cond
            v_uncond = ref_model.forward_with_cond(state, t_vec, ref_cond, null_id, harm_mel=harm_mel, mask=mask)
            if cfg_mode == "apg":
                diff = (v_cond - v_uncond).float()
                vc_f = v_cond.float()
                dot = (diff * vc_f).sum(dim=1, keepdim=True)
                vc_sq = vc_f.square().sum(dim=1, keepdim=True).clamp_min(1e-8)
                d_par = (dot / vc_sq) * vc_f
                d_ort = diff - d_par
                g_f = g_tensor.float() if isinstance(g_tensor, torch.Tensor) else g_tensor
                return (vc_f + g_f * (float(apg_eta) * d_par + d_ort)).to(v_cond.dtype)
            return v_cond + g_tensor * (v_cond - v_uncond)

        if initial_noise is not None:
            expected_shape = (B, self.cfg.n_mels, T)
            if tuple(initial_noise.shape) != expected_shape:
                raise ValueError(f"initial_noise shape {tuple(initial_noise.shape)} != expected {expected_shape}")
            x = initial_noise.to(device=cond.device, dtype=cond.dtype).clone()
        else:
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
