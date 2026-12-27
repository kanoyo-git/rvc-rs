"""Continuous invariance bottleneck (768 -> 256 -> 512) and speaker adversary."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class _GradReverseFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, lambd: float) -> torch.Tensor:
        ctx.lambd = float(lambd)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.lambd * grad_output, None


def grad_reverse(x: torch.Tensor, lambd: float) -> torch.Tensor:
    return _GradReverseFn.apply(x, lambd)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * rms).to(x.dtype) * self.weight


class MaskedBatchNorm1d(nn.Module):
    """Affine-free batch normalization over active frames preventing latent collapse."""

    def __init__(self, dim: int, momentum: float = 0.05, eps: float = 1e-4) -> None:
        super().__init__()
        self.dim = int(dim)
        self.momentum = float(momentum)
        self.eps = float(eps)
        self.register_buffer("running_mean", torch.zeros(self.dim))
        self.register_buffer("running_var", torch.ones(self.dim))
        self.register_buffer("num_batches_tracked", torch.zeros((), dtype=torch.long))

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        update_stats: bool = True,
    ) -> torch.Tensor:
        x_f = x.float()
        if self.training:
            flat = x_f[mask] if mask is not None else x_f.reshape(-1, self.dim)
            if flat.shape[0] > 1:
                mu = flat.mean(dim=0)
                var = flat.var(dim=0, unbiased=False)
                if update_stats:
                    with torch.no_grad():
                        if int(self.num_batches_tracked.item()) == 0:
                            self.running_mean.copy_(mu.detach())
                            self.running_var.copy_(var.detach())
                        else:
                            self.running_mean.mul_(1.0 - self.momentum).add_(mu.detach(), alpha=self.momentum)
                            self.running_var.mul_(1.0 - self.momentum).add_(var.detach(), alpha=self.momentum)
                        self.num_batches_tracked.add_(1)
                return (x_f - mu) * torch.rsqrt(var + self.eps)
        return (x_f - self.running_mean) * torch.rsqrt(self.running_var + self.eps)


class InvBottleneck(nn.Module):
    """Information-preserving invariance bottleneck without destructive quantization."""

    def __init__(
        self,
        in_dim: int = 768,
        bottleneck_dim: int = 256,
        out_dim: int = 512,
        use_bn: bool = True,
    ) -> None:
        super().__init__()
        self.rep_dim = int(bottleneck_dim)
        self.proj_in = nn.Sequential(
            nn.Linear(in_dim, bottleneck_dim),
            RMSNorm(bottleneck_dim),
            nn.SiLU(),
            nn.Linear(bottleneck_dim, bottleneck_dim),
        )
        self.bn_pre = MaskedBatchNorm1d(bottleneck_dim, momentum=0.05, eps=1e-4) if use_bn else None
        self.proj_out = nn.Linear(bottleneck_dim, out_dim)

    def forward(
        self,
        h: torch.Tensor,
        act_mask: torch.Tensor | None = None,
        update_stats: bool = True,
        noise_std: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        raw = self.proj_in(h.float())
        rep = self.bn_pre(raw, mask=act_mask, update_stats=update_stats) if self.bn_pre is not None else raw
        z = F.normalize(rep, dim=-1)
        if self.training and noise_std > 0.0:
            z_out = F.normalize(rep + torch.randn_like(rep) * float(noise_std), dim=-1)
        else:
            z_out = z
        c50 = self.proj_out(z_out)
        if act_mask is not None:
            m = act_mask.unsqueeze(-1).float()
            rep = rep * m
            z = z * m
            c50 = c50 * m
        return c50, rep, z


class SpeakerAdversary(nn.Module):
    """Dual frame-level and utterance-mean speaker adversary over GRL bottleneck."""

    def __init__(self, in_dim: int, num_speakers: int) -> None:
        super().__init__()
        self.frame_head = nn.Sequential(nn.Linear(in_dim, 256), nn.SiLU(), nn.Linear(256, num_speakers))
        self.utt_head = nn.Sequential(nn.Linear(in_dim, 256), nn.SiLU(), nn.Linear(256, num_speakers))

    def forward(
        self,
        rep: torch.Tensor,
        act_mask: torch.Tensor,
        sids: torch.Tensor,
        lambd: float,
    ) -> tuple[torch.Tensor, float]:
        rev = grad_reverse(rep.float(), lambd)
        B, T, D = rev.shape
        valid_f = act_mask.reshape(-1)
        if not bool(valid_f.any()):
            return rep.new_zeros(()), 0.0

        flat_r = rev.reshape(B * T, D)[valid_f]
        flat_y = sids.unsqueeze(1).expand(B, T).reshape(-1)[valid_f]
        hf = F.normalize(self.frame_head[1](self.frame_head[0](flat_r)), dim=-1)
        wf = F.normalize(self.frame_head[2].weight, dim=-1)
        logits_f = F.linear(hf, wf, self.frame_head[2].bias) * 16.0
        loss_f = F.cross_entropy(logits_f, flat_y)
        acc_f = float((logits_f.detach().argmax(dim=-1) == flat_y).float().mean().item())

        has_act = act_mask.any(dim=1)
        if not bool(has_act.any()):
            return loss_f, acc_f
        m_f = act_mask[has_act].unsqueeze(-1).float()
        utt_r = (rev[has_act] * m_f).sum(dim=1) / m_f.sum(dim=1).clamp_min(1.0)
        hu = F.normalize(self.utt_head[1](self.utt_head[0](utt_r)), dim=-1)
        wu = F.normalize(self.utt_head[2].weight, dim=-1)
        logits_u = F.linear(hu, wu, self.utt_head[2].bias) * 16.0
        loss_u = F.cross_entropy(logits_u, sids[has_act])
        return 0.5 * (loss_f + loss_u), acc_f


def compute_invariance_loss(z_clean: torch.Tensor, z_pert: torch.Tensor, act_mask: torch.Tensor) -> torch.Tensor:
    """Cosine invariance loss between clean and timbre-perturbed active bottleneck frames."""
    denom = act_mask.float().sum().clamp_min(1.0)
    cos = (F.normalize(z_clean.float(), dim=-1) * F.normalize(z_pert.float(), dim=-1)).sum(dim=-1)
    return ((1.0 - cos) * act_mask.float()).sum() / denom


def compute_cov_loss(z_pert: torch.Tensor, act_mask: torch.Tensor) -> tuple[torch.Tensor, float]:
    """VICReg off-diagonal covariance penalty preventing latent axis collapse."""
    flat = z_pert[act_mask].float()
    if flat.shape[0] < 4:
        return z_pert.new_zeros(()), 0.0
    centered = flat - flat.mean(dim=0, keepdim=True)
    cov = (centered.T @ centered) / float(flat.shape[0] - 1)
    off = cov - torch.diag(torch.diag(cov))
    loss_cov = off.square().sum() / float(flat.shape[1])
    off_rms = float(off.square().mean().sqrt().item())
    return loss_cov, off_rms


def compute_var_loss(rep: torch.Tensor, act_mask: torch.Tensor, min_std: float = 0.95) -> torch.Tensor:
    """VICReg variance hinge preventing channel shrinkage under BN/covariance."""
    flat = rep[act_mask].float()
    if flat.shape[0] < 4:
        return rep.new_zeros(())
    std = torch.sqrt(flat.var(dim=0, unbiased=False) + 1e-8)
    return F.relu(float(min_std) - std).mean()


def effective_rank(rep: torch.Tensor, act_mask: torch.Tensor, max_frames: int = 1024) -> float:
    """Exponential Shannon entropy of normalized singular-value spectrum."""
    flat = rep.detach()[act_mask].float()
    if flat.shape[0] < 4:
        return 0.0
    if flat.shape[0] > max_frames:
        idx = torch.linspace(0, flat.shape[0] - 1, max_frames, device=flat.device).long()
        flat = flat[idx]
    flat = flat - flat.mean(dim=0, keepdim=True)
    sv = torch.linalg.svdvals(flat)
    p = (sv * sv) / (sv * sv).sum().clamp_min(1e-12)
    return float(torch.exp(-(p * torch.log(p.clamp_min(1e-12))).sum()).item())


def mean_pair_cosine(rep: torch.Tensor, act_mask: torch.Tensor, n_pairs: int = 1024) -> float:
    flat = rep.detach()[act_mask].float()
    N = flat.shape[0]
    if N < 2:
        return 0.0
    flat_n = F.normalize(flat, dim=-1)
    ia = torch.randint(0, N, (n_pairs,), device=flat.device)
    offset = torch.randint(1, max(2, N), (n_pairs,), device=flat.device)
    ib = (ia + offset) % N
    return float((flat_n[ia] * flat_n[ib]).sum(dim=-1).mean().item())
