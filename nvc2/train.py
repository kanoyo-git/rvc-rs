"""Pretrain runner for NVC v2 (ContentVec L7 + active IN + InvBottleneck + harmonic comb + EBM/spectral)."""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .bottleneck import (
    InvBottleneck,
    SpeakerAdversary,
    compute_cov_loss,
    compute_invariance_loss,
    compute_var_loss,
    effective_rank,
    mean_pair_cosine,
)
from .checkpoint import atomic_save, restore_training, save_training
from .config import AudioConfig, ModelConfig, TrainConfig
from .content import MaskedHubertExtractor, normalize_content, resample_content_to_mel
from .dataset import HierarchicalGroupSampler, PilotShardDataset, SpeakerBalancedSampler
from .engine import (
    EMAHelper,
    cosine_warmup_lr,
    count_parameters,
    decode_bigvgan_fp32,
    grl_lambda_schedule,
    inject_silence_batch,
    load_bigvgan_fp32,
    set_seed,
)
from .losses import Nvc2SpectralLoss, energy_balanced_flow_loss
from .mel import BigVGANMelExtractor, build_harmonic_mel_comb, extract_log_rms_86hz
from .perturb import gpu_acoustic_degrade, gpu_timbre_perturb
from .pitch import align_f0_vuv_to_mel, apply_f0_dropout, encode_f0_features
from .model import Nvc2Cfm
from .validation import TransferCheck, check_catastrophic
from .vocoder import decode_pc_nsf_fp32, load_pc_nsf_hifigan_fp32


def _parse_group_weights(raw: str | None) -> dict[str, float] | None:
    if raw is None or not raw.strip():
        return None
    weights: dict[str, float] = {}
    for part in raw.split(","):
        item = part.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"Invalid --group-weights entry {item!r}; expected key=value")
        key, val_str = item.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"Empty group name in --group-weights entry {item!r}")
        val = float(val_str.strip())
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"Group weight for {key!r} must be finite and > 0, got {val!r}")
        weights[key] = val
    if not weights or sum(weights.values()) <= 0.0:
        raise ValueError("--group-weights must define at least one positive weight")
    return weights


def load_audio_cfg(mel_stats_path: Path | None) -> AudioConfig:
    if mel_stats_path is None:
        return AudioConfig()
    data = json.loads(mel_stats_path.read_text(encoding="utf-8"))
    mean_128 = tuple(float(x) for x in data["mean_128"])
    std_128 = tuple(max(1.0, float(x)) for x in data["std_128"])
    if len(mean_128) != 128 or len(std_128) != 128:
        raise ValueError(f"Expected 128 mel stats entries in {mel_stats_path}")
    return AudioConfig(mel_mean_128=mean_128, mel_std_128=std_128)


@torch.no_grad()
def evaluate_val(
    val_loader,
    extractor: MaskedHubertExtractor,
    mel_ext: BigVGANMelExtractor,
    bottleneck: InvBottleneck,
    cfm: Nvc2Cfm,
    vocoder_cpu_or_gpu,
    audio_cfg: AudioConfig,
    mcfg: ModelConfig,
    device: torch.device,
    *,
    key_prefix: str = "val_seen",
) -> dict:
    bottleneck.eval()
    cfm.eval()
    target_T = audio_cfg.crop_frames
    l1_vals = []
    for batch in val_loader:
        wav_44 = batch["wav_44"].to(device, non_blocking=True)
        wav_16 = batch["wav_16"].to(device, non_blocking=True)
        valid_16 = batch["valid_16"].to(device, non_blocking=True)
        valid_mel = batch["valid_mel"].to(device, non_blocking=True)
        f0_100 = batch["f0_100"].to(device, non_blocking=True)
        vuv_100 = batch["vuv_100"].to(device, non_blocking=True)
        sids = batch["sid"].to(device, non_blocking=True)
        if key_prefix == "val_unseen":
            sids = None

        mel_target = mel_ext.normalize(mel_ext(wav_44))
        rms_norm = extract_log_rms_86hz(wav_44, audio_cfg, gain_jitter_db=0.0)
        f0_86, vuv_86 = align_f0_vuv_to_mel(f0_100, vuv_100, target_T, valid_mel_frames=valid_mel, centered=True)
        f0_feats = encode_f0_features(f0_86, vuv_86, harmonics=mcfg.f0_harmonics)
        harm_mel = build_harmonic_mel_comb(f0_86, vuv_86, mel_ext) if mcfg.use_harm_comb else None

        h50, m50 = extractor(wav_16, valid_16)
        h_in, act50 = normalize_content(h50, wav_16, valid_16, m50, content_norm=mcfg.content_norm, rms_db_thr=mcfg.active_in_rms_db)
        c50, _, _ = bottleneck(h_in, act50)
        c_p, mel_mask = resample_content_to_mel(c50, m50, target_T, valid_mel_frames=valid_mel)

        B = wav_44.shape[0]
        t_val = torch.full((B,), 0.5, device=device)
        gen = torch.Generator(device=device).manual_seed(42)
        eps = torch.randn(mel_target.shape, device=device, dtype=mel_target.dtype, generator=gen)
        x_t = 0.5 * (eps + mel_target)
        u_tgt = mel_target - eps
        mel_ref = None
        ref_mask = None
        if mcfg.use_timbre_perceiver:
            if key_prefix != "val_unseen" and "wav_44_ref" in batch:
                wav_ref = batch["wav_44_ref"].to(device, non_blocking=True)
                valid_mel_ref = batch["valid_mel_ref"].to(device, non_blocking=True)
                raw_ref = mel_ext(wav_ref)
                mel_ref = mel_ext.normalize(raw_ref)
                t_idx_r = torch.arange(mel_ref.shape[-1], device=device).unsqueeze(0)
                ref_mask = (t_idx_r < valid_mel_ref.unsqueeze(1)) & (raw_ref.amax(dim=1) > -10.5)
            sids = None
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            v_pred = cfm(
                x_t, t_val, c_p, f0_feats, rms_norm, sids,
                harm_mel=harm_mel, mask=mel_mask, mel_ref=mel_ref, ref_mask=ref_mask,
            )
        _, raw_l1 = energy_balanced_flow_loss(v_pred, u_tgt, mel_mask, mel_ext.mel_centers_hz, t=t_val)
        l1_vals.append(float(raw_l1.item()))

    res = {f"{key_prefix}_l1": round(float(sum(l1_vals) / max(1, len(l1_vals))), 4)}
    if vocoder_cpu_or_gpu is not None:
        sil_44 = torch.zeros((1, audio_cfg.crop_samples), device=device)
        sil_16 = torch.zeros((1, round(audio_cfg.crop_samples * audio_cfg.analysis_sr / audio_cfg.sr)), device=device)
        f0_s = torch.zeros((1, audio_cfg.crop_frames), device=device)
        vuv_s = torch.zeros_like(f0_s)
        rms_s = extract_log_rms_86hz(sil_44, audio_cfg, gain_jitter_db=0.0)
        harm_s = torch.zeros((1, audio_cfg.n_mels, audio_cfg.crop_frames), device=device) if mcfg.use_harm_comb else None
        h_s, m_s = extractor(sil_16)
        h_in_s, act_s = normalize_content(h_s, sil_16, None, m_s, content_norm=mcfg.content_norm, rms_db_thr=mcfg.active_in_rms_db)
        c_s, _, _ = bottleneck(h_in_s, act_s)
        c_s_mel, _ = resample_content_to_mel(c_s, m_s, audio_cfg.crop_frames)
        sil_spk = None if mcfg.use_timbre_perceiver else torch.zeros(1, device=device, dtype=torch.long)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            mel_s = cfm.sample(
                c_s_mel,
                encode_f0_features(f0_s, vuv_s, harmonics=mcfg.f0_harmonics),
                rms_s,
                sil_spk,
                harm_mel=harm_s,
                steps=12,
                schedule="fine_end",
                seed=42,
            )
        denorm_s = mel_ext.denormalize(mel_s.float())
        if audio_cfg.vocoder_type == "pc_nsf_hifigan":
            wav_s = decode_pc_nsf_fp32(vocoder_cpu_or_gpu, denorm_s, f0_s)
        else:
            wav_s = decode_bigvgan_fp32(vocoder_cpu_or_gpu, denorm_s)
        res["silence_db"] = round(20.0 * float(torch.log10(wav_s.square().mean().sqrt().clamp_min(1e-7)).item()), 2)
    return res


def main(argv: list[str] | None = None, on_save=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pilot-dir", type=Path, default=Path("pilot_data"))
    p.add_argument("--assets-dir", type=Path, default=Path("assets"))
    p.add_argument("--vocoder-dir", type=Path, default=Path("vocoders/pc_nsf_hifigan_2025"))
    p.add_argument("--bigvgan-repo", type=Path, default=Path("bigvgan"))
    p.add_argument("--mel-stats", type=Path)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--resume", type=Path)
    p.add_argument("--init-from", type=Path, default=None)
    p.add_argument("--freeze-bottleneck", action="store_true")
    p.add_argument("--max-steps", type=int, default=12_000)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--min-lr", type=float, default=3e-5)
    p.add_argument("--warmup-steps", type=int, default=300)
    p.add_argument("--val-every", type=int, default=2000)
    p.add_argument("--save-every", type=int, default=4000)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--monitor", action="store_true")
    p.add_argument("--deterministic", action="store_true")
    p.add_argument("--v3", action="store_true", help="Enable NVC v3 defaults (pitch/degrade perturb, V3 spectral, -55dB gate, hierarchical sampler)")
    p.add_argument("--encoder", type=str, default=None, help="Content encoder subdir under --assets-dir (e.g. contentvec, mhubert147)")
    p.add_argument("--encoder-layer", type=int, default=None, help="1-based transformer layer for early-exit content extraction")
    p.add_argument("--do-normalize", choices=["auto", "true", "false"], default="auto", help="16 kHz waveform normalization before HuBERT/ContentVec")
    p.add_argument("--content-norm", choices=["frame_ln", "active_in", "none"], default=None)
    p.add_argument("--stop-step", type=int, default=None, help="Optional graceful stop step for multi-account resume (excluded from signature)")
    p.add_argument("--model-dim", type=int, default=None)
    p.add_argument("--dit-layers", type=int, default=None)
    p.add_argument("--num-heads", type=int, default=None)
    p.add_argument("--ffn-hidden", type=int, default=None)
    p.add_argument("--convnext-layers", type=int, default=None)
    p.add_argument("--bottleneck-dim", type=int, default=None)
    p.add_argument("--spk-norm", action="store_true")
    p.add_argument("--cond-film", action="store_true")
    p.add_argument("--decoupled-adaln", action="store_true")
    p.add_argument("--timbre-xattn", action="store_true")
    p.add_argument("--timbre-tokens", type=int, default=16)
    p.add_argument("--timbre-xattn-every", type=int, default=1)
    p.add_argument("--timbre-perceiver", action="store_true")
    p.add_argument("--spk-dropout-prob", type=float, default=None)
    p.add_argument("--grad-checkpoint", action="store_true")
    p.add_argument("--active-in-rms-db", type=float, default=None)
    p.add_argument("--v3-spectral", action="store_true")
    p.add_argument("--spectral-mode", choices=["v2", "v25", "v3"], default=None)
    p.add_argument("--pitch-perturb", type=float, default=None, help="Max +/- semitones for Praat PSOLA pitch perturb")
    p.add_argument("--pitch-perturb-prob", type=float, default=None)
    p.add_argument("--degrade-prob", type=float, default=None)
    p.add_argument("--bn-degrade-prob", type=float, default=0.0, help="Decoupled InvBottleneck-only degradation invariance probability")
    p.add_argument("--f0-drop-prob", type=float, default=0.0)
    p.add_argument("--no-adv-lr-decay", action="store_true")
    p.add_argument("--allow-unsafe-v3", action="store_true", help="Explicitly allow legacy V3 FiLM / harsh CFM degrade settings")
    p.add_argument("--w-inv", type=float, default=None)
    p.add_argument("--w-var", type=float, default=None)
    p.add_argument("--w-cov", type=float, default=None)
    p.add_argument("--grl-lambda-max", type=float, default=None)
    p.add_argument("--perturb-prob", type=float, default=None)
    p.add_argument("--perturb-warp-min", type=float, default=0.78)
    p.add_argument("--perturb-warp-max", type=float, default=1.28)
    p.add_argument("--perturb-eq-db", type=float, default=7.0)
    p.add_argument("--gpu-pitch-perturb", type=float, default=0.0, help="Max +/- semitones for GPU formant-preserving pitch shift inside timbre perturb")
    p.add_argument("--gpu-pitch-prob", type=float, default=0.55)
    p.add_argument("--bn-noise-std", type=float, default=0.0, help="Training-only Gaussian noise std on InvBottleneck rep before L2 norm (IB regularization)")
    p.add_argument("--two-view-inv", action="store_true", help="Compute invariance loss between two independently timbre-perturbed views")
    p.add_argument("--inv-pert-only", action="store_true", help="Restrict invariance loss frames to perturbed batch elements only")
    p.add_argument("--sampler", choices=["speaker", "hierarchical"], default=None)
    p.add_argument("--group-weights", type=str, default=None, help="Optional comma-separated group=weight overrides for hierarchical sampler")
    args = p.parse_args(argv)
    if args.init_from is not None and args.resume is not None:
        raise ValueError("--init-from and --resume are mutually exclusive")
    group_weights = _parse_group_weights(args.group_weights)

    if args.deterministic:
        torch.use_deterministic_algorithms(True)
    else:
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = True
    audio_cfg = load_audio_cfg(args.mel_stats)
    v3_on = bool(args.v3)
    spec_mode = args.spectral_mode if args.spectral_mode is not None else ("v3" if args.v3_spectral else ("v25" if v3_on else "v2"))
    pitch_lim = float(args.pitch_perturb if args.pitch_perturb is not None else (4.0 if v3_on else 0.0))
    pitch_prob = float(args.pitch_perturb_prob if args.pitch_perturb_prob is not None else (0.15 if pitch_lim > 0.0 else 0.0))
    degrade_prob_eff = float(args.degrade_prob if args.degrade_prob is not None else 0.0)
    if not args.allow_unsafe_v3:
        if args.cond_film:
            raise ValueError(
                "--cond-film is disabled by default: forensic V3 A/B proved use_cond_film=True collapses "
                "spk_h variance 3.3x and drops margin by -0.043. Use --decoupled-adaln / --timbre-xattn / "
                "--timbre-perceiver instead (or pass --allow-unsafe-v3 to override)."
            )
        if degrade_prob_eff > 0.05 and not args.freeze_bottleneck and args.init_from is None and args.max_steps >= 1000:
            raise ValueError(
                f"--degrade-prob={degrade_prob_eff} into CFM is disabled by default on pretrain: feeding degraded "
                "features into CFM collapses dv_cnt by -42% and hurts WER. Use --bn-degrade-prob 0.15..0.25 with "
                "--degrade-prob 0.0 instead (or pass --allow-unsafe-v3 to override)."
            )
    tcfg = TrainConfig(
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lr=args.lr,
        min_lr=args.min_lr,
        warmup_steps=args.warmup_steps,
        val_every=args.val_every,
        save_every=args.save_every,
        num_workers=args.num_workers,
        perturb_prob=float(args.perturb_prob if args.perturb_prob is not None else (0.75 if v3_on else TrainConfig().perturb_prob)),
        v3_spectral=(spec_mode == "v3"),
        spectral_mode=spec_mode,
        pitch_perturb_range=(-pitch_lim, pitch_lim) if pitch_lim > 0 else (0.0, 0.0),
        pitch_perturb_prob=pitch_prob,
        degrade_prob=degrade_prob_eff,
        bn_degrade_prob=float(args.bn_degrade_prob),
        f0_drop_prob=float(args.f0_drop_prob),
        adv_lr_decay=not bool(args.no_adv_lr_decay),
        w_inv=float(args.w_inv if args.w_inv is not None else 0.35),
        w_var=float(args.w_var if args.w_var is not None else TrainConfig().w_var),
        w_cov=float(args.w_cov if args.w_cov is not None else TrainConfig().w_cov),
        grl_lambda_max=float(args.grl_lambda_max if args.grl_lambda_max is not None else 0.40),
        sampler_mode=str(args.sampler if args.sampler is not None else ("hierarchical" if v3_on else "speaker")),
        bn_noise_std=float(args.bn_noise_std),
        gpu_pitch_perturb=float(args.gpu_pitch_perturb),
        gpu_pitch_prob=float(args.gpu_pitch_prob),
        perturb_warp_min=float(args.perturb_warp_min),
        perturb_warp_max=float(args.perturb_warp_max),
        perturb_eq_db=float(args.perturb_eq_db),
        two_view_inv=bool(args.two_view_inv),
        inv_pert_only=bool(args.inv_pert_only),
    ).scaled_schedules()
    set_seed(tcfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    use_perc = bool(args.timbre_perceiver)
    use_xattn = bool(args.timbre_xattn or use_perc)
    use_dec_adaln = bool(args.decoupled_adaln or use_perc)

    meta = json.loads((args.pilot_dir / "pilot_index.json").read_text(encoding="utf-8"))
    speaker_ids = meta.get("speaker_ids")
    train_ds = PilotShardDataset(
        args.pilot_dir,
        split="train",
        cfg=audio_cfg,
        metadata=meta,
        pitch_perturb_range=tcfg.pitch_perturb_range,
        pitch_perturb_prob=tcfg.pitch_perturb_prob,
        return_ref=use_perc,
    )
    val_ds = PilotShardDataset(args.pilot_dir, split="val_seen", cfg=audio_cfg, max_clips=128, metadata=meta, return_ref=use_perc)
    unseen_ds = PilotShardDataset(args.pilot_dir, split="val_unseen", cfg=audio_cfg, max_clips=128, metadata=meta)
    probe_ds = PilotShardDataset(args.pilot_dir, split="val_seen", cfg=audio_cfg, metadata=meta) if (args.monitor or args.max_steps > 8000) else None
    del meta

    base_m = ModelConfig()
    enc_name = str(args.encoder if args.encoder is not None else base_m.encoder_name)
    enc_layer = int(args.encoder_layer if args.encoder_layer is not None else base_m.encoder_layer)
    if args.do_normalize == "auto":
        pre_cfg_path = args.assets_dir / enc_name / "preprocessor_config.json"
        do_norm = bool(json.loads(pre_cfg_path.read_text(encoding="utf-8")).get("do_normalize", False)) if pre_cfg_path.is_file() else False
    else:
        do_norm = args.do_normalize == "true"
    c_norm = str(args.content_norm if args.content_norm is not None else base_m.content_norm)
    mcfg = ModelConfig(
        num_speakers=train_ds.num_speakers,
        encoder_name=enc_name,
        encoder_layer=enc_layer,
        do_normalize=do_norm,
        use_active_in=(c_norm == "active_in"),
        content_norm=c_norm,
        bottleneck_dim=int(args.bottleneck_dim if args.bottleneck_dim is not None else base_m.bottleneck_dim),
        model_dim=int(args.model_dim if args.model_dim is not None else base_m.model_dim),
        dit_layers=int(args.dit_layers if args.dit_layers is not None else base_m.dit_layers),
        num_heads=int(args.num_heads if args.num_heads is not None else base_m.num_heads),
        ffn_hidden=int(args.ffn_hidden if args.ffn_hidden is not None else base_m.ffn_hidden),
        convnext_layers=int(args.convnext_layers if args.convnext_layers is not None else base_m.convnext_layers),
        active_in_rms_db=float(args.active_in_rms_db if args.active_in_rms_db is not None else base_m.active_in_rms_db),
        spk_dropout_prob=float(args.spk_dropout_prob if args.spk_dropout_prob is not None else (0.15 if use_perc else base_m.spk_dropout_prob)),
        use_spk_norm=bool(args.spk_norm),
        use_cond_film=bool(args.cond_film),
        use_decoupled_adaln=use_dec_adaln,
        use_timbre_xattn=use_xattn,
        timbre_tokens=int(args.timbre_tokens),
        timbre_xattn_every=int(args.timbre_xattn_every),
        use_timbre_perceiver=use_perc,
        grad_checkpoint=bool(args.grad_checkpoint),
    )
    total_draws = tcfg.max_steps * tcfg.batch_size * tcfg.grad_accum
    if tcfg.sampler_mode == "hierarchical":
        sampler = HierarchicalGroupSampler(train_ds.rows, group_weights=group_weights, power=0.35, num_samples=total_draws, seed=tcfg.seed)
        grp_probs: dict[str, float] = {}
        for row, prob in zip(train_ds.rows, sampler.probs):
            grp = str(row.get("group", "speech_multi"))
            grp_probs[grp] = grp_probs.get(grp, 0.0) + float(prob)
        print(
            "HierarchicalGroupSampler effective probs: "
            + ", ".join(f"{k}={v:.4f}" for k, v in sorted(grp_probs.items(), key=lambda kv: -kv[1])),
            flush=True,
        )
    else:
        sampler = SpeakerBalancedSampler(train_ds.rows, power=0.35, num_samples=total_draws, seed=tcfg.seed)
    train_loader = torch.utils.data.DataLoader(
        train_ds,
        batch_size=tcfg.batch_size,
        sampler=sampler,
        num_workers=tcfg.num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=(tcfg.num_workers > 0),
        prefetch_factor=(4 if tcfg.num_workers > 0 else None),
    )
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=16, num_workers=2, pin_memory=True)
    unseen_loader = torch.utils.data.DataLoader(unseen_ds, batch_size=16, num_workers=2, pin_memory=True)

    extractor = MaskedHubertExtractor(args.assets_dir / mcfg.encoder_name, layer=mcfg.encoder_layer, do_normalize=mcfg.do_normalize, dtype=torch.bfloat16).to(device)
    mel_ext = BigVGANMelExtractor(audio_cfg).to(device)
    spectral = Nvc2SpectralLoss(mel_ext, spectral_mode=tcfg.spectral_mode).to(device)
    bottleneck = InvBottleneck(
        in_dim=mcfg.content_in_dim,
        bottleneck_dim=mcfg.bottleneck_dim,
        out_dim=mcfg.content_dim,
        use_bn=mcfg.use_bn_bottleneck,
    ).to(device)
    cfm = Nvc2Cfm(mcfg).to(device)
    cfm_raw = cfm
    adversary = SpeakerAdversary(bottleneck.rep_dim, mcfg.num_speakers).to(device)

    # Keep FP32 vocoder on CPU between validations to maximize training VRAM headroom on 8 GB GPUs
    if audio_cfg.vocoder_type == "pc_nsf_hifigan":
        vocoder_cpu = load_pc_nsf_hifigan_fp32(args.vocoder_dir, torch.device("cpu"))
    else:
        vocoder_cpu = load_bigvgan_fp32(args.bigvgan_repo, torch.device("cpu"))
    transfer = TransferCheck(probe_ds, args.assets_dir, extractor, mcfg, device) if probe_ds is not None else None
    del probe_ds

    print(
        f"NVC2 Pretrain | enc={mcfg.encoder_name}@L{mcfg.encoder_layer} content_norm={mcfg.content_norm} bn={mcfg.use_bn_bottleneck} "
        f"harm_comb={mcfg.use_harm_comb} spk={mcfg.num_speakers} | Nvc2Cfm={count_parameters(cfm)/1e6:.2f}M InvBN={count_parameters(bottleneck)/1e6:.2f}M",
        flush=True,
    )

    if args.init_from is not None:
        init_blob = torch.load(args.init_from, map_location="cpu", weights_only=False)
        init_mcfg = init_blob.get("model_cfg", {})
        if int(init_mcfg.get("num_speakers", -1)) != mcfg.num_speakers:
            raise ValueError(
                f"--init-from speaker mismatch: ckpt={init_mcfg.get('num_speakers')} vs dataset={mcfg.num_speakers}"
            )
        init_spks = init_blob.get("speaker_ids")
        if init_spks is not None and speaker_ids is not None and list(init_spks) != list(speaker_ids):
            raise ValueError("--init-from speaker_ids ordering does not match dataset")
        bottleneck.load_state_dict(init_blob["bottleneck"], strict=True)
        cfm_raw.load_state_dict(init_blob["cfm"], strict=True)
        print(
            f"Warm-starting weights from {args.init_from} (step={init_blob.get('step')}, freeze_bottleneck={bool(args.freeze_bottleneck)})",
            flush=True,
        )
        del init_blob

    perc_spk_head = nn.Linear(mcfg.model_dim, mcfg.num_speakers, bias=False).to(device) if mcfg.use_timbre_perceiver else None
    if args.freeze_bottleneck:
        bottleneck.eval()
        for param in bottleneck.parameters():
            param.requires_grad_(False)
        for param in adversary.parameters():
            param.requires_grad_(False)
        main_params = list(cfm_raw.parameters()) + (list(perc_spk_head.parameters()) if perc_spk_head is not None else [])
        opt_main = torch.optim.AdamW(main_params, lr=tcfg.lr, betas=(0.9, 0.99), weight_decay=tcfg.weight_decay)
        opt_adv = None
        modules = {"bottleneck": bottleneck, "cfm": cfm_raw}
        if perc_spk_head is not None:
            modules["perc_spk_head"] = perc_spk_head
        optimizers = {"main": opt_main}
    else:
        main_params = list(bottleneck.parameters()) + list(cfm_raw.parameters()) + (list(perc_spk_head.parameters()) if perc_spk_head is not None else [])
        opt_main = torch.optim.AdamW(main_params, lr=tcfg.lr, betas=(0.9, 0.99), weight_decay=tcfg.weight_decay)
        opt_adv = torch.optim.AdamW(adversary.parameters(), lr=tcfg.adv_lr, weight_decay=1e-4)
        modules = {"bottleneck": bottleneck, "cfm": cfm_raw, "adversary": adversary}
        if perc_spk_head is not None:
            modules["perc_spk_head"] = perc_spk_head
        optimizers = {"main": opt_main, "adv": opt_adv}
    ema = EMAHelper({"bottleneck": bottleneck, "cfm": cfm_raw}, decay=tcfg.ema_decay)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.out_dir / "train_log.jsonl"
    signature = {
        "audio_cfg": asdict(audio_cfg),
        "model_cfg": asdict(mcfg),
        "train_cfg": asdict(tcfg),
    }
    if args.freeze_bottleneck:
        signature["freeze_bottleneck"] = True
    if group_weights is not None:
        signature["group_weights"] = group_weights

    start_step = 0
    best_margin = -1e9
    best_safe_margin = -1e9
    lowest_to_src = 1e9
    margin_drop_streak = 0
    if args.resume:
        start_step, prev = restore_training(args.resume, signature=signature, modules=modules, optimizers=optimizers, ema=ema)
        if prev is not None:
            best_margin = prev
        # Re-seed sampler position if resuming
        sampler.start = start_step * tcfg.batch_size * tcfg.grad_accum
        train_loader = torch.utils.data.DataLoader(
            train_ds,
            batch_size=tcfg.batch_size,
            sampler=sampler,
            num_workers=tcfg.num_workers,
            pin_memory=True,
            drop_last=True,
            persistent_workers=(tcfg.num_workers > 0),
            prefetch_factor=(4 if tcfg.num_workers > 0 else None),
        )

    if args.stop_step is not None and args.stop_step <= 0:
        raise ValueError("--stop-step must be positive")
    if args.stop_step is not None and start_step >= args.stop_step:
        print(f"[NVC2] start_step={start_step} >= stop_step={args.stop_step}; nothing to do.", flush=True)
        return

    cfm_train = torch.compile(cfm_raw) if args.compile else cfm_raw
    data_iter = iter(train_loader)
    target_T = audio_cfg.crop_frames
    t_start = time.time()
    running = {
        "flow_l1": 0.0, "l_inv": 0.0, "l_var": 0.0, "cov": 0.0,
        "pcos": 0.0, "erank": 0.0, "grl_acc": 0.0, "perc_acc": 0.0, "data_ms": 0.0, "step_ms": 0.0, "n": 0, "metric_n": 0,
    }
    spec_sums: dict[str, float] = {}

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for step in range(start_step + 1, tcfg.max_steps + 1):
        t_step0 = time.perf_counter()
        if args.freeze_bottleneck:
            bottleneck.eval()
        else:
            bottleneck.train()
            adversary.train()
        cfm_raw.train()

        lr_cur = cosine_warmup_lr(step - 1, tcfg.max_steps, tcfg.warmup_steps, tcfg.lr, tcfg.min_lr)
        for g in opt_main.param_groups:
            g["lr"] = lr_cur
        if opt_adv is not None and tcfg.adv_lr_decay:
            adv_scale = 1.0 if step <= tcfg.warmup_steps else max(tcfg.min_lr / max(tcfg.lr, 1e-12), lr_cur / max(tcfg.lr, 1e-12))
            for g in opt_adv.param_groups:
                g["lr"] = tcfg.adv_lr * adv_scale
        lambd = grl_lambda_schedule(step, tcfg.grl_start_step, tcfg.grl_end_step, tcfg.grl_lambda_max)
        w_inv_cur = grl_lambda_schedule(step, tcfg.inv_start_step, tcfg.inv_end_step, tcfg.w_inv)

        opt_main.zero_grad(set_to_none=True)
        if opt_adv is not None:
            opt_adv.zero_grad(set_to_none=True)
        sample_metrics = step % 10 == 0 or step == 1

        for _ in range(tcfg.grad_accum):
            t_d0 = time.perf_counter()
            batch = next(data_iter)
            running["data_ms"] += (time.perf_counter() - t_d0) * 1000.0
            wav_44 = batch["wav_44"].to(device, non_blocking=True)
            wav_16 = batch["wav_16"].to(device, non_blocking=True)
            wav_16_ps = batch["wav_16_ps"].to(device, non_blocking=True)
            valid_44 = batch["valid_44"].to(device, non_blocking=True)
            valid_16 = batch["valid_16"].to(device, non_blocking=True)
            valid_mel = batch["valid_mel"].to(device, non_blocking=True)
            f0_100 = batch["f0_100"].to(device, non_blocking=True)
            vuv_100 = batch["vuv_100"].to(device, non_blocking=True)
            sids = batch["sid"].to(device, non_blocking=True)
            B = wav_44.shape[0]

            inject_silence_batch(wav_44, wav_16, valid_44, valid_16, valid_mel, f0_100, vuv_100, audio_cfg, tcfg.silence_prob, wav_16_ps=wav_16_ps)

            mel_target = mel_ext.normalize(mel_ext(wav_44))
            rms_norm = extract_log_rms_86hz(wav_44, audio_cfg, gain_jitter_db=6.0)
            active_rms = rms_norm > -1.8
            drop_mask = (torch.rand_like(rms_norm) < tcfg.rms_dropout_prob) & active_rms
            rms_norm = torch.where(drop_mask, torch.zeros_like(rms_norm), rms_norm)

            f0_86, vuv_86 = align_f0_vuv_to_mel(f0_100, vuv_100, target_T, valid_mel_frames=valid_mel, centered=True)
            f0_in, vuv_in = apply_f0_dropout(f0_86, vuv_86, tcfg.f0_drop_prob)
            f0_feats = encode_f0_features(f0_in, vuv_in, harmonics=mcfg.f0_harmonics)
            harm_mel = build_harmonic_mel_comb(f0_in, vuv_in, mel_ext) if mcfg.use_harm_comb else None

            pert_mask = torch.rand(B, device=device) < tcfg.perturb_prob
            gpu_ps_rng = (-tcfg.gpu_pitch_perturb, tcfg.gpu_pitch_perturb) if tcfg.gpu_pitch_perturb > 0.0 else (0.0, 0.0)
            wav_16_pert = gpu_timbre_perturb(
                wav_16_ps,
                valid_16,
                apply_mask=pert_mask,
                warp_range=(tcfg.perturb_warp_min, tcfg.perturb_warp_max),
                eq_db_range=tcfg.perturb_eq_db,
                pitch_shift_range=gpu_ps_rng,
                pitch_shift_prob=tcfg.gpu_pitch_prob,
                degrade_prob=tcfg.degrade_prob,
            )

            bn_deg_inputs = None
            if args.freeze_bottleneck:
                with torch.no_grad():
                    h50_p, m50 = extractor(wav_16_pert, valid_16)
                    h_in_p, act_p = normalize_content(h50_p, wav_16_pert, valid_16, m50, content_norm=mcfg.content_norm, rms_db_thr=mcfg.active_in_rms_db)
                    c50_p, rep_p, z_p = bottleneck(h_in_p, act_p, update_stats=False)
            else:
                if tcfg.two_view_inv:
                    wav_16_view2 = gpu_timbre_perturb(
                        wav_16,
                        valid_16,
                        apply_mask=torch.ones(B, device=device, dtype=torch.bool),
                        warp_range=(tcfg.perturb_warp_min, tcfg.perturb_warp_max),
                        eq_db_range=tcfg.perturb_eq_db,
                        pitch_shift_range=gpu_ps_rng,
                        pitch_shift_prob=tcfg.gpu_pitch_prob,
                        degrade_prob=0.0,
                    )
                else:
                    wav_16_view2 = wav_16
                h50_c, m50 = extractor(wav_16_view2, valid_16)
                h50_p, _ = extractor(wav_16_pert, valid_16)
                h_in_c, act_c = normalize_content(h50_c, wav_16_view2, valid_16, m50, content_norm=mcfg.content_norm, rms_db_thr=mcfg.active_in_rms_db)
                h_in_p, act_p = normalize_content(h50_p, wav_16_pert, valid_16, m50, content_norm=mcfg.content_norm, rms_db_thr=mcfg.active_in_rms_db)
                if tcfg.bn_degrade_prob > 0.0 and w_inv_cur > 0.0:
                    k_deg = max(1, min(B, round(B * tcfg.bn_degrade_prob)))
                    d_idx = torch.randperm(B, device=device)[:k_deg]
                    w_sub = wav_16.index_select(0, d_idx)
                    v_sub = valid_16.index_select(0, d_idx)
                    w_deg = gpu_acoustic_degrade(w_sub, v_sub)
                    h50_d, m50_d = extractor(w_deg, v_sub)
                    h_in_d, act_d = normalize_content(
                        h50_d, w_deg, v_sub, m50_d,
                        content_norm=mcfg.content_norm, rms_db_thr=mcfg.active_in_rms_db,
                    )
                    bn_deg_inputs = (d_idx, h_in_d, act_d)

                _, _, z_c = bottleneck(h_in_c, act_c, update_stats=True, noise_std=0.0)
                c50_p, rep_p, z_p = bottleneck(h_in_p, act_p, update_stats=False, noise_std=tcfg.bn_noise_std)
            c_p, mel_mask = resample_content_to_mel(c50_p, m50, target_T, valid_mel_frames=valid_mel)

            t_sample = torch.sigmoid(torch.randn(B, device=device))
            eps = torch.randn_like(mel_target)
            t_view = t_sample.view(B, 1, 1)
            x_t = (1.0 - t_view) * eps + t_view * mel_target
            u_tgt = mel_target - eps

            drop_spk = torch.rand(B, device=device) < mcfg.spk_dropout_prob
            mel_ref = None
            ref_mask = None
            if mcfg.use_timbre_perceiver:
                wav_ref = batch["wav_44_ref"].to(device, non_blocking=True)
                valid_mel_ref = batch["valid_mel_ref"].to(device, non_blocking=True)
                raw_ref = mel_ext(wav_ref)
                mel_ref = mel_ext.normalize(raw_ref)
                t_idx_r = torch.arange(mel_ref.shape[-1], device=device).unsqueeze(0)
                ref_mask = (t_idx_r < valid_mel_ref.unsqueeze(1)) & (raw_ref.amax(dim=1) > -10.5)
                sids_in = None
            else:
                sids_in = torch.where(drop_spk, torch.full_like(sids, mcfg.num_speakers), sids)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                perc_toks_in = None
                loss_perc_spk = None
                perc_acc_val = 0.0
                if mcfg.use_timbre_perceiver:
                    raw_toks = cfm_raw.timbre_perceiver(mel_ref, ref_mask=ref_mask)
                    if perc_spk_head is not None:
                        valid_ref = ref_mask.any(dim=1)
                        if bool(valid_ref.any()):
                            perc_pool = F.normalize(raw_toks[valid_ref].float().mean(dim=1), dim=-1)
                            w_norm = F.normalize(perc_spk_head.weight.float(), dim=-1)
                            logits_perc = F.linear(perc_pool, w_norm) * 16.0
                            loss_perc_spk = F.cross_entropy(logits_perc, sids[valid_ref])
                            perc_acc_val = float((logits_perc.detach().argmax(dim=-1) == sids[valid_ref]).float().mean().item())
                    null_t = cfm_raw.null_timbre_tokens.expand(B, -1, -1).to(dtype=raw_toks.dtype)
                    perc_toks_in = torch.where(drop_spk.view(B, 1, 1), null_t, raw_toks)
                v_pred = cfm_train(
                    x_t, t_sample, c_p, f0_feats, rms_norm, sids_in,
                    harm_mel=harm_mel, mask=mel_mask,
                    timbre_tokens_override=perc_toks_in,
                )

            loss_flow, raw_l1 = energy_balanced_flow_loss(
                v_pred, u_tgt, mel_mask, mel_ext.mel_centers_hz, w_mse=tcfg.w_mse, hf_lambda=tcfg.hf_weight_lambda, t=t_sample,
            )
            loss_spec, spec_terms = spectral(v_pred, u_tgt, mel_target, t_sample, mel_mask, f0_86, vuv_86)
            for sk, sv in spec_terms.items():
                spec_sums[sk] = spec_sums.get(sk, 0.0) + float(sv.item()) / tcfg.grad_accum

            perc_term = 0.15 * loss_perc_spk if loss_perc_spk is not None else 0.0
            if args.freeze_bottleneck:
                loss_inv_val = 0.0
                loss_var_val = 0.0
                off_rms = 0.0
                grl_acc = 0.0
                total_loss = (loss_flow + loss_spec + perc_term) / tcfg.grad_accum
            else:
                inv_mask = (act_c & act_p) & pert_mask.unsqueeze(1) if tcfg.inv_pert_only else (act_c & act_p)
                loss_inv = compute_invariance_loss(z_c, z_p, inv_mask)
                if bn_deg_inputs is not None:
                    d_idx, h_in_d, act_d = bn_deg_inputs
                    _, _, z_d = bottleneck(h_in_d, act_d, update_stats=False)
                    loss_inv_deg = compute_invariance_loss(
                        z_c.index_select(0, d_idx).detach(), z_d,
                        act_c.index_select(0, d_idx) & act_d,
                    )
                    loss_inv = loss_inv + 0.5 * loss_inv_deg
                loss_cov, off_rms = compute_cov_loss(rep_p, act_p)
                loss_var = compute_var_loss(rep_p, act_p)
                loss_adv, grl_acc = adversary(z_p * math.sqrt(bottleneck.rep_dim), act_p, sids, lambd=lambd)
                loss_inv_val = float(loss_inv.item())
                loss_var_val = float(loss_var.item())
                total_loss = (
                    loss_flow + loss_spec + perc_term + w_inv_cur * loss_inv + tcfg.w_cov * loss_cov + tcfg.w_var * loss_var + loss_adv
                ) / tcfg.grad_accum
            if not torch.isfinite(total_loss):
                raise RuntimeError(f"Non-finite loss at step {step}")
            total_loss.backward()

            running["flow_l1"] += float(raw_l1.item()) / tcfg.grad_accum
            running["l_inv"] += loss_inv_val / tcfg.grad_accum
            running["l_var"] += loss_var_val / tcfg.grad_accum
            running["cov"] += off_rms / tcfg.grad_accum
            if sample_metrics:
                running["pcos"] += mean_pair_cosine(z_p, act_p) / tcfg.grad_accum
                running["erank"] += effective_rank(z_p, act_p) / tcfg.grad_accum
            running["grl_acc"] += float(grl_acc) / tcfg.grad_accum
            running["perc_acc"] += float(perc_acc_val) / tcfg.grad_accum

        running["n"] += 1
        if sample_metrics:
            running["metric_n"] += 1
        torch.nn.utils.clip_grad_norm_(main_params, tcfg.grad_clip, error_if_nonfinite=True)
        opt_main.step()
        if opt_adv is not None:
            torch.nn.utils.clip_grad_norm_(adversary.parameters(), tcfg.grad_clip, error_if_nonfinite=True)
            opt_adv.step()
        ema_targets = {"cfm": cfm_raw} if args.freeze_bottleneck else {"bottleneck": bottleneck, "cfm": cfm_raw}
        ema.update(ema_targets, step=step)
        running["step_ms"] += (time.perf_counter() - t_step0) * 1000.0

        if step % tcfg.log_every == 0 or step == 1:
            n = max(1, running["n"])
            mn = max(1, running["metric_n"])
            peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
            rec = {
                "step": step,
                "elapsed_s": round(time.time() - t_start, 1),
                "lr": round(lr_cur, 7),
                "grl_lambda": round(lambd, 3),
                "w_inv": round(w_inv_cur, 3),
                "flow_l1": round(running["flow_l1"] / n, 4),
                "l_inv": round(running["l_inv"] / n, 4),
                "l_var": round(running["l_var"] / n, 4),
                "cov": round(running["cov"] / n, 4),
                "pcos": round(running["pcos"] / mn, 4),
                "erank": round(running["erank"] / mn, 1),
                "grl_acc": round(running["grl_acc"] / n, 4),
                "perc_acc": round(running["perc_acc"] / n, 4),
                "data_ms": round(running["data_ms"] / n, 1),
                "step_ms": round(running["step_ms"] / n, 1),
                "peak_vram_mb": round(float(peak_mb), 1),
                **{k: round(v / n, 5) for k, v in spec_sums.items()},
            }
            spec_sums.clear()
            running = {
                "flow_l1": 0.0, "l_inv": 0.0, "l_var": 0.0, "cov": 0.0,
                "pcos": 0.0, "erank": 0.0, "grl_acc": 0.0, "perc_acc": 0.0, "data_ms": 0.0, "step_ms": 0.0, "n": 0, "metric_n": 0,
            }
            pacc_s = f" pacc={rec['perc_acc']:.3f}" if mcfg.use_timbre_perceiver else ""
            print(
                f"[NVC2] step={step:5d}/{tcfg.max_steps} | l1={rec['flow_l1']:.4f} inv={rec['l_inv']:.4f} "
                f"cov={rec['cov']:.3f} pcos={rec['pcos']:.3f} erank={rec['erank']:.1f} grl={rec['grl_acc']:.3f}{pacc_s} "
                f"data={rec['data_ms']:.0f}ms step={rec['step_ms']:.0f}ms vram={rec['peak_vram_mb']:.0f}MB | {rec['elapsed_s']:.0f}s",
                flush=True,
            )
            with open(log_path, "a", encoding="utf-8") as lf:
                lf.write(json.dumps(rec, allow_nan=False) + "\n")

        hit_stop = args.stop_step is not None and step == args.stop_step
        validate = step % tcfg.val_every == 0 or step == tcfg.max_steps or hit_stop
        if validate:
            ema_mods = ema.copy_to({"bottleneck": bottleneck, "cfm": cfm_raw})
            voc_gpu = vocoder_cpu.to(device)
            val_stats = evaluate_val(val_loader, extractor, mel_ext, ema_mods["bottleneck"], ema_mods["cfm"], voc_gpu, audio_cfg, mcfg, device, key_prefix="val_seen")
            val_stats.update(evaluate_val(unseen_loader, extractor, mel_ext, ema_mods["bottleneck"], ema_mods["cfm"], None, audio_cfg, mcfg, device, key_prefix="val_unseen"))
            if transfer is not None:
                val_stats.update(transfer.evaluate(ema_mods["bottleneck"], ema_mods["cfm"], mel_ext, voc_gpu))
            vocoder_cpu = voc_gpu.to("cpu")
            if device.type == "cuda":
                torch.cuda.empty_cache()

            reason = check_catastrophic(val_stats, step)
            print(f"  [VAL step={step}] {val_stats}", flush=True)
            with open(log_path, "a", encoding="utf-8") as lf:
                lf.write(json.dumps({"step": step, "val": val_stats, "stop_reason": reason}, allow_nan=False) + "\n")

            ckpt = {
                "step": step,
                "audio_cfg": asdict(audio_cfg),
                "model_cfg": {**asdict(mcfg), "grad_checkpoint": False},
                "speaker_ids": speaker_ids,
                "bottleneck": ema_mods["bottleneck"].state_dict(),
                "cfm": ema_mods["cfm"].state_dict(),
                "val": val_stats,
            }
            if step % tcfg.save_every == 0 or step == tcfg.max_steps or hit_stop:
                atomic_save(ckpt, args.out_dir / f"ckpt_{step:05d}.pt")
            atomic_save(ckpt, args.out_dir / "latest.pt")

            if transfer is not None:
                cur_margin = float(val_stats["margin"])
                cur_src = float(val_stats["to_src"])
                if cur_src <= 0.22 and cur_margin > best_safe_margin:
                    best_safe_margin = cur_margin
                    atomic_save(ckpt, args.out_dir / "best_pretrain.pt")
                elif best_safe_margin < -1e8 and cur_src < lowest_to_src:
                    lowest_to_src = cur_src
                    atomic_save(ckpt, args.out_dir / "best_pretrain.pt")
                if step >= 10_000 and best_margin > 0.05 and cur_margin < best_margin - 0.05:
                    margin_drop_streak += 1
                    if margin_drop_streak >= 2 and reason is None:
                        reason = (
                            f"Late-stage margin regression at step {step}: "
                            f"margin={cur_margin:.4f} < best={best_margin:.4f} - 0.05 for {margin_drop_streak} consecutive evals"
                        )
                else:
                    margin_drop_streak = 0
                best_margin = max(best_margin, cur_margin)
            del ema_mods, ckpt

            save_training(args.out_dir / "training.pt", step=step, signature=signature, modules=modules, optimizers=optimizers, ema=ema, margin=best_margin, reason=reason)
            if on_save is not None:
                on_save()
            if reason:
                raise SystemExit(f"Aborted at step {step}: {reason}")
            if hit_stop:
                print(f"[NVC2] Reached stop_step={step}, stopping cleanly for resume.", flush=True)
                break


if __name__ == "__main__":
    main()
