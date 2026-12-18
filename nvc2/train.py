"""Pretrain runner for NVC v2 (ContentVec L7 + active IN + InvBottleneck + harmonic comb + EBM/spectral)."""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import torch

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
from .perturb import gpu_timbre_perturb
from .pitch import align_f0_vuv_to_mel, encode_f0_features
from .model import Nvc2Cfm
from .validation import TransferCheck, check_catastrophic
from .vocoder import decode_pc_nsf_fp32, load_pc_nsf_hifigan_fp32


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
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            v_pred = cfm(x_t, t_val, c_p, f0_feats, rms_norm, sids, harm_mel=harm_mel, mask=mel_mask)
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
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            mel_s = cfm.sample(
                c_s_mel,
                encode_f0_features(f0_s, vuv_s, harmonics=mcfg.f0_harmonics),
                rms_s,
                torch.zeros(1, device=device, dtype=torch.long),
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
    p.add_argument("--model-dim", type=int, default=None)
    p.add_argument("--dit-layers", type=int, default=None)
    p.add_argument("--num-heads", type=int, default=None)
    p.add_argument("--ffn-hidden", type=int, default=None)
    p.add_argument("--convnext-layers", type=int, default=None)
    p.add_argument("--spk-norm", action="store_true")
    p.add_argument("--cond-film", action="store_true")
    p.add_argument("--grad-checkpoint", action="store_true")
    p.add_argument("--active-in-rms-db", type=float, default=None)
    p.add_argument("--v3-spectral", action="store_true")
    p.add_argument("--spectral-mode", choices=["v2", "v25", "v3"], default=None)
    p.add_argument("--pitch-perturb", type=float, default=None, help="Max +/- semitones for Praat PSOLA pitch perturb")
    p.add_argument("--pitch-perturb-prob", type=float, default=None)
    p.add_argument("--degrade-prob", type=float, default=None)
    p.add_argument("--w-inv", type=float, default=None)
    p.add_argument("--grl-lambda-max", type=float, default=None)
    p.add_argument("--sampler", choices=["speaker", "hierarchical"], default=None)
    args = p.parse_args(argv)
    if args.init_from is not None and args.resume is not None:
        raise ValueError("--init-from and --resume are mutually exclusive")

    if args.deterministic:
        torch.use_deterministic_algorithms(True)
    else:
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = True
    audio_cfg = load_audio_cfg(args.mel_stats)
    v3_on = bool(args.v3)
    spec_mode = args.spectral_mode if args.spectral_mode is not None else ("v3" if (v3_on or args.v3_spectral) else "v2")
    pitch_lim = float(args.pitch_perturb if args.pitch_perturb is not None else (4.0 if v3_on else 0.0))
    pitch_prob = float(args.pitch_perturb_prob if args.pitch_perturb_prob is not None else (0.15 if pitch_lim > 0.0 else 0.0))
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
        perturb_prob=(0.75 if v3_on else TrainConfig().perturb_prob),
        v3_spectral=(spec_mode == "v3"),
        spectral_mode=spec_mode,
        pitch_perturb_range=(-pitch_lim, pitch_lim) if pitch_lim > 0 else (0.0, 0.0),
        pitch_perturb_prob=pitch_prob,
        degrade_prob=float(args.degrade_prob if args.degrade_prob is not None else (0.10 if v3_on else 0.0)),
        w_inv=float(args.w_inv if args.w_inv is not None else 0.35),
        grl_lambda_max=float(args.grl_lambda_max if args.grl_lambda_max is not None else 0.40),
        sampler_mode=str(args.sampler if args.sampler is not None else ("hierarchical" if v3_on else "speaker")),
    ).scaled_schedules()
    set_seed(tcfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    meta = json.loads((args.pilot_dir / "pilot_index.json").read_text(encoding="utf-8"))
    speaker_ids = meta.get("speaker_ids")
    train_ds = PilotShardDataset(
        args.pilot_dir,
        split="train",
        cfg=audio_cfg,
        metadata=meta,
        pitch_perturb_range=tcfg.pitch_perturb_range,
        pitch_perturb_prob=tcfg.pitch_perturb_prob,
    )
    val_ds = PilotShardDataset(args.pilot_dir, split="val_seen", cfg=audio_cfg, max_clips=128, metadata=meta)
    unseen_ds = PilotShardDataset(args.pilot_dir, split="val_unseen", cfg=audio_cfg, max_clips=128, metadata=meta)
    probe_ds = PilotShardDataset(args.pilot_dir, split="val_seen", cfg=audio_cfg, metadata=meta) if (args.monitor or args.max_steps > 8000) else None
    del meta

    base_m = ModelConfig()
    mcfg = ModelConfig(
        num_speakers=train_ds.num_speakers,
        model_dim=int(args.model_dim if args.model_dim is not None else base_m.model_dim),
        dit_layers=int(args.dit_layers if args.dit_layers is not None else base_m.dit_layers),
        num_heads=int(args.num_heads if args.num_heads is not None else base_m.num_heads),
        ffn_hidden=int(args.ffn_hidden if args.ffn_hidden is not None else base_m.ffn_hidden),
        convnext_layers=int(args.convnext_layers if args.convnext_layers is not None else base_m.convnext_layers),
        active_in_rms_db=float(args.active_in_rms_db if args.active_in_rms_db is not None else base_m.active_in_rms_db),
        use_spk_norm=bool(args.spk_norm),
        use_cond_film=bool(args.cond_film),
        grad_checkpoint=bool(args.grad_checkpoint),
    )
    total_draws = tcfg.max_steps * tcfg.batch_size * tcfg.grad_accum
    if tcfg.sampler_mode == "hierarchical":
        sampler = HierarchicalGroupSampler(train_ds.rows, power=0.35, num_samples=total_draws, seed=tcfg.seed)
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

    if args.freeze_bottleneck:
        bottleneck.eval()
        for param in bottleneck.parameters():
            param.requires_grad_(False)
        for param in adversary.parameters():
            param.requires_grad_(False)
        main_params = list(cfm_raw.parameters())
        opt_main = torch.optim.AdamW(main_params, lr=tcfg.lr, betas=(0.9, 0.99), weight_decay=tcfg.weight_decay)
        opt_adv = None
        modules = {"bottleneck": bottleneck, "cfm": cfm_raw}
        optimizers = {"main": opt_main}
    else:
        main_params = list(bottleneck.parameters()) + list(cfm_raw.parameters())
        opt_main = torch.optim.AdamW(main_params, lr=tcfg.lr, betas=(0.9, 0.99), weight_decay=tcfg.weight_decay)
        opt_adv = torch.optim.AdamW(adversary.parameters(), lr=tcfg.adv_lr, weight_decay=1e-4)
        modules = {"bottleneck": bottleneck, "cfm": cfm_raw, "adversary": adversary}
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

    start_step = 0
    best_margin = -1e9
    best_safe_margin = -1e9
    lowest_to_src = 1e9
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

    cfm_train = torch.compile(cfm_raw) if args.compile else cfm_raw
    data_iter = iter(train_loader)
    target_T = audio_cfg.crop_frames
    t_start = time.time()
    running = {
        "flow_l1": 0.0, "l_inv": 0.0, "l_var": 0.0, "cov": 0.0,
        "pcos": 0.0, "erank": 0.0, "grl_acc": 0.0, "data_ms": 0.0, "step_ms": 0.0, "n": 0, "metric_n": 0,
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
            f0_feats = encode_f0_features(f0_86, vuv_86, harmonics=mcfg.f0_harmonics)
            harm_mel = build_harmonic_mel_comb(f0_86, vuv_86, mel_ext) if mcfg.use_harm_comb else None

            pert_mask = torch.rand(B, device=device) < tcfg.perturb_prob
            wav_16_pert = gpu_timbre_perturb(
                wav_16_ps,
                valid_16,
                apply_mask=pert_mask,
                warp_range=(0.78, 1.28),
                pitch_shift_range=(0.0, 0.0),
                degrade_prob=tcfg.degrade_prob,
            )

            if args.freeze_bottleneck:
                with torch.no_grad():
                    h50_p, m50 = extractor(wav_16_pert, valid_16)
                    h_in_p, act_p = normalize_content(h50_p, wav_16_pert, valid_16, m50, content_norm=mcfg.content_norm, rms_db_thr=mcfg.active_in_rms_db)
                    c50_p, rep_p, z_p = bottleneck(h_in_p, act_p, update_stats=False)
            else:
                wav_16_cat = torch.cat([wav_16, wav_16_pert], dim=0)
                v16_cat = torch.cat([valid_16, valid_16], dim=0)
                h50_cat, m50_cat = extractor(wav_16_cat, v16_cat)
                h50_c, h50_p = h50_cat[:B], h50_cat[B:]
                m50 = m50_cat[:B]
                h_in_c, act_c = normalize_content(h50_c, wav_16, valid_16, m50, content_norm=mcfg.content_norm, rms_db_thr=mcfg.active_in_rms_db)
                h_in_p, act_p = normalize_content(h50_p, wav_16_pert, valid_16, m50, content_norm=mcfg.content_norm, rms_db_thr=mcfg.active_in_rms_db)

                _, _, z_c = bottleneck(h_in_c, act_c, update_stats=True)
                c50_p, rep_p, z_p = bottleneck(h_in_p, act_p, update_stats=False)
            c_p, mel_mask = resample_content_to_mel(c50_p, m50, target_T, valid_mel_frames=valid_mel)

            t_sample = torch.sigmoid(torch.randn(B, device=device))
            eps = torch.randn_like(mel_target)
            t_view = t_sample.view(B, 1, 1)
            x_t = (1.0 - t_view) * eps + t_view * mel_target
            u_tgt = mel_target - eps

            drop_spk = torch.rand(B, device=device) < mcfg.spk_dropout_prob
            sids_in = torch.where(drop_spk, torch.full_like(sids, mcfg.num_speakers), sids)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                v_pred = cfm_train(x_t, t_sample, c_p, f0_feats, rms_norm, sids_in, harm_mel=harm_mel, mask=mel_mask)

            loss_flow, raw_l1 = energy_balanced_flow_loss(
                v_pred, u_tgt, mel_mask, mel_ext.mel_centers_hz, w_mse=tcfg.w_mse, hf_lambda=tcfg.hf_weight_lambda, t=t_sample,
            )
            loss_spec, spec_terms = spectral(v_pred, u_tgt, mel_target, t_sample, mel_mask, f0_86, vuv_86)
            for sk, sv in spec_terms.items():
                spec_sums[sk] = spec_sums.get(sk, 0.0) + float(sv.item()) / tcfg.grad_accum

            if args.freeze_bottleneck:
                loss_inv_val = 0.0
                loss_var_val = 0.0
                off_rms = 0.0
                grl_acc = 0.0
                total_loss = (loss_flow + loss_spec) / tcfg.grad_accum
            else:
                loss_inv = compute_invariance_loss(z_c, z_p, act_c & act_p)
                loss_cov, off_rms = compute_cov_loss(rep_p, act_p)
                loss_var = compute_var_loss(rep_p, act_p)
                loss_adv, grl_acc = adversary(z_p * math.sqrt(bottleneck.rep_dim), act_p, sids, lambd=lambd)
                loss_inv_val = float(loss_inv.item())
                loss_var_val = float(loss_var.item())
                total_loss = (
                    loss_flow + loss_spec + w_inv_cur * loss_inv + tcfg.w_cov * loss_cov + tcfg.w_var * loss_var + loss_adv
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
                "data_ms": round(running["data_ms"] / n, 1),
                "step_ms": round(running["step_ms"] / n, 1),
                "peak_vram_mb": round(float(peak_mb), 1),
                **{k: round(v / n, 5) for k, v in spec_sums.items()},
            }
            spec_sums.clear()
            running = {
                "flow_l1": 0.0, "l_inv": 0.0, "l_var": 0.0, "cov": 0.0,
                "pcos": 0.0, "erank": 0.0, "grl_acc": 0.0, "data_ms": 0.0, "step_ms": 0.0, "n": 0, "metric_n": 0,
            }
            print(
                f"[NVC2] step={step:5d}/{tcfg.max_steps} | l1={rec['flow_l1']:.4f} inv={rec['l_inv']:.4f} "
                f"cov={rec['cov']:.3f} pcos={rec['pcos']:.3f} erank={rec['erank']:.1f} grl={rec['grl_acc']:.3f} "
                f"data={rec['data_ms']:.0f}ms step={rec['step_ms']:.0f}ms vram={rec['peak_vram_mb']:.0f}MB | {rec['elapsed_s']:.0f}s",
                flush=True,
            )
            with open(log_path, "a", encoding="utf-8") as lf:
                lf.write(json.dumps(rec, allow_nan=False) + "\n")

        validate = step % tcfg.val_every == 0 or step == tcfg.max_steps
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
            if step % tcfg.save_every == 0 or step == tcfg.max_steps:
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
                best_margin = max(best_margin, cur_margin)
            del ema_mods, ckpt

            save_training(args.out_dir / "training.pt", step=step, signature=signature, modules=modules, optimizers=optimizers, ema=ema, margin=best_margin, reason=reason)
            if on_save is not None:
                on_save()
            if reason:
                raise SystemExit(f"Aborted at step {step}: {reason}")


if __name__ == "__main__":
    main()
