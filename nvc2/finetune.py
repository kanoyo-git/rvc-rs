"""Single-artist NVC v2 finetuner: frozen InvBottleneck + native CFG null token + self-contained checkpoint."""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .bottleneck import InvBottleneck
from .checkpoint import atomic_save
from .config import AudioConfig, FinetuneConfig, ModelConfig
from .content import MaskedHubertExtractor, normalize_content, resample_content_to_mel
from .dataset import SingleArtistDataset
from .engine import EMAHelper, cosine_warmup_lr, inject_silence_batch, set_seed
from .losses import Nvc2SpectralLoss, energy_balanced_flow_loss
from .mel import BigVGANMelExtractor, build_harmonic_mel_comb, extract_log_rms_86hz
from .model import Nvc2Cfm
from .perturb import gpu_timbre_perturb
from .pitch import align_f0_vuv_to_mel, encode_f0_features
from .retrieval import build_index


def load_pretrained_for_finetune(
    pretrain_ckpt: Path,
    device: torch.device,
    *,
    grad_checkpoint: bool = False,
    load_ref_cfm: bool = False,
) -> tuple[AudioConfig, ModelConfig, InvBottleneck, Nvc2Cfm, Nvc2Cfm | None, int]:
    blob = torch.load(str(pretrain_ckpt), map_location="cpu", weights_only=False)
    audio_cfg = AudioConfig.from_dict(blob["audio_cfg"])
    pre_mcfg = ModelConfig.from_dict(blob["model_cfg"])

    bottleneck = InvBottleneck(
        in_dim=pre_mcfg.content_in_dim,
        bottleneck_dim=pre_mcfg.bottleneck_dim,
        out_dim=pre_mcfg.content_dim,
        use_bn=pre_mcfg.use_bn_bottleneck,
    )
    bottleneck.load_state_dict(blob["bottleneck"], strict=True)
    bottleneck.eval()
    for p in bottleneck.parameters():
        p.requires_grad_(False)

    ref_cfm = None
    if load_ref_cfm:
        ref_cfm = Nvc2Cfm(replace(pre_mcfg, grad_checkpoint=False))
        ref_cfm.load_state_dict(blob["cfm"], strict=True)
        ref_cfm.eval()
        for p in ref_cfm.parameters():
            p.requires_grad_(False)
        ref_cfm = ref_cfm.to(device=device, dtype=torch.bfloat16)

    ft_mcfg = replace(pre_mcfg, num_speakers=1, grad_checkpoint=grad_checkpoint)
    cfm = Nvc2Cfm(ft_mcfg)
    pre_sd = dict(blob["cfm"])
    pre_spk = pre_sd.pop("spk_emb.weight")  # [pre_num_speakers + 1, D]
    real_spk = pre_spk[: pre_mcfg.num_speakers]
    spk_mean = real_spk.mean(dim=0, keepdim=True)
    spk_mean = spk_mean * (real_spk.norm(dim=1).mean() / spk_mean.norm().clamp_min(1e-6))
    null_spk = pre_spk[pre_mcfg.num_speakers : pre_mcfg.num_speakers + 1]
    ft_spk = torch.cat([spk_mean, null_spk], dim=0)
    cfm.load_state_dict({**pre_sd, "spk_emb.weight": ft_spk}, strict=True)
    return audio_cfg, ft_mcfg, bottleneck.to(device), cfm.to(device), ref_cfm, pre_mcfg.num_speakers


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pretrain", type=Path, required=True)
    p.add_argument("--audio", type=Path, required=True)
    p.add_argument("--assets-dir", type=Path, default=Path("assets"))
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--heldout-tail-sec", type=float, default=180.0)
    p.add_argument("--v3-ft", action="store_true", help="Enable V3 finetune defaults (pitch/degrade perturb, V3 spectral, L2-SP, null CFG distill)")
    p.add_argument("--grad-checkpoint", action="store_true")
    p.add_argument("--l2sp-weight", type=float, default=None, help="Decoupled L2-SP pull strength toward pretrain weights")
    p.add_argument("--null-cfg-prob", type=float, default=None, help="Fraction of items distilling pretrain null-speaker CFG prior")
    p.add_argument("--pitch-perturb", type=float, default=None)
    p.add_argument("--pitch-perturb-prob", type=float, default=None)
    p.add_argument("--degrade-prob", type=float, default=None)
    p.add_argument("--v3-spectral", action="store_true")
    p.add_argument("--auto-steps", action="store_true")
    p.add_argument("--no-auto-steps", action="store_true")
    p.add_argument("--lr", type=float, default=None, help="Override base finetune learning rate")
    p.add_argument("--min-lr", type=float, default=None, help="Override cosine min learning rate")
    p.add_argument("--spk-lr-mult", type=float, default=None, help="Multiplier on spk_emb learning rate")
    p.add_argument("--spk-weight-decay", type=float, default=None, help="Weight decay for spk_emb parameters")
    p.add_argument("--exempt-spk-l2sp", action="store_true", help="Exclude spk_emb/spk_proj/cond_spk_film from L2-SP anchor")
    args = p.parse_args()

    v3_on = bool(args.v3_ft)
    null_cfg_p = float(args.null_cfg_prob if args.null_cfg_prob is not None else (0.12 if v3_on else 0.0))
    pitch_lim = float(args.pitch_perturb if args.pitch_perturb is not None else (4.0 if v3_on else 0.0))
    pitch_shift_range = (-pitch_lim, pitch_lim) if pitch_lim > 0 else (0.0, 0.0)
    pitch_prob = float(args.pitch_perturb_prob if args.pitch_perturb_prob is not None else (0.15 if pitch_lim > 0 else 0.0))
    deg_p = float(args.degrade_prob if args.degrade_prob is not None else (0.15 if v3_on else 0.0))
    use_gc = bool(args.grad_checkpoint or v3_on)
    use_v3_spec = bool(args.v3_spectral or v3_on)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    audio_cfg, mcfg, bottleneck, cfm, ref_cfm, ref_null_id = load_pretrained_for_finetune(
        args.pretrain, device, grad_checkpoint=use_gc, load_ref_cfm=(null_cfg_p > 0.0),
    )

    prelim_steps = int(args.max_steps if args.max_steps is not None else 2500)
    ds = SingleArtistDataset(
        args.audio,
        args.assets_dir / "rmvpe" / "rmvpe.pt",
        cfg=audio_cfg,
        heldout_tail_sec=args.heldout_tail_sec,
        epoch_samples=prelim_steps * args.batch_size * args.grad_accum + 512,
        device=device,
        pitch_perturb_range=pitch_shift_range,
        pitch_perturb_prob=pitch_prob,
    )
    train_sec = len(ds.train_wav_44) / float(audio_cfg.sr)
    use_auto_steps = (args.auto_steps or v3_on) and (not args.no_auto_steps) and (args.max_steps is None)
    if use_auto_steps:
        if train_sec <= 180.0:
            chosen_steps = 1500
        elif train_sec <= 360.0:
            chosen_steps = 2000
        else:
            chosen_steps = 2500
    else:
        chosen_steps = prelim_steps

    if args.l2sp_weight is not None:
        l2sp_w = float(args.l2sp_weight)
    elif v3_on:
        l2sp_w = 1.5 * (300.0 / max(train_sec, 60.0)) if train_sec < 300.0 else 0.5
    else:
        l2sp_w = 0.0

    ft_lr = float(args.lr) if args.lr is not None else FinetuneConfig.lr
    ft_min_lr = float(args.min_lr) if args.min_lr is not None else (ft_lr * 0.1 if args.lr is not None else FinetuneConfig.min_lr)
    ft_spk_lr_mult = float(args.spk_lr_mult) if args.spk_lr_mult is not None else FinetuneConfig.spk_lr_mult
    spk_wd = float(args.spk_weight_decay) if args.spk_weight_decay is not None else (0.0 if args.exempt_spk_l2sp else FinetuneConfig.weight_decay)

    fcfg = FinetuneConfig(
        max_steps=chosen_steps,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lr=ft_lr,
        min_lr=ft_min_lr,
        spk_lr_mult=ft_spk_lr_mult,
        heldout_tail_sec=args.heldout_tail_sec,
        perturb_prob=(0.50 if v3_on else 0.35),
        perturb_warp_range=((0.76, 1.32) if v3_on else (0.88, 1.14)),
        perturb_eq_db=(5.0 if v3_on else 4.0),
        pitch_shift_range=pitch_shift_range,
        pitch_perturb_prob=pitch_prob,
        degrade_prob=deg_p,
        v3_spectral=use_v3_spec,
        l2sp_weight=l2sp_w,
        null_cfg_prob=null_cfg_p,
        grad_checkpoint=use_gc,
    )
    set_seed(fcfg.seed)
    extractor = MaskedHubertExtractor(args.assets_dir / mcfg.encoder_name, layer=mcfg.encoder_layer, do_normalize=mcfg.do_normalize, dtype=torch.bfloat16).to(device)
    mel_ext = BigVGANMelExtractor(audio_cfg).to(device)
    spectral = Nvc2SpectralLoss(mel_ext, v3_spectral=fcfg.v3_spectral).to(device)

    voiced_f0 = ds.f0_100[ds.f0_100 > 50.0]
    target_f0_med = round(float(np.median(voiced_f0)), 2) if len(voiced_f0) > 0 else 220.0
    active_rms_vals = [
        math.sqrt(float(np.mean(ds.train_wav_44[s : s + audio_cfg.crop_samples].astype(np.float64) ** 2)) + 1e-12)
        for s in ds.active_starts
    ]
    target_active_rms = round(float(np.median(active_rms_vals)), 6) if active_rms_vals else 0.1
    print(
        f"NVC2 Finetune | train_sec={train_sec:.1f}s heldout_sec={len(ds.heldout_wav_44)/audio_cfg.sr:.1f}s "
        f"steps={fcfg.max_steps} bs={fcfg.batch_size}x{fcfg.grad_accum} lr={fcfg.lr:.2e} spk_lr_mult={fcfg.spk_lr_mult:.1f} "
        f"spk_wd={spk_wd:.2e} exempt_spk_l2sp={bool(args.exempt_spk_l2sp)} "
        f"l2sp={fcfg.l2sp_weight:.2f} null_cfg={fcfg.null_cfg_prob:.2f} "
        f"pitch=+/-{pitch_lim:.0f}st deg={fcfg.degrade_prob:.2f} | f0_med={target_f0_med:.2f}Hz active_rms={target_active_rms:.4f}",
        flush=True,
    )

    loader = DataLoader(ds, batch_size=fcfg.batch_size, shuffle=True, num_workers=fcfg.num_workers, pin_memory=True, drop_last=True)
    spk_params = [param for pname, param in cfm.named_parameters() if pname.startswith("spk_emb.")]
    other_params = [param for pname, param in cfm.named_parameters() if not pname.startswith("spk_emb.")]
    exempt_prefixes = ("spk_emb.", "spk_proj.", "cond_spk_film.") if args.exempt_spk_l2sp else ("spk_emb.",)
    anchor_pairs = (
        [(param, param.detach().to(dtype=torch.bfloat16).clone()) for pname, param in cfm.named_parameters() if not pname.startswith(exempt_prefixes)]
        if fcfg.l2sp_weight > 0.0
        else []
    )
    opt = torch.optim.AdamW(
        [{"params": spk_params, "lr": fcfg.lr * fcfg.spk_lr_mult, "lr_mult": fcfg.spk_lr_mult, "weight_decay": spk_wd},
         {"params": other_params, "lr": fcfg.lr, "lr_mult": 1.0, "weight_decay": fcfg.weight_decay}],
        betas=(0.9, 0.99),
        weight_decay=fcfg.weight_decay,
    )
    ema = EMAHelper({"cfm": cfm}, decay=fcfg.ema_decay)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.out_dir / "finetune_log.jsonl"
    data_iter = iter(loader)
    target_T = audio_cfg.crop_frames
    t_start = time.time()
    running_l1, running_n = 0.0, 0
    spec_sums: dict[str, float] = {}

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for step in range(1, fcfg.max_steps + 1):
        bottleneck.eval()
        cfm.train()
        lr_cur = cosine_warmup_lr(step - 1, fcfg.max_steps, fcfg.warmup_steps, fcfg.lr, fcfg.min_lr)
        for g in opt.param_groups:
            g["lr"] = lr_cur * g["lr_mult"]

        opt.zero_grad(set_to_none=True)
        for _ in range(fcfg.grad_accum):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                batch = next(data_iter)

            wav_44 = batch["wav_44"].to(device, non_blocking=True)
            wav_16 = batch["wav_16"].to(device, non_blocking=True)
            wav_16_ps = batch["wav_16_ps"].to(device, non_blocking=True)
            valid_44 = batch["valid_44"].to(device, non_blocking=True)
            valid_16 = batch["valid_16"].to(device, non_blocking=True)
            valid_mel = batch["valid_mel"].to(device, non_blocking=True)
            f0_100 = batch["f0_100"].to(device, non_blocking=True)
            vuv_100 = batch["vuv_100"].to(device, non_blocking=True)
            B = wav_44.shape[0]

            inject_silence_batch(wav_44, wav_16, valid_44, valid_16, valid_mel, f0_100, vuv_100, audio_cfg, fcfg.silence_prob, wav_16_ps=wav_16_ps)

            mel_target = mel_ext.normalize(mel_ext(wav_44))
            rms_norm = extract_log_rms_86hz(wav_44, audio_cfg, gain_jitter_db=4.0)
            active_rms = rms_norm > -1.8
            drop_mask = (torch.rand_like(rms_norm) < fcfg.rms_dropout_prob) & active_rms
            rms_norm = torch.where(drop_mask, torch.zeros_like(rms_norm), rms_norm)

            f0_86, vuv_86 = align_f0_vuv_to_mel(f0_100, vuv_100, target_T, valid_mel_frames=valid_mel, centered=True)
            f0_feats = encode_f0_features(f0_86, vuv_86, harmonics=mcfg.f0_harmonics)
            harm_mel = build_harmonic_mel_comb(f0_86, vuv_86, mel_ext) if mcfg.use_harm_comb else None

            pert_mask = torch.rand(B, device=device) < fcfg.perturb_prob
            wav_16_src = gpu_timbre_perturb(
                wav_16_ps,
                valid_16,
                apply_mask=pert_mask,
                warp_range=fcfg.perturb_warp_range,
                eq_db_range=fcfg.perturb_eq_db,
                pitch_shift_range=(0.0, 0.0),
                degrade_prob=fcfg.degrade_prob,
            )

            with torch.no_grad():
                h50, m50 = extractor(wav_16_src, valid_16)
                h_in, act50 = normalize_content(h50, wav_16_src, valid_16, m50, content_norm=mcfg.content_norm, rms_db_thr=mcfg.active_in_rms_db)
                c50, _, _ = bottleneck(h_in, act50)
                c_512, mel_mask = resample_content_to_mel(c50, m50, target_T, valid_mel_frames=valid_mel)

            t_sample = torch.sigmoid(torch.randn(B, device=device))
            eps = torch.randn_like(mel_target)
            t_view = t_sample.view(B, 1, 1)
            x_t = (1.0 - t_view) * eps + t_view * mel_target
            u_tgt = mel_target - eps

            sids = torch.zeros(B, device=device, dtype=torch.long)
            spec_mask = mel_mask
            if ref_cfm is not None and fcfg.null_cfg_prob > 0.0:
                null_mask = torch.rand(B, device=device) < fcfg.null_cfg_prob
                if B >= 2 and bool(null_mask.all()):
                    null_mask[0] = False
                if bool(null_mask.any()):
                    sids = torch.where(null_mask, torch.ones_like(sids), sids)
                    spec_mask = mel_mask & (~null_mask).unsqueeze(1)
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        rn_idx = torch.full((int(null_mask.sum().item()),), ref_null_id, device=device, dtype=torch.long)
                        hm_sub = harm_mel[null_mask] if harm_mel is not None else None
                        v_ref_null = ref_cfm(
                            x_t[null_mask], t_sample[null_mask], c_512[null_mask], f0_feats[null_mask],
                            rms_norm[null_mask], rn_idx, harm_mel=hm_sub, mask=mel_mask[null_mask],
                        )
                    u_tgt = u_tgt.clone()
                    u_tgt[null_mask] = v_ref_null.to(u_tgt.dtype)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                v_pred = cfm(x_t, t_sample, c_512, f0_feats, rms_norm, sids, harm_mel=harm_mel, mask=mel_mask)
            loss_flow, flow_l1 = energy_balanced_flow_loss(v_pred, u_tgt, mel_mask, mel_ext.mel_centers_hz, w_mse=0.25, hf_lambda=0.0, t=t_sample)
            loss_spec, spec_terms = spectral(v_pred, u_tgt, mel_target, t_sample, spec_mask, f0_86, vuv_86)
            loss = (loss_flow + loss_spec) / float(fcfg.grad_accum)
            for sk, sv in spec_terms.items():
                spec_sums[sk] = spec_sums.get(sk, 0.0) + float(sv.item()) / float(fcfg.grad_accum)

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite finetune loss at step {step}")
            loss.backward()
            running_l1 += float(flow_l1.item()) / float(fcfg.grad_accum)

        torch.nn.utils.clip_grad_norm_(cfm.parameters(), fcfg.grad_clip, error_if_nonfinite=True)
        opt.step()
        if anchor_pairs:
            alpha_sp = lr_cur * fcfg.l2sp_weight
            with torch.no_grad():
                for param, anc in anchor_pairs:
                    param.data.add_(anc.to(dtype=param.dtype) - param.data, alpha=alpha_sp)
        ema.update({"cfm": cfm}, step=step)

        running_n += 1

        if step % fcfg.log_every == 0 or step == 1:
            peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
            rec = {
                "step": step,
                "elapsed_s": round(time.time() - t_start, 1),
                "lr": round(lr_cur, 7),
                "flow_l1": round(running_l1 / running_n, 4),
                "peak_vram_mb": round(float(peak_mb), 1),
                **{k: round(v / running_n, 5) for k, v in spec_sums.items()},
            }
            running_l1, running_n = 0.0, 0
            spec_sums.clear()
            print(f"[NVC2 ft] step={step:4d}/{fcfg.max_steps} | l1={rec['flow_l1']:.4f} vram={rec['peak_vram_mb']:.0f}MB | {rec['elapsed_s']:.0f}s", flush=True)
            with open(log_path, "a", encoding="utf-8") as lf:
                lf.write(json.dumps(rec, allow_nan=False) + "\n")

        if step % fcfg.save_every == 0 or step == fcfg.max_steps:
            ema_mods = ema.copy_to({"cfm": cfm})
            save_mcfg = replace(mcfg, grad_checkpoint=False)
            payload = {
                "step": step,
                "audio_cfg": asdict(audio_cfg),
                "model_cfg": asdict(save_mcfg),
                "bottleneck": bottleneck.state_dict(),
                "cfm": ema_mods["cfm"].state_dict(),
                "target_f0_median_hz": target_f0_med,
                "target_active_rms": target_active_rms,
                "heldout_tail_sec": fcfg.heldout_tail_sec,
                "pretrain_path": str(args.pretrain),
                "v3_ft": bool(v3_on),
                "null_cfg_prob": float(fcfg.null_cfg_prob),
            }
            if step == fcfg.max_steps:
                payload["artist_index"] = build_index(
                    args.audio, extractor, device, audio_cfg, fcfg.heldout_tail_sec,
                    rms_db_thr=mcfg.active_in_rms_db, content_norm=mcfg.content_norm,
                )
                atomic_save(payload, args.out_dir / "artist_nvc2.pt")
            atomic_save(payload, args.out_dir / f"ft_{step:05d}.pt")
            del ema_mods


if __name__ == "__main__":
    main()
