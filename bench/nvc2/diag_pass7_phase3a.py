"""Phase 3A zero-retrain diagnostics for Pass 7: F0 lag/decomp, fair Pass 6 baseline, mel bias, and pretrain-ref CFG sweep."""

from __future__ import annotations

import gc
import json
import math
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
import torch
import torch.nn.functional as F

from nvc2.config import AudioConfig, ModelConfig
from nvc2.content import active_instance_norm, resample_content_to_mel
from nvc2.engine import decode_bigvgan_context_trim
from nvc2.infer import Nvc2Pipeline
from nvc2.mel import BigVGANMelExtractor, build_harmonic_mel_comb, extract_log_rms_86hz
from nvc2.model import Nvc2Cfm
from nvc2.pitch import align_f0_vuv_to_mel, encode_f0_features
from rvc_cfm.infer import RvcCfmPipeline
from rvc_cfm.scripts.stage1_eval import active_6s_segments
from scripts.diag_metrics import DiagnosticEvaluator, compare_hiss, summarize_results
from scripts.diag_pass6_bottlenecks import MAIN_TRACKS, SR, load_track_30s

MEL_BANDS_HZ = (
    ("0_1k", 0.0, 1000.0),
    ("1_4k", 1000.0, 4000.0),
    ("4_6k", 4000.0, 6000.0),
    ("6_8k", 6000.0, 8000.0),
    ("8_12k", 8000.0, 12000.0),
    ("12_16k", 12000.0, 16000.0),
    ("16_22k", 16000.0, 22100.0),
)


def band_masks(centers_hz: np.ndarray) -> dict[str, np.ndarray]:
    return {name: (centers_hz >= lo) & (centers_hz < hi) for name, lo, hi in MEL_BANDS_HZ}


def summarize_vec_by_bands(vec_128: np.ndarray, masks: dict[str, np.ndarray]) -> dict[str, float]:
    return {name: round(float(np.mean(vec_128[m])), 4) for name, m in masks.items() if np.any(m)}


def compute_rms_db_frames(wav_44: torch.Tensor, cfg: AudioConfig) -> torch.Tensor:
    pad = (cfg.win_size - cfg.hop_size) // 2
    y = F.pad(wav_44.float().unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)
    frames = y.unfold(dimension=-1, size=cfg.win_size, step=cfg.hop_size)
    return 10.0 * torch.log10(frames.square().mean(dim=-1) + 1e-10)


def f0_lag_and_decomposition(ev: DiagnosticEvaluator, refs: dict[str, dict]) -> dict:
    model_dirs = {
        "copysynth": Path("eval/diag_pass7/copysynth"),
        "B0_cos_early": Path("eval/diag_pass7/B0_baseline_8_cos_early"),
        "B1_packaged": Path("eval/diag_pass7/B1_baseline_8_packaged"),
        "P7_pure_dry": Path("eval/nvc2_pass7/P7_pure_dry"),
        "P7_freq_cfg_ret": Path("eval/nvc2_pass7/P7_freq_cfg_ret"),
    }
    lags = [-3, -2, -1, 0, 1, 2, 3]
    out = {}

    for mname, mdir in model_dirs.items():
        track_pairs = []
        for tname, _ in MAIN_TRACKS:
            wp = mdir / f"{tname}_30s.wav"
            w, sr = sf.read(str(wp), dtype="float32")
            if w.ndim > 1:
                w = w.mean(axis=1)
            if sr != SR:
                w = soxr.resample(w, sr, SR, quality="HQ").astype(np.float32)
            fo = ev.extract_f0_100hz(w)
            fs = refs[tname]["f0_src"]
            track_pairs.append((fs, fo))

        def eval_at_lag(lag: int) -> dict:
            per_track_med = []
            all_err = []
            stat_abs = []
            trans_abs = []
            for fs, fo in track_pairs:
                fo_s = fo[max(0, lag) :]
                fs_s = fs[max(0, -lag) :]
                nf = min(len(fs_s), len(fo_s))
                fs_s, fo_s = fs_s[:nf], fo_s[:nf]
                both = (fs_s > 0.0) & (fo_s > 0.0)
                if np.any(both):
                    err = 1200.0 * np.log2(fo_s[both] / fs_s[both])
                    per_track_med.append(float(np.median(np.abs(err))))
                    all_err.append(err)
                prev_v = (fs_s[:-1] > 0.0) & (fs_s[1:] > 0.0) & (fo_s[1:] > 0.0)
                if np.any(prev_v):
                    step_c = np.abs(1200.0 * np.log2(fs_s[1:][prev_v] / fs_s[:-1][prev_v]))
                    err_t = np.abs(1200.0 * np.log2(fo_s[1:][prev_v] / fs_s[1:][prev_v]))
                    sm = step_c < 20.0
                    tm = ~sm
                    if np.any(sm):
                        stat_abs.append(err_t[sm])
                    if np.any(tm):
                        trans_abs.append(err_t[tm])

            pooled = np.concatenate(all_err) if all_err else np.zeros(1, dtype=np.float32)
            abs_p = np.abs(pooled)
            st_p = np.concatenate(stat_abs) if stat_abs else np.zeros(1, dtype=np.float32)
            tr_p = np.concatenate(trans_abs) if trans_abs else np.zeros(1, dtype=np.float32)
            return {
                "mean_track_med_abs_cents": round(float(np.mean(per_track_med)), 4),
                "median_abs_cents": round(float(np.median(abs_p)), 4),
                "signed_median_cents": round(float(np.median(pooled)), 4),
                "iqr_cents": round(float(np.percentile(pooled, 75) - np.percentile(pooled, 25)), 4),
                "iqr_abs_cents": round(float(np.percentile(abs_p, 75) - np.percentile(abs_p, 25)), 4),
                "stationary_cents": round(float(np.median(st_p)), 4),
                "transition_cents": round(float(np.median(tr_p)), 4),
                "n_voiced": int(len(pooled)),
                "n_stationary": int(len(st_p)),
                "n_transition": int(len(tr_p)),
            }

        lag_curve = {}
        best_lag = 0
        best_val = 1e9
        lag0_info = None
        best_info = None
        for lag in lags:
            info = eval_at_lag(lag)
            lag_curve[str(lag)] = info["mean_track_med_abs_cents"]
            if lag == 0:
                lag0_info = info
            if info["mean_track_med_abs_cents"] < best_val:
                best_val = info["mean_track_med_abs_cents"]
                best_lag = lag
                best_info = info

        out[mname] = {
            "lag_curve_cents": lag_curve,
            "best_lag_frames_10ms": best_lag,
            "lag0": lag0_info,
            "best_lag": best_info,
        }
    return out


def compute_lovern_mel_stats(lov_train: np.ndarray, mel_ext: BigVGANMelExtractor, cfg: AudioConfig, device: torch.device) -> dict:
    hop = cfg.hop_size
    n_crop = cfg.crop_samples
    n_chunks = len(lov_train) // n_crop
    trimmed = lov_train[: n_chunks * n_crop].reshape(n_chunks, n_crop)
    sum_128 = torch.zeros(128, dtype=torch.float64, device=device)
    sq_128 = torch.zeros(128, dtype=torch.float64, device=device)
    active_frames = 0
    total_frames = 0
    with torch.no_grad():
        for i in range(0, n_chunks, 16):
            batch = torch.from_numpy(trimmed[i : i + 16]).to(device)
            mel = mel_ext(batch)
            rms_db = compute_rms_db_frames(batch, cfg)
            t_use = min(mel.shape[-1], rms_db.shape[-1])
            act = rms_db[:, :t_use] > -55.0
            total_frames += int(batch.shape[0] * t_use)
            active_frames += int(act.sum().item())
            sel = mel[:, :, :t_use].permute(0, 2, 1)[act].to(torch.float64)
            if sel.numel():
                sum_128 += sel.sum(dim=0)
                sq_128 += sel.square().sum(dim=0)

    mean = (sum_128 / max(1, active_frames)).cpu().numpy()
    var = np.maximum((sq_128 / max(1, active_frames)).cpu().numpy() - mean ** 2, 1e-8)
    std = np.sqrt(var)

    pilot_stats = json.loads(Path("pilot_data/nvc2_mel_stats.json").read_text(encoding="utf-8"))
    p_mean = np.array(pilot_stats["mean_128"], dtype=np.float64)
    p_std = np.array(pilot_stats["std_128"], dtype=np.float64)
    centers = mel_ext.mel_centers_hz.detach().cpu().numpy()
    masks = band_masks(centers)

    return {
        "lovern_n_active_frames": active_frames,
        "lovern_n_total_frames": total_frames,
        "lovern_band_mean": summarize_vec_by_bands(mean, masks),
        "pilot_band_mean": summarize_vec_by_bands(p_mean, masks),
        "lovern_minus_pilot_mean_logmel": summarize_vec_by_bands(mean - p_mean, masks),
        "lovern_minus_pilot_mean_db": summarize_vec_by_bands((mean - p_mean) * (20.0 / math.log(10.0)), masks),
        "lovern_band_std": summarize_vec_by_bands(std, masks),
        "pilot_band_std": summarize_vec_by_bands(p_std, masks),
        "lovern_over_pilot_std_ratio": summarize_vec_by_bands(std / np.maximum(p_std, 1e-6), masks),
    }


@torch.no_grad()
def compute_mel_bias_db(
    pairs_src_gen: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    mel_ext: BigVGANMelExtractor,
    cfg: AudioConfig,
    device: torch.device,
) -> dict[str, float]:
    """Mean (gen - src) in physical dB on voiced active frames (f0_src_86 > 60 & rms_db_src > -55)."""
    centers = mel_ext.mel_centers_hz.detach().cpu().numpy()
    masks = band_masks(centers)
    sum_128 = torch.zeros(128, dtype=torch.float64, device=device)
    count = 0
    scale_db = 20.0 / math.log(10.0)

    for src_w, gen_w, f0_src_100 in pairs_src_gen:
        n = min(len(src_w), len(gen_w))
        s_t = torch.from_numpy(src_w[:n].astype(np.float32)).to(device)
        g_t = torch.from_numpy(gen_w[:n].astype(np.float32)).to(device)
        mel_s = mel_ext(s_t)
        mel_g = mel_ext(g_t)
        rms_db = compute_rms_db_frames(s_t.unsqueeze(0), cfg)[0]
        t_use = min(mel_s.shape[-1], mel_g.shape[-1], rms_db.shape[-1])
        f0_t = torch.from_numpy(f0_src_100.astype(np.float32)).to(device)
        f0_86, _ = align_f0_vuv_to_mel(f0_t, (f0_t > 30.0).float(), t_use, centered=True)
        vm = (f0_86 > 60.0) & (rms_db[:t_use] > -55.0)
        if bool(vm.any()):
            diff = (mel_g[:, :t_use] - mel_s[:, :t_use]).transpose(0, 1)[vm].to(torch.float64)
            sum_128 += diff.sum(dim=0)
            count += int(diff.shape[0])

    mean_db = (sum_128 / max(1, count)).cpu().numpy() * scale_db
    return {
        "n_voiced_active_frames": count,
        **summarize_vec_by_bands(mean_db, masks),
    }


def eval_self_recon(
    segs_orig: list[np.ndarray],
    segs_gen: list[np.ndarray],
    ev: DiagnosticEvaluator,
) -> dict:
    to_tgt = []
    to_orig = []
    hiss_reps = []
    for orig, gen in zip(segs_orig, segs_gen):
        n = min(len(orig), len(gen))
        o_w, g_w = orig[:n].astype(np.float32), gen[:n].astype(np.float32)
        emb_g = ev.embed(g_w)
        emb_o = ev.embed(o_w)
        to_tgt.append(round(float(np.dot(emb_g, ev.tgt_centroid)), 4))
        to_orig.append(round(float(np.dot(emb_g, emb_o)), 4))
        hiss_reps.append(compare_hiss(o_w, g_w, ref_wav=o_w, sr=SR))

    hiss_agg = {}
    for cls in ("vowel", "sibilant", "breath", "pause"):
        f_vecs = [r["classes"][cls]["floor_delta_db"] for r in hiss_reps if r["classes"][cls].get("frames", 0) > 0 and "floor_delta_db" in r["classes"][cls]]
        b_vecs = [r["classes"][cls]["band_delta_db"] for r in hiss_reps if r["classes"][cls].get("frames", 0) > 0 and "band_delta_db" in r["classes"][cls]]
        hiss_agg[cls] = {
            "total_frames": int(sum(r["classes"][cls].get("frames", 0) for r in hiss_reps)),
            "mean_floor_delta_db": [round(float(x), 3) for x in np.mean(f_vecs, axis=0)] if f_vecs else None,
            "mean_band_delta_db": [round(float(x), 3) for x in np.mean(b_vecs, axis=0)] if b_vecs else None,
        }
    return {
        "ecapa_tgt_scores": to_tgt,
        "ecapa_tgt_mean": round(float(np.mean(to_tgt)), 4),
        "ecapa_orig_scores": to_orig,
        "ecapa_orig_mean": round(float(np.mean(to_orig)), 4),
        "hiss_py": hiss_agg,
    }


def compact_summary(s: dict) -> dict:
    hiss = {
        cls: {
            "floor": s["hiss_py"][cls]["mean_floor_delta_db"],
            "band": s["hiss_py"][cls]["mean_band_delta_db"],
        }
        for cls in ("vowel", "sibilant", "breath", "pause")
    }
    return {
        **{k: v for k, v in s.items() if k != "hiss_py"},
        "hiss_py": hiss,
    }


@torch.no_grad()
def nvc2_sample_flex(
    cfm: Nvc2Cfm,
    content_512: torch.Tensor,
    f0_feats: torch.Tensor,
    rms_norm: torch.Tensor,
    spk_id: torch.Tensor,
    harm_mel: torch.Tensor | None,
    *,
    steps: int,
    schedule: str,
    method: str = "midpoint",
    seed: int = 42,
    temperature: float | torch.Tensor = 1.0,
    ref_mode: str = "none",
    ref_cfm: Nvc2Cfm | None = None,
    cfg_scale: float | torch.Tensor = 0.0,
) -> torch.Tensor:
    cond = cfm.encode_condition(content_512, f0_feats, rms_norm)
    B, T, _ = cond.shape
    is_vec_cfg = isinstance(cfg_scale, torch.Tensor)
    has_cfg = (bool((cfg_scale != 0).any().item()) if is_vec_cfg else bool(cfg_scale)) and ref_mode != "none"
    g_tensor = cfg_scale.to(device=cond.device, dtype=cond.dtype) if is_vec_cfg else float(cfg_scale)

    null_id = torch.full((B,), cfm.cfg.num_speakers, device=cond.device, dtype=torch.long) if (has_cfg and ref_mode == "null_spk") else None
    cond_ref = ref_cfm.encode_condition(content_512, f0_feats, rms_norm) if (has_cfg and ref_mode == "pretrain_ref") else None

    def velocity(state: torch.Tensor, t_vec: torch.Tensor) -> torch.Tensor:
        v_cond = cfm.forward_with_cond(state, t_vec, cond, spk_id, harm_mel=harm_mel)
        if not has_cfg:
            return v_cond
        if ref_mode == "null_spk":
            v_uncond = cfm.forward_with_cond(state, t_vec, cond, null_id, harm_mel=harm_mel)
        elif ref_mode == "pretrain_ref":
            v_uncond = ref_cfm.forward_with_cond(state, t_vec, cond_ref, None, harm_mel=harm_mel)
        else:
            raise ValueError(f"Unknown ref_mode {ref_mode}")
        return v_cond + g_tensor * (v_cond - v_uncond)

    gen = torch.Generator(device=cond.device).manual_seed(seed)
    x = torch.randn((B, cfm.cfg.n_mels, T), device=cond.device, dtype=cond.dtype, generator=gen)
    if isinstance(temperature, torch.Tensor):
        x = x * temperature.to(device=x.device, dtype=x.dtype)
    elif temperature != 1.0:
        x = x * float(temperature)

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


@torch.no_grad()
def convert_nvc2_flex(
    pipe: Nvc2Pipeline,
    wav_in: np.ndarray,
    *,
    steps: int,
    schedule: str,
    retrieval_rate: float,
    temperature: float | torch.Tensor,
    ref_mode: str,
    ref_cfm: Nvc2Cfm | None,
    cfg_scale: float | torch.Tensor,
    seed: int = 42,
) -> np.ndarray:
    wav_44 = wav_in.astype(np.float32)
    orig_len = len(wav_44)
    if pipe.target_active_rms > 0.01 and orig_len > 0:
        win_n = max(1, pipe.audio_cfg.sr // 2)
        wins = [wav_44[i : i + win_n] for i in range(0, orig_len - win_n + 1, win_n)] if orig_len >= win_n else [wav_44]
        active_rms = [float(np.sqrt(np.mean(w.astype(np.float64) ** 2))) for w in wins if float(np.sqrt(np.mean(w.astype(np.float64) ** 2))) > 0.0056]
        if active_rms:
            g = max(0.25, min(4.0, pipe.target_active_rms / float(np.median(active_rms))))
            pk = float(np.max(np.abs(wav_44)))
            if pk > 1e-6:
                g = min(g, 0.98 / pk)
            wav_44 = (wav_44 * g).astype(np.float32)

    hop = pipe.audio_cfg.hop_size
    rem = orig_len % hop
    if rem > 0:
        wav_44 = np.pad(wav_44, (0, hop - rem))

    chunk_frames = round(6.0 * pipe.audio_cfg.sr / hop)
    ov_frames = round(1.0 * pipe.audio_cfg.sr / hop)
    chunk_samp = chunk_frames * hop
    stride_samp = (chunk_frames - ov_frames) * hop
    total_frames = max(1, len(wav_44) // hop)

    mel_accum = torch.zeros((pipe.audio_cfg.n_mels, total_frames), device=pipe.device, dtype=torch.float32)
    mel_w = torch.zeros((1, total_frames), device=pipe.device, dtype=torch.float32)
    spk_t = torch.tensor([0], device=pipe.device, dtype=torch.long)

    pos = 0
    chunk_idx = 0
    while pos < len(wav_44):
        end = min(len(wav_44), pos + chunk_samp)
        seg_44 = wav_44[pos:end]
        n_frames = len(seg_44) // hop
        min_tail = 8 * hop
        if len(seg_44) < min_tail:
            seg_44 = np.pad(seg_44, (0, min_tail - len(seg_44)))
            n_frames = len(seg_44) // hop

        seg_16 = soxr.resample(seg_44, pipe.audio_cfg.sr, pipe.audio_cfg.analysis_sr, quality="HQ").astype(np.float32)
        f0_100, vuv_100 = pipe.rmvpe(torch.from_numpy(seg_16).to(pipe.device))
        f0_86, vuv_86 = align_f0_vuv_to_mel(f0_100.unsqueeze(0), vuv_100.unsqueeze(0), n_frames, centered=True)
        f0_feats = encode_f0_features(f0_86, vuv_86, harmonics=pipe.model_cfg.f0_harmonics)
        harm_mel = build_harmonic_mel_comb(f0_86, vuv_86, pipe.mel_ext) if pipe.model_cfg.use_harm_comb else None
        rms_norm = extract_log_rms_86hz(torch.from_numpy(seg_44).to(pipe.device), pipe.audio_cfg).unsqueeze(0)

        w16_t = torch.from_numpy(seg_16).to(pipe.device).unsqueeze(0)
        len16 = torch.tensor([len(seg_16)], device=pipe.device, dtype=torch.long)
        h50, m50 = pipe.extractor(w16_t, len16)
        h_in, act50 = active_instance_norm(h50, w16_t, len16, m50, rms_db_thr=pipe.model_cfg.active_in_rms_db) if pipe.model_cfg.use_active_in else (h50, m50)
        if retrieval_rate > 0.0 and pipe.index is not None:
            h_in = pipe.index.mix(h_in, retrieval_rate, act_mask=act50)
        c50, _, _ = pipe.bottleneck(h_in, act50)
        c_512, _ = resample_content_to_mel(c50, m50, n_frames)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=pipe.device.type == "cuda"):
            pred_mel = nvc2_sample_flex(
                pipe.cfm,
                c_512,
                f0_feats,
                rms_norm,
                spk_t,
                harm_mel,
                steps=steps,
                schedule=schedule,
                seed=seed + chunk_idx,
                temperature=temperature,
                ref_mode=ref_mode,
                ref_cfm=ref_cfm,
                cfg_scale=cfg_scale,
            )
        pred_log_mel = pipe.mel_ext.denormalize(pred_mel.float()).squeeze(0)

        f_start = pos // hop
        f_end = min(total_frames, f_start + pred_log_mel.shape[-1])
        use_f = f_end - f_start
        w_f = torch.ones(use_f, device=pipe.device, dtype=torch.float32)
        fade_f = min(ov_frames, use_f // 2)
        if pos > 0 and fade_f > 0:
            w_f[:fade_f] = torch.sin(torch.linspace(0.0, 0.5 * math.pi, fade_f, device=pipe.device)) ** 2
        if end < len(wav_44) and fade_f > 0:
            w_f[-fade_f:] = torch.cos(torch.linspace(0.0, 0.5 * math.pi, fade_f, device=pipe.device)) ** 2

        mel_accum[:, f_start:f_end] += pred_log_mel[:, :use_f] * w_f.unsqueeze(0)
        mel_w[:, f_start:f_end] += w_f.unsqueeze(0)
        chunk_idx += 1
        if end >= len(wav_44):
            break
        pos += stride_samp

    blended_mel = mel_accum / mel_w.clamp_min(1e-8)
    res = decode_bigvgan_context_trim(pipe.vocoder, blended_mel, sr=pipe.audio_cfg.sr, hop_size=hop, core_sec=6.0, ctx_frames=16, xfade_ms=15.0)
    res = res[:orig_len].astype(np.float32)
    pk = float(np.max(np.abs(res)))
    if pk > 0.99:
        res = (res * (0.99 / pk)).astype(np.float32)
    return res


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_float32_matmul_precision("high")
    assets_dir = Path("assets")
    audio_dir = Path("audio")
    bigvgan_repo = Path("bigvgan")
    out_path = Path("eval/nvc2_pass7/diag_pass7_phase3a.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print("=== [Phase 3A] Building refs & loading Lovern ===", flush=True)
    ev = DiagnosticEvaluator(assets_dir, audio_dir, device)
    refs = {name: ev.build_src_ref(name, audio_dir / f"{name}.flac", st) for name, st in MAIN_TRACKS}
    tracks_30s = {name: load_track_30s(audio_dir, name, st) for name, st in MAIN_TRACKS}

    lov, sr_l = sf.read(str(audio_dir / "lovern.flac"), dtype="float32", always_2d=True)
    lov = lov.mean(axis=1)
    if sr_l != SR:
        lov = soxr.resample(lov, sr_l, SR, quality="HQ").astype(np.float32)
    train_end = len(lov) - math.ceil(180.0 * SR)
    lov_train = lov[:train_end]
    heldout = lov[-int(180.0 * SR) :]
    lov_segs = active_6s_segments(heldout, seg_s=6.0, gap_s=1.0, min_rms=0.03, max_n=12)
    self_recon_segs = [seg for _, seg in lov_segs[6:8]]
    self_recon_f0 = [ev.extract_f0_100hz(seg) for seg in self_recon_segs]

    print("=== Exp 1: F0 Lag & Decomposition ===", flush=True)
    exp1 = f0_lag_and_decomposition(ev, refs)
    for k, v in exp1.items():
        print(f"  [Exp1 {k:16s}] best_lag={v['best_lag_frames_10ms']:+d} lag0={v['lag0']['mean_track_med_abs_cents']:.2f}c (stat={v['lag0']['stationary_cents']:.2f} trans={v['lag0']['transition_cents']:.2f} bias={v['lag0']['signed_median_cents']:+.2f}) best={v['best_lag']['mean_track_med_abs_cents']:.2f}c", flush=True)

    print("=== Exp 2a: Lovern vs Pilot 128-mel stats ===", flush=True)
    base_cfg = AudioConfig()
    mel_ext_raw = BigVGANMelExtractor(base_cfg).to(device)
    lovern_stats = compute_lovern_mel_stats(lov_train, mel_ext_raw, base_cfg, device)
    print(f"  [Exp2a] lovern_minus_pilot_mean_db={lovern_stats['lovern_minus_pilot_mean_db']}", flush=True)
    print(f"  [Exp2a] lovern_over_pilot_std_ratio={lovern_stats['lovern_over_pilot_std_ratio']}", flush=True)

    mel_bias_db = {}
    for mname, mdir in (
        ("copysynth", Path("eval/diag_pass7/copysynth")),
        ("P7_pure_dry", Path("eval/nvc2_pass7/P7_pure_dry")),
        ("P7_freq_cfg_ret", Path("eval/nvc2_pass7/P7_freq_cfg_ret")),
    ):
        pairs = []
        for tname, _ in MAIN_TRACKS:
            w, sr = sf.read(str(mdir / f"{tname}_30s.wav"), dtype="float32")
            if w.ndim > 1:
                w = w.mean(axis=1)
            if sr != SR:
                w = soxr.resample(w, sr, SR, quality="HQ").astype(np.float32)
            pairs.append((refs[tname]["wav_44"], w, refs[tname]["f0_src"]))
        mel_bias_db[mname] = compute_mel_bias_db(pairs, mel_ext_raw, base_cfg, device)

    print("=== Exp 2b: Pass 6 Fair Baselines (0-DSP, steps=8, cos_early) ===", flush=True)
    p6 = RvcCfmPipeline("runs/stage1_v6_C_contentvec_ft/latest.pt", assets_dir=assets_dir, bigvgan_repo=bigvgan_repo, device=device)
    p6.harmonic_strength = 0.0
    p6.pitch_correction = False
    p6.guidance = 0.0
    _ = p6.convert(np.zeros(SR, dtype=np.float32), SR, steps=2, seed=42, guidance=0.0, temperature=1.0)
    torch.cuda.synchronize()

    p6_conds = [
        ("P6_dry_ret00", 0.0, 1.0),
        ("P6_dry_ret75", 0.75, 1.0),
        ("P6_dry_ret00_t075", 0.0, 0.75),
    ]
    exp2_p6 = {}
    for tag, ret, temp in p6_conds:
        p6.retrieval_rate = ret
        p6.temperature = temp
        pt = {}
        bias_pairs = []
        for tname, w30 in tracks_30s.items():
            out_w, _ = p6.convert(w30, SR, spk_id=0, f0_shift_semitones=0.0, steps=8, method="midpoint", seed=42, guidance=0.0, temperature=temp)
            pt[tname] = ev.evaluate_track(refs[tname], out_w)
            bias_pairs.append((refs[tname]["wav_44"], out_w, refs[tname]["f0_src"]))
        summ = compact_summary(summarize_results(pt))

        gen_segs = [p6.convert(s, SR, spk_id=0, f0_shift_semitones=0.0, steps=8, method="midpoint", seed=42, guidance=0.0, temperature=temp)[0] for s in self_recon_segs]
        sr_res = eval_self_recon(self_recon_segs, gen_segs, ev)
        sr_res["mel_bias_db"] = compute_mel_bias_db([(s, g, f0) for s, g, f0 in zip(self_recon_segs, gen_segs, self_recon_f0)], mel_ext_raw, base_cfg, device)
        mel_bias_db[tag] = compute_mel_bias_db(bias_pairs, mel_ext_raw, base_cfg, device)
        exp2_p6[tag] = {"summary": summ, "lovern_self_recon": sr_res}
        print(
            f"  [Exp2b {tag:18s}] ecapa={summ['ecapa_margin']:+.4f} (tgt={summ['ecapa_tgt']:.4f} src={summ['ecapa_src']:.4f}) "
            f"cents={summ['cents']:.2f} h90={summ['hiss90']:+.2f} v_f={summ['hiss_py']['vowel']['floor']} "
            f"| lov_tgt={sr_res['ecapa_tgt_mean']:.4f} lov_orig={sr_res['ecapa_orig_mean']:.4f}",
            flush=True,
        )

    del p6
    gc.collect()
    torch.cuda.empty_cache()

    print("=== Exp 3: Pass 7 Sampling & Pretrain-Ref CFG Sweep ===", flush=True)
    pipe = Nvc2Pipeline("runs/nvc2_pass7_lovern_ft/artist_nvc2.pt", assets_dir=assets_dir, bigvgan_repo=bigvgan_repo, device=device)
    pre_blob = torch.load("runs/nvc2_pass7_pilot/ckpt_12000.pt", map_location="cpu", weights_only=False)
    pre_mcfg = ModelConfig(**pre_blob["model_cfg"])
    ref_cfm = Nvc2Cfm(pre_mcfg).to(device)
    ref_cfm.load_state_dict(pre_blob["cfm"], strict=True)
    ref_cfm.eval()
    del pre_blob

    _ = pipe.convert(np.zeros(SR, dtype=np.float32), SR, steps=2, seed=42)
    torch.cuda.synchronize()

    centers_t = pipe.mel_ext.mel_centers_hz.float().to(device)
    taper_vec = torch.clamp((6000.0 - centers_t) / 2000.0, 0.0, 1.0).view(1, pipe.audio_cfg.n_mels, 1)
    ftemp_vec = (0.35 + 0.40 * taper_vec)  # 0.75 below 4kHz -> 0.35 above 6kHz

    # Also compute lovern_self_recon + hiss for P7_pure_dry and P7_freq_cfg_ret for exact comparison
    sweep_specs = [
        {"tag": "P7_pure_dry_recon_check", "main": False, "steps": 12, "schedule": "fine_end", "ref_mode": "none", "cfg": 0.0, "temp": 1.0, "ret": 0.0, "sil": False},
        {"tag": "P7_freq_cfg_ret_recon_check", "main": False, "steps": 12, "schedule": "fine_end", "ref_mode": "null_spk", "cfg": 0.35 * taper_vec, "temp": 0.9, "ret": 0.5, "sil": False},
        {"tag": "D1_t075_dry", "main": True, "steps": 12, "schedule": "fine_end", "ref_mode": "none", "cfg": 0.0, "temp": 0.75, "ret": 0.0, "sil": False},
        {"tag": "D2_t050_dry", "main": True, "steps": 12, "schedule": "fine_end", "ref_mode": "none", "cfg": 0.0, "temp": 0.50, "ret": 0.0, "sil": False},
        {"tag": "D3_t075_cos8", "main": True, "steps": 8, "schedule": "cos_early", "ref_mode": "none", "cfg": 0.0, "temp": 0.75, "ret": 0.0, "sil": False},
        {"tag": "D4_t075_steps24", "main": True, "steps": 24, "schedule": "fine_end", "ref_mode": "none", "cfg": 0.0, "temp": 0.75, "ret": 0.0, "sil": False},
        {"tag": "D5_pref_fg04_t075", "main": True, "steps": 12, "schedule": "fine_end", "ref_mode": "pretrain_ref", "cfg": 0.40 * taper_vec, "temp": 0.75, "ret": 0.0, "sil": True},
        {"tag": "D6_pref_fg06_t060_r5", "main": True, "steps": 12, "schedule": "fine_end", "ref_mode": "pretrain_ref", "cfg": 0.60 * taper_vec, "temp": 0.60, "ret": 0.5, "sil": False},
        {"tag": "D7_pref_fg05_ftemp_r5", "main": True, "steps": 12, "schedule": "fine_end", "ref_mode": "pretrain_ref", "cfg": 0.50 * taper_vec, "temp": ftemp_vec, "ret": 0.5, "sil": True},
    ]

    exp3 = {}
    p7_self_recon_extra = {}
    for spec in sweep_specs:
        tag = spec["tag"]
        gen_segs = [
            convert_nvc2_flex(
                pipe,
                s,
                steps=spec["steps"],
                schedule=spec["schedule"],
                retrieval_rate=spec["ret"],
                temperature=spec["temp"],
                ref_mode=spec["ref_mode"],
                ref_cfm=ref_cfm if spec["ref_mode"] == "pretrain_ref" else None,
                cfg_scale=spec["cfg"],
            )
            for s in self_recon_segs
        ]
        sr_res = eval_self_recon(self_recon_segs, gen_segs, ev)
        sr_res["mel_bias_db"] = compute_mel_bias_db([(s, g, f0) for s, g, f0 in zip(self_recon_segs, gen_segs, self_recon_f0)], mel_ext_raw, base_cfg, device)

        if not spec["main"]:
            p7_self_recon_extra[tag] = sr_res
            print(f"  [Exp3 {tag:26s}] lov_tgt={sr_res['ecapa_tgt_mean']:.4f} lov_orig={sr_res['ecapa_orig_mean']:.4f} v_f={sr_res['hiss_py']['vowel']['mean_floor_delta_db']}", flush=True)
            continue

        pt = {}
        bias_pairs = []
        for tname, w30 in tracks_30s.items():
            out_w = convert_nvc2_flex(
                pipe,
                w30,
                steps=spec["steps"],
                schedule=spec["schedule"],
                retrieval_rate=spec["ret"],
                temperature=spec["temp"],
                ref_mode=spec["ref_mode"],
                ref_cfm=ref_cfm if spec["ref_mode"] == "pretrain_ref" else None,
                cfg_scale=spec["cfg"],
            )
            pt[tname] = ev.evaluate_track(refs[tname], out_w)
            bias_pairs.append((refs[tname]["wav_44"], out_w, refs[tname]["f0_src"]))
        summ = compact_summary(summarize_results(pt))
        if spec["sil"]:
            sil_w = convert_nvc2_flex(
                pipe,
                np.zeros(2 * SR, dtype=np.float32),
                steps=spec["steps"],
                schedule=spec["schedule"],
                retrieval_rate=spec["ret"],
                temperature=spec["temp"],
                ref_mode=spec["ref_mode"],
                ref_cfm=ref_cfm if spec["ref_mode"] == "pretrain_ref" else None,
                cfg_scale=spec["cfg"],
            )
            summ["silence_2s_db"] = round(20.0 * float(np.log10(np.sqrt(np.mean(sil_w.astype(np.float64) ** 2)) + 1e-12)), 2)

        mel_bias_db[tag] = compute_mel_bias_db(bias_pairs, mel_ext_raw, base_cfg, device)
        exp3[tag] = {"summary": summ, "lovern_self_recon": sr_res}
        print(
            f"  [Exp3 {tag:22s}] ecapa={summ['ecapa_margin']:+.4f} (tgt={summ['ecapa_tgt']:.4f} src={summ['ecapa_src']:.4f}) "
            f"cents={summ['cents']:.2f} h90={summ['hiss90']:+.2f} v_f={summ['hiss_py']['vowel']['floor']} "
            f"| lov_tgt={sr_res['ecapa_tgt_mean']:.4f} lov_orig={sr_res['ecapa_orig_mean']:.4f}",
            flush=True,
        )

    payload = {
        "exp1_f0_lag_and_decomp": exp1,
        "exp2_lovern_vs_pilot_mel_stats": lovern_stats,
        "exp2_pass6_fair_baselines": exp2_p6,
        "exp2_mel_bias_db_main_tracks": mel_bias_db,
        "exp3_pass7_self_recon_existing": p7_self_recon_extra,
        "exp3_pass7_sampling_sweep": exp3,
    }
    out_path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    print(f"SAVED {out_path} ({out_path.stat().st_size} B)", flush=True)


if __name__ == "__main__":
    main()
