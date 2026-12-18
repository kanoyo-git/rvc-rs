#!/usr/bin/env python3
"""Comprehensive 14-scenario NVC stress & regression suite (zero-DSP metrics + degradations + seams + low-data + female target)."""

from __future__ import annotations

import argparse
import gc
import io
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import scipy.signal as sps
import soundfile as sf
import soxr
import torch

ROOT = Path(__file__).resolve().parents[2]
CFM_WORK = Path(os.environ.get("CFM_WORK", str(Path.home() / "rvc_cfm_work")))
for p in (str(ROOT), str(CFM_WORK), str(CFM_WORK / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from nvc2.config import AudioConfig
from nvc2.eval_pass8 import _compact_hiss, _eval_self_recon, compute_mel_bias_db
from nvc2.infer import Nvc2Pipeline
from nvc2.mel import BigVGANMelExtractor
from nvc2.vocoder import load_pc_nsf_hifigan_fp32
from rvc_cfm.scripts.stage1_eval import active_6s_segments, measure_spectrum, prepare_stress_items
from scripts.diag_metrics import DiagnosticEvaluator, _stft_44k, compare_hiss, summarize_results
from scripts.diag_pass6_bottlenecks import MAIN_TRACKS, SR, load_track_30s


def _load_mono_44k(path: Path) -> np.ndarray:
    w, sr = sf.read(str(path), dtype="float32", always_2d=True)
    m = w.mean(axis=1)
    return soxr.resample(m, sr, SR, quality="HQ").astype(np.float32) if sr != SR else m.astype(np.float32)


def _read_pilot_concat(pilot_dir: Path, rows: list[dict], max_clips: int = 4, max_clip_sec: float = 5.5) -> np.ndarray:
    parts = []
    sil = np.zeros(int(0.25 * SR), dtype=np.float32)
    for r in rows[:max_clips]:
        with open(pilot_dir / "shards" / r["shard_name"], "rb") as f:
            f.seek(r["offset"])
            w, sr = sf.read(io.BytesIO(f.read(r["nbytes"])), dtype="float32", always_2d=False)
        if w.ndim > 1:
            w = w.mean(axis=1)
        if sr != SR:
            w = soxr.resample(w, sr, SR, quality="HQ").astype(np.float32)
        parts.extend([w[: int(max_clip_sec * SR)], sil])
    return np.concatenate(parts, axis=0) if parts else np.zeros(SR, dtype=np.float32)


def _prepare_extra_pilot_probes(pilot_dir: Path) -> dict[str, np.ndarray]:
    idx = json.loads((pilot_dir / "pilot_index.json").read_text(encoding="utf-8"))
    clips = idx["clips"]
    by_id = {c["clip_id"]: c for c in clips}

    wh_rows = sorted(
        [c for c in clips if "whisper" in c["clip_id"].lower() and c["split"] == "val_unseen"],
        key=lambda r: r["clip_id"],
    )
    wh_wav = _read_pilot_concat(pilot_dir, wh_rows, max_clips=3, max_clip_sec=5.0)

    vs_breathy_ids = ["vs_female8_0908_s00", "vs_female1_0541_s00", "vs_female4_2336_s00", "vs_female4_2338_s00"]
    vs_b_rows = [by_id[cid] for cid in vs_breathy_ids if cid in by_id]
    vs_b_wav = _read_pilot_concat(pilot_dir, vs_b_rows, max_clips=4, max_clip_sec=4.0)

    vs_var_ids = ["vs_female3_2182_s00", "vs_female7_0360_s00", "vs_female8_0910_s00", "vs_female3_2180_s00"]
    vs_v_rows = [by_id[cid] for cid in vs_var_ids if cid in by_id]
    vs_v_wav = _read_pilot_concat(pilot_dir, vs_v_rows, max_clips=4, max_clip_sec=4.0)

    emvd_extra_rows = [c for c in clips if c["source"] == "emvd" and c["duration_s"] >= 2.5][4:8]
    emvd_extra_wav = _read_pilot_concat(pilot_dir, emvd_extra_rows, max_clips=3, max_clip_sec=4.5)

    return {
        "ears_whisper": wh_wav,
        "vocalset_female_breathy": vs_b_wav,
        "vocalset_female_varied": vs_v_wav,
        "emvd_extra": emvd_extra_wav,
    }


def _apply_degradations(wav: np.ndarray, seed: int = 42) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = wav.astype(np.float32)
    rms_in = float(np.sqrt(np.mean(x.astype(np.float64) ** 2) + 1e-12))

    # 1. Room reverb RT60 ~ 0.6s, 8ms predelay, 30% wet
    ir_len = int(0.8 * SR)
    pre = int(0.008 * SR)
    t_ir = np.arange(max(1, ir_len - pre), dtype=np.float64) / SR
    ir_noise = rng.standard_normal(len(t_ir)) * np.exp(-6.908 * t_ir / 0.6)
    ir = np.zeros(ir_len, dtype=np.float64)
    ir[0] = 1.0
    ir[pre:] = 0.30 * ir_noise / (np.sqrt(np.sum(ir_noise ** 2)) + 1e-12) * 0.65
    rev = sps.fftconvolve(x, ir, mode="full")[: len(x)].astype(np.float32)
    rev *= rms_in / float(np.sqrt(np.mean(rev.astype(np.float64) ** 2) + 1e-12))

    # 2. Pink (1/f) noise bleed at SNR 15 dB and 10 dB relative to active voice RMS
    win_n = SR // 2
    act_vals = [float(np.sqrt(np.mean(x[i : i + win_n] ** 2))) for i in range(0, max(1, len(x) - win_n), win_n)]
    act_vals = [v for v in act_vals if v > 0.015]
    act_rms = float(np.median(act_vals)) if act_vals else rms_in

    w_white = rng.standard_normal(len(x))
    freqs = np.fft.rfftfreq(len(x), 1.0 / SR)
    scale = 1.0 / np.sqrt(np.maximum(freqs, 40.0))
    scale[0] = 0.0
    pink = np.fft.irfft(np.fft.rfft(w_white) * scale, n=len(x)).astype(np.float32)
    pink /= float(np.sqrt(np.mean(pink.astype(np.float64) ** 2) + 1e-12))

    bleed15 = (x + pink * (act_rms * (10.0 ** (-15.0 / 20.0)))).astype(np.float32)
    bleed10 = (x + pink * (act_rms * (10.0 ** (-10.0 / 20.0)))).astype(np.float32)

    # 3. Narrowband telephone EQ (250 - 3800 Hz)
    sos_bp = sps.butter(4, [250.0, 3800.0], btype="bandpass", fs=SR, output="sos")
    nb = sps.sosfiltfilt(sos_bp, x).astype(np.float32)

    # 4. Harsh mic EQ: +8 dB peaking around 3 kHz + -8 dB below 250 Hz
    sos_hp = sps.butter(2, 250.0, btype="highpass", fs=SR, output="sos")
    x_hp = sps.sosfiltfilt(sos_hp, x)
    sos_pk = sps.butter(2, [2200.0, 4000.0], btype="bandpass", fs=SR, output="sos")
    x_3k = sps.sosfiltfilt(sos_pk, x)
    harsh = (0.40 * x + 0.60 * x_hp + 1.51 * x_3k).astype(np.float32)
    harsh *= rms_in / float(np.sqrt(np.mean(harsh.astype(np.float64) ** 2) + 1e-12))

    # 5. Soft clipping / hot limiter distortion
    pk = max(float(np.max(np.abs(x))), 1e-6)
    clipped = (np.tanh(2.5 * (x / pk)) / np.tanh(2.5) * pk).astype(np.float32)

    return {
        "reverb_rt60_06s": rev,
        "bleed_pink_15db": bleed15,
        "bleed_pink_10db": bleed10,
        "narrowband_250_3800": nb,
        "harsh_eq_3k": harsh,
        "soft_clip_drive25": clipped,
    }


def _diagnose_source_track(wav: np.ndarray, ev: DiagnosticEvaluator) -> dict:
    f0 = ev.extract_f0_100hz(wav)
    vf0 = f0[f0 > 40.0]
    P, fr, freqs = _stft_44k(wav, n_fft=2048, hop=441)
    nf = min(len(f0), len(P))
    P = P[:nf]
    fr = fr[:nf]
    f0 = f0[:nf]
    rms_db = 10.0 * np.log10(np.maximum(np.mean(fr ** 2, axis=1), 1e-16))
    p95 = float(np.percentile(rms_db, 95))
    act = rms_db > -35.0
    sil = (rms_db - p95) < -35.0
    m6 = freqs >= 6000.0
    sr6 = 10.0 * np.log10(np.maximum(P[:, m6].sum(axis=1), 1e-16) / np.maximum(P.sum(axis=1), 1e-16))
    sib = (sr6 > -15.0) & act
    spec = measure_spectrum(wav)
    return {
        "f0_med_hz": round(float(np.median(vf0)), 2) if len(vf0) else 0.0,
        "f0_iqr_hz": round(float(np.percentile(vf0, 75) - np.percentile(vf0, 25)), 2) if len(vf0) else 0.0,
        "voiced_pct": round(100.0 * float(np.mean(f0 > 40.0)), 2),
        "active_rms": round(float(np.sqrt(np.mean(fr[act] ** 2))) if np.any(act) else 0.0, 4),
        "pause_db_rel_act": round(float(10.0 * np.log10(max(float(np.mean(fr[sil] ** 2)), 1e-16)) - 10.0 * np.log10(max(float(np.mean(fr[act] ** 2)), 1e-16))), 2) if np.any(sil) and np.any(act) else None,
        "sibilant_pct_of_act": round(100.0 * float(np.sum(sib)) / max(1, int(np.sum(act))), 2),
        "bw40_median_hz": spec["bw40_median_hz"],
    }


def _build_arbitrary_seg_ref(wav_44: np.ndarray, name: str, ev: DiagnosticEvaluator) -> dict:
    w = wav_44.astype(np.float32)
    f0_src = ev.extract_f0_100hz(w)
    Ps, fr_s, freqs = _stft_44k(w, n_fft=2048, hop=441)
    src_c = ev.embed(w)
    return {
        "name": name,
        "wav_44": w,
        "src_centroid": src_c,
        "f0_src": f0_src,
        "Ps": Ps,
        "fr_s": fr_s,
        "freqs": freqs,
    }


def _eval_arbitrary_clip(ref: dict, out_w: np.ndarray, tgt_centroid: np.ndarray, ev: DiagnosticEvaluator, shift_st: float = 0.0) -> dict:
    n = min(len(ref["wav_44"]), len(out_w))
    y = out_w[:n].astype(np.float32)
    scale = 2.0 ** (shift_st / 12.0)
    f0_shifted = np.where(ref["f0_src"] > 0.0, np.clip(ref["f0_src"] * scale, 40.0, 1200.0), 0.0).astype(np.float32)
    sub_ref = {
        **ref,
        "wav_44": ref["wav_44"][:n],
        "f0_src": f0_shifted,
        "Ps": ref["Ps"],
        "fr_s": ref["fr_s"],
    }
    orig_c = ev.tgt_centroid
    ev.tgt_centroid = tgt_centroid
    try:
        if n >= 6 * SR:
            m = ev.evaluate_track(sub_ref, y)
        else:
            m = ev.evaluate_track(sub_ref, np.pad(y, (0, 6 * SR - n)))
        if n < 18 * SR:
            o_emb = ev.embed(y)
            m["ecapa_tgt"] = round(float(np.dot(o_emb, tgt_centroid)), 5)
            m["ecapa_src"] = round(float(np.dot(o_emb, ref["src_centroid"])), 5)
            m["ecapa_margin"] = round(m["ecapa_tgt"] - m["ecapa_src"], 5)
        h_compact = {
            cls: {
                "frames": m["hiss_py"]["classes"][cls].get("frames", 0),
                "floor_delta_db": m["hiss_py"]["classes"][cls].get("floor_delta_db"),
                "band_delta_db": m["hiss_py"]["classes"][cls].get("band_delta_db"),
            }
            for cls in ("vowel", "sibilant", "breath", "pause")
        }
        return {
            **{k: v for k, v in m.items() if k != "hiss_py"},
            "out_voiced_pct": round(100.0 * float(np.mean(ev.extract_f0_100hz(y) > 40.0)), 2),
            "src_voiced_pct": round(100.0 * float(np.mean(f0_shifted > 40.0)), 2),
            "out_rms": round(float(np.sqrt(np.mean(y.astype(np.float64) ** 2))), 4),
            "out_peak": round(float(np.max(np.abs(y))), 4),
            "hiss_py": h_compact,
        }
    finally:
        ev.tgt_centroid = orig_c


@torch.no_grad()
def _measure_seams(wav_30s: np.ndarray, mel_ext: BigVGANMelExtractor, cfg: AudioConfig, device: torch.device) -> dict:
    w_t = torch.from_numpy(wav_30s.astype(np.float32)).to(device)
    mel = mel_ext(w_t).cpu().numpy()  # [128, T]
    hop = cfg.hop_size
    chunk_f = round(6.0 * cfg.sr / hop)  # 517
    ov_f = round(1.0 * cfg.sr / hop)     # 86
    stride_f = chunk_f - ov_f            # 431
    T = mel.shape[1]
    l1_diff = np.mean(np.abs(np.diff(mel, axis=1)), axis=0)  # [T-1]
    frame_rms = np.array([
        20.0 * math.log10(float(np.sqrt(np.mean(wav_30s[t * hop : (t + 1) * hop] ** 2))) + 1e-8)
        for t in range(T)
    ])
    rms_diff = np.abs(np.diff(frame_rms))
    # Interior active jumps (exclude fade zones +/- 3 frames)
    b_indices = []
    pos_f = 0
    while pos_f + stride_f < T - 10:
        b_indices.extend([pos_f + stride_f, min(T - 2, pos_f + chunk_f)])
        pos_f += stride_f
    b_set = set()
    for b in b_indices:
        for d in range(-2, 3):
            if 0 <= b + d < len(l1_diff):
                b_set.add(b + d)
    active_edges = (frame_rms[:-1] > -42.0) & (frame_rms[1:] > -42.0)
    int_mask = active_edges.copy()
    for bi in b_set:
        int_mask[bi] = False
    b_l1 = [float(np.max(l1_diff[max(0, b - 2) : min(len(l1_diff), b + 3)])) for b in b_indices if active_edges[max(0, b - 2) : min(len(l1_diff), b + 3)].any()]
    b_rms = [float(np.max(rms_diff[max(0, b - 2) : min(len(rms_diff), b + 3)])) for b in b_indices if active_edges[max(0, b - 2) : min(len(rms_diff), b + 3)].any()]
    return {
        "n_boundaries_active": len(b_l1),
        "interior_median_mel_l1": round(float(np.median(l1_diff[int_mask])) if int_mask.any() else 0.0, 4),
        "interior_p95_mel_l1": round(float(np.percentile(l1_diff[int_mask], 95)) if int_mask.any() else 0.0, 4),
        "boundary_mean_max_mel_l1": round(float(np.mean(b_l1)) if b_l1 else 0.0, 4),
        "boundary_peak_mel_l1": round(float(np.max(b_l1)) if b_l1 else 0.0, 4),
        "interior_median_rms_db_jump": round(float(np.median(rms_diff[int_mask])) if int_mask.any() else 0.0, 4),
        "boundary_mean_max_rms_db_jump": round(float(np.mean(b_rms)) if b_rms else 0.0, 4),
        "boundary_peak_rms_db_jump": round(float(np.max(b_rms)) if b_rms else 0.0, 4),
    }


def _switch_vocoder(pipe: Nvc2Pipeline, voc_name: str, nsf24_dir: Path, pc25_dir: Path, device: torch.device) -> None:
    del pipe.vocoder
    if device.type == "cuda":
        torch.cuda.empty_cache()
    vdir = nsf24_dir if voc_name == "nsf24" else pc25_dir
    pipe.vocoder = load_pc_nsf_hifigan_fp32(vdir, device)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", type=Path, default=ROOT / "assets/weights/lovern_nvc2.pt")
    p.add_argument("--pretrain", type=Path, default=ROOT / "assets/pretrained_nvc2/ckpt_60000.pt")
    p.add_argument("--ckpt-2m", type=Path, default=CFM_WORK / "runs/stress_v2_ft_2m/artist_nvc2.pt")
    p.add_argument("--ckpt-2m-half", type=Path, default=CFM_WORK / "runs/stress_v2_ft_2m/ft_01250.pt")
    p.add_argument("--ckpt-5m", type=Path, default=CFM_WORK / "runs/stress_v2_ft_5m/artist_nvc2.pt")
    p.add_argument("--ckpt-ru-alto", type=Path, default=CFM_WORK / "runs/stress_v2_ft_ru_alto/artist_nvc2.pt")
    p.add_argument("--uploaded-audio", type=Path, default=Path("/home/kanoyo/.gemini/antigravity/brain/da70dd1a-bce5-4b8f-b7b0-37024ffd04bf/.user_uploaded/uploaded_media_1797475664069.flac"))
    p.add_argument("--assets-dir", type=Path, default=CFM_WORK / "assets")
    p.add_argument("--audio-dir", type=Path, default=CFM_WORK / "audio")
    p.add_argument("--pilot-dir", type=Path, default=CFM_WORK / "pilot_data")
    p.add_argument("--nsf24-dir", type=Path, default=ROOT / "assets/vocoders/nsf_hifigan_2024")
    p.add_argument("--pc25-dir", type=Path, default=ROOT / "assets/vocoders/pc_nsf_hifigan_2025")
    p.add_argument("--wav-dir", type=Path, default=CFM_WORK / "eval/stress_v2_wavs")
    p.add_argument("--eval-only", action="store_true", help="Reuse existing WAVs and gen_meta.json in --wav-dir")
    p.add_argument("--out", type=Path, default=ROOT / "bench/nvc2/stress_baseline_v2.json")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_float32_matmul_precision("high")
    args.wav_dir.mkdir(parents=True, exist_ok=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    tracks_30s = {name: load_track_30s(args.audio_dir, name, st) for name, st in MAIN_TRACKS}
    lov_full = _load_mono_44k(args.audio_dir / "lovern.flac")
    lov_train_60s = lov_full[: 60 * SR]
    lov_heldout = lov_full[-180 * SR :]
    lov_segs = active_6s_segments(lov_heldout, seg_s=6.0, gap_s=1.0, min_rms=0.03, max_n=8)
    held6_segs = [seg.astype(np.float32) for _, seg in lov_segs[:6]]
    lov_held_30s = lov_heldout[: 30 * SR].astype(np.float32)

    stress_std = {it["name"]: it["wav_44"] for it in prepare_stress_items(args.pilot_dir)}
    extra_probes = _prepare_extra_pilot_probes(args.pilot_dir)
    uploaded_wav = _load_mono_44k(args.uploaded_audio) if args.uploaded_audio.is_file() else None
    degs_alive = _apply_degradations(tracks_30s["alive"], seed=42)
    degs_lov0 = _apply_degradations(held6_segs[0], seed=43)
    ru_alto_heldout_path = CFM_WORK / "eval/stress_targets/gt_ru_alto1_heldout120.flac"
    ru_segs = (
        [seg.astype(np.float32) for _, seg in active_6s_segments(_load_mono_44k(ru_alto_heldout_path), seg_s=6.0, gap_s=0.5, min_rms=0.02, max_n=8)]
        if ru_alto_heldout_path.is_file()
        else []
    )
    wh_raw = extra_probes["ears_whisper"]
    wh_act_rms = float(np.sqrt(np.mean((wh_raw[np.abs(wh_raw) > 0.001]) ** 2) + 1e-12))
    wh_scale = min(0.10 / max(wh_act_rms, 1e-5), 0.90 / max(float(np.max(np.abs(wh_raw))), 1e-5))
    wh_norm_m20 = (wh_raw * wh_scale).astype(np.float32)

    # Dynamic range test waveforms
    fade_sil = np.zeros(3 * SR, dtype=np.float32)
    alive_with_sil = np.concatenate([tracks_30s["alive"][: 27 * SR], fade_sil])
    dyn_waves = {
        "alive_quiet_m24db": (alive_with_sil * (10.0 ** (-24.0 / 20.0))).astype(np.float32),
        "lov0_quiet_m24db": (held6_segs[0] * (10.0 ** (-24.0 / 20.0))).astype(np.float32),
        "alive_hot_clip_p6db": np.clip(tracks_30s["alive"] * (10.0 ** (6.0 / 20.0)), -1.0, 1.0).astype(np.float32),
    }

    gen_paths: dict[str, dict] = {}

    def run_conv(pipe: Nvc2Pipeline, wav: np.ndarray, key: str, **kw) -> np.ndarray:
        w_out, timing = pipe.convert(wav, SR, **kw)
        wp = args.wav_dir / f"{key}.wav"
        sf.write(str(wp), w_out, SR, subtype="PCM_16")
        gen_paths[key] = {"path": str(wp), **timing}
        return w_out

    lowdata_models = [
        ("ft2m", args.ckpt_2m, True),
        ("ft2m_1250_dry", args.ckpt_2m_half, False),
        ("ft2m_2500_dry", args.ckpt_2m, False),
        ("ft5m", args.ckpt_5m, True),
    ]
    meta_path = args.wav_dir / "gen_meta.json"
    if args.eval_only:
        if not meta_path.is_file():
            raise FileNotFoundError(f"--eval-only requested but missing {meta_path}")
        meta_blob = json.loads(meta_path.read_text(encoding="utf-8"))
        gen_paths.update(meta_blob["gen_paths"])
        infer_peak_mb = float(meta_blob.get("infer_peak_vram_mb", 0.0))
        print(f"=== Reusing {len(gen_paths)} generated artifacts from {meta_path} ===", flush=True)
    else:
        # ======================== STAGE 1: GENERATION ========================
        print("=== STAGE 1A: Primary Lovern NVC2 Baseline ===", flush=True)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        pipe = Nvc2Pipeline(args.ckpt, assets_dir=args.assets_dir, vocoder_dir=args.nsf24_dir, ref_pretrain=args.pretrain, device=device)
        _ = pipe.convert(np.zeros(SR, dtype=np.float32), SR, steps=2, seed=42)
        def_kw = dict(steps=12, cfg_scale=0.8, cfg_taper_hz=(6000.0, 9000.0), retrieval_rate=0.75, use_ref_cfg=True, seed=42)

        for cfg_name, kw in [
            ("pref08", def_kw),
            ("self08", {**def_kw, "use_ref_cfg": False}),
            ("dry", {**def_kw, "cfg_scale": 0.0, "use_ref_cfg": False}),
        ]:
            for tname, w30 in tracks_30s.items():
                run_conv(pipe, w30, f"main_{cfg_name}_{tname}", **kw)
            sil_w, _ = pipe.convert(np.zeros(2 * SR, dtype=np.float32), SR, **kw)
            gen_paths[f"sil2s_{cfg_name}"] = round(20.0 * float(np.log10(np.sqrt(np.mean(sil_w.astype(np.float64) ** 2)) + 1e-12)), 2)

        if uploaded_wav is not None:
            run_conv(pipe, uploaded_wav, "uploaded_nsf24", **def_kw)

        for st in (-12.0, -6.0, 6.0, 12.0):
            st_tag = f"{int(st):+d}st"
            run_conv(pipe, tracks_30s["alive"], f"shift_nsf24_alive_{st_tag}", f0_shift_semitones=st, **def_kw)
            run_conv(pipe, tracks_30s["vocal4"], f"shift_nsf24_vocal4_{st_tag}", f0_shift_semitones=st, **def_kw)
            for i, seg in enumerate(held6_segs[:2]):
                run_conv(pipe, seg, f"shift_nsf24_lov{i}_{st_tag}", f0_shift_semitones=st, **def_kw)

        for fn_name in ("vocalset_female_sustained",):
            for st in (-12.0, -6.0, 0.0):
                run_conv(pipe, stress_std[fn_name], f"xgender_{fn_name}_{int(st):+d}st", f0_shift_semitones=st, **def_kw)
        for st in (-12.0, -6.0, 0.0):
            run_conv(pipe, extra_probes["vocalset_female_varied"], f"xgender_vs_female_varied_{int(st):+d}st", f0_shift_semitones=st, **def_kw)

        for ename, ew in [("emvd_screams", stress_std["emvd_screams"]), ("emvd_extra", extra_probes["emvd_extra"])]:
            for st in (0.0, 6.0, 12.0):
                run_conv(pipe, ew, f"scream_{ename}_{int(st):+d}st", f0_shift_semitones=st, **def_kw)

        run_conv(pipe, wh_raw, "whisper_match_rms", match_input_rms=True, **def_kw)
        run_conv(pipe, wh_raw, "whisper_nomatch_rms", match_input_rms=False, **def_kw)
        run_conv(pipe, wh_norm_m20, "whisper_norm_m20db", match_input_rms=True, **def_kw)
        for st in (-4.0, 0.0):
            run_conv(pipe, extra_probes["vocalset_female_breathy"], f"breathy_vs_f_{int(st):+d}st", f0_shift_semitones=st, **def_kw)

        for cfg_name, kw in [("pref08", def_kw), ("self08", {**def_kw, "use_ref_cfg": False}), ("dry", {**def_kw, "cfg_scale": 0.0, "use_ref_cfg": False})]:
            for i, seg in enumerate(held6_segs):
                run_conv(pipe, seg, f"lov_self_{cfg_name}_seg{i}", **kw)
        run_conv(pipe, lov_train_60s, "lov_train60_pref08", **def_kw)
        for cfg_name, kw in [("self08", {**def_kw, "use_ref_cfg": False}), ("dry", {**def_kw, "cfg_scale": 0.0, "use_ref_cfg": False})]:
            run_conv(pipe, stress_std["vocalset_female_sustained"], f"cfgstress_{cfg_name}_vs_f_-6st", f0_shift_semitones=-6.0, **kw)
            run_conv(pipe, stress_std["emvd_screams"], f"cfgstress_{cfg_name}_emvd_+12st", f0_shift_semitones=12.0, **kw)

        for dname, dwav in degs_alive.items():
            run_conv(pipe, dwav, f"deg_alive_{dname}", **def_kw)
        for dname, dwav in degs_lov0.items():
            run_conv(pipe, dwav, f"deg_lov0_{dname}", **def_kw)

        for dname, dwav in dyn_waves.items():
            run_conv(pipe, dwav, f"dyn_{dname}", **def_kw)

        run_conv(pipe, lov_held_30s, "seam_lov_held_30s", **def_kw)
        run_conv(pipe, lov_held_30s[: 6 * SR], "seam_lov_held_6s_single", **def_kw)

        for n_steps in (4, 6, 8, 16):
            kw_s = {**def_kw, "steps": n_steps}
            for tname, w30 in tracks_30s.items():
                run_conv(pipe, w30, f"ode_{n_steps}_{tname}", **kw_s)

        _switch_vocoder(pipe, "pc25", args.nsf24_dir, args.pc25_dir, device)
        _ = pipe.convert(np.zeros(SR, dtype=np.float32), SR, steps=2, seed=42)
        if uploaded_wav is not None:
            run_conv(pipe, uploaded_wav, "uploaded_pc25", **def_kw)
        for st in (-12.0, -6.0, 6.0, 12.0):
            st_tag = f"{int(st):+d}st"
            run_conv(pipe, tracks_30s["alive"], f"shift_pc25_alive_{st_tag}", f0_shift_semitones=st, **def_kw)
            run_conv(pipe, tracks_30s["vocal4"], f"shift_pc25_vocal4_{st_tag}", f0_shift_semitones=st, **def_kw)
            for i, seg in enumerate(held6_segs[:2]):
                run_conv(pipe, seg, f"shift_pc25_lov{i}_{st_tag}", f0_shift_semitones=st, **def_kw)
        sil_pc, _ = pipe.convert(np.zeros(2 * SR, dtype=np.float32), SR, **def_kw)
        gen_paths["sil2s_pc25"] = round(20.0 * float(np.log10(np.sqrt(np.mean(sil_pc.astype(np.float64) ** 2)) + 1e-12)), 2)

        infer_peak_mb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1) if device.type == "cuda" else 0.0
        del pipe
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        for mtag, mpath, use_ret in lowdata_models:
            if not mpath.is_file():
                print(f"[SKIP] Missing {mtag}: {mpath}", flush=True)
                continue
            print(f"=== STAGE 1B: Low-data {mtag} ===", flush=True)
            mpipe = Nvc2Pipeline(mpath, assets_dir=args.assets_dir, vocoder_dir=args.nsf24_dir, ref_pretrain=args.pretrain, device=device)
            mkw = {**def_kw, "retrieval_rate": 0.75 if (use_ret and mpipe.index is not None) else 0.0}
            for tname, w30 in tracks_30s.items():
                run_conv(mpipe, w30, f"low_{mtag}_main_{tname}", **mkw)
            for i, seg in enumerate(held6_segs):
                run_conv(mpipe, seg, f"low_{mtag}_lovself_seg{i}", **mkw)
            run_conv(mpipe, lov_train_60s, f"low_{mtag}_train60", **mkw)
            del mpipe
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        if args.ckpt_ru_alto.is_file() and ru_segs:
            print("=== STAGE 1C: Female target gt_RU-Alto-1 ===", flush=True)
            fpipe = Nvc2Pipeline(args.ckpt_ru_alto, assets_dir=args.assets_dir, vocoder_dir=args.nsf24_dir, ref_pretrain=args.pretrain, device=device)
            for tname in ("alive", "glock"):
                for st in (0.0, 6.0, 12.0):
                    run_conv(fpipe, tracks_30s[tname], f"female_m2f_{tname}_{int(st):+d}st", f0_shift_semitones=st, **def_kw)
            for st in (0.0, 6.0, 12.0):
                run_conv(fpipe, held6_segs[0], f"female_m2f_lov0_{int(st):+d}st", f0_shift_semitones=st, **def_kw)
            for st in (-4.0, 0.0):
                run_conv(fpipe, stress_std["vocalset_female_sustained"], f"female_f2f_vs_{int(st):+d}st", f0_shift_semitones=st, **def_kw)
            for i, seg in enumerate(ru_segs[:2]):
                run_conv(fpipe, seg, f"female_self_seg{i}", **def_kw)
            del fpipe
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        meta_path.write_text(json.dumps({"infer_peak_vram_mb": infer_peak_mb, "gen_paths": gen_paths}, indent=2), encoding="utf-8")

    # ======================== STAGE 2: EVALUATION ========================
    print("=== STAGE 2: Zero-DSP Stress Evaluation ===", flush=True)
    ev = DiagnosticEvaluator(args.assets_dir, args.audio_dir, device)
    acfg = AudioConfig()
    mel_ext = BigVGANMelExtractor(acfg).to(device)
    lov_tgt_centroid = ev.tgt_centroid.copy()

    refs_main = {name: ev.build_src_ref(name, args.audio_dir / f"{name}.flac", st) for name, st in MAIN_TRACKS}
    held6_embs = [ev.embed(seg) for seg in held6_segs]
    orig_vs_lov = round(float(np.mean([np.dot(e, lov_tgt_centroid) for e in held6_embs])), 4)
    held6_f0s = [ev.extract_f0_100hz(seg) for seg in held6_segs]
    train60_ref = ev.build_src_ref("lov_train60", args.audio_dir / "lovern.flac", 0.0)

    def eval_main_block(prefix: str) -> dict:
        pt = {}
        bias_pairs = []
        rtfs = []
        for tname in refs_main:
            key = f"{prefix}_{tname}"
            wg, _ = sf.read(str(gen_paths[key]["path"]), dtype="float32")
            rtfs.append(float(gen_paths[key]["rtf"]))
            pt[tname] = ev.evaluate_track(refs_main[tname], wg)
            bias_pairs.append((refs_main[tname]["wav_44"], wg, refs_main[tname]["f0_src"]))
        s = _compact_hiss(summarize_results(pt))
        s["mean_rtf"] = round(float(np.mean(rtfs)), 4)
        s["mel_bias_db"] = compute_mel_bias_db(bias_pairs, mel_ext, acfg, device)
        compact_pt = {
            tn: {
                **{k: v for k, v in m.items() if k != "hiss_py"},
                "hiss_floor_delta_db": {c: m["hiss_py"]["classes"][c].get("floor_delta_db") for c in ("vowel", "sibilant", "breath", "pause")},
                "hiss_band_delta_db": {c: m["hiss_py"]["classes"][c].get("band_delta_db") for c in ("vowel", "sibilant", "breath", "pause")},
            }
            for tn, m in pt.items()
        }
        return {"summary": s, "per_track": compact_pt}

    report: dict[str, object] = {
        "ckpt": str(args.ckpt),
        "pretrain": str(args.pretrain),
        "infer_peak_vram_mb": infer_peak_mb,
        "silence_2s_db": {k.removeprefix("sil2s_"): v for k, v in gen_paths.items() if k.startswith("sil2s_")},
    }

    # 1. Core + source diagnostics
    main_pref08 = eval_main_block("main_pref08")
    main_pref08["source_acoustic_diagnosis"] = {
        tn: {**_diagnose_source_track(w30, ev), "src_to_lovern": round(float(np.dot(refs_main[tn]["src_centroid"], lov_tgt_centroid)), 5)}
        for tn, w30 in tracks_30s.items()
    }
    report["scen1_core_tracks"] = main_pref08

    # 2. User uploaded track
    if uploaded_wav is not None:
        win = 6 * SR
        cands = []
        for st_s in range(0, int(len(uploaded_wav) // SR) - 6, 6):
            r = float(np.sqrt(np.mean(uploaded_wav[st_s * SR : st_s * SR + win] ** 2)))
            if r > 0.02:
                cands.append((r, st_s))
        cands.sort(reverse=True)
        segs_u = sorted([s for _, s in cands[:6]])
        u_embs = [ev.embed(uploaded_wav[s * SR : s * SR + win]) for s in segs_u]
        u_cent = np.mean(u_embs, axis=0)
        u_cent /= np.linalg.norm(u_cent) + 1e-8
        u_f0s = [ev.extract_f0_100hz(uploaded_wav[s * SR : s * SR + win]) for s in segs_u]
        scen2 = {"active_6s_starts": segs_u}
        for vtag in ("nsf24", "pc25"):
            gkey = f"uploaded_{vtag}"
            out_u, _ = sf.read(str(gen_paths[gkey]["path"]), dtype="float32")
            intro_db = round(20.0 * float(np.log10(np.sqrt(np.mean(out_u[: 10 * SR].astype(np.float64) ** 2)) + 1e-12)), 2)
            seg_stats = []
            for st_s, f0_s in zip(segs_u, u_f0s):
                s_w = uploaded_wav[st_s * SR : st_s * SR + win]
                o_w = out_u[st_s * SR : st_s * SR + win]
                ref_u = _build_arbitrary_seg_ref(s_w, f"up_{st_s}", ev)
                ref_u["src_centroid"] = u_cent
                seg_stats.append(_eval_arbitrary_clip(ref_u, o_w, lov_tgt_centroid, ev))
            h_full = compare_hiss(uploaded_wav[: len(out_u)], out_u, sr=SR)
            scen2[vtag] = {
                "runtime_s": round(float(gen_paths[gkey]["wall_s"]), 3),
                "rtf": round(float(gen_paths[gkey]["rtf"]), 4),
                "intro_0_10s_db": intro_db,
                "ecapa_tgt": round(float(np.mean([m["ecapa_tgt"] for m in seg_stats])), 5),
                "ecapa_src": round(float(np.mean([m["ecapa_src"] for m in seg_stats])), 5),
                "ecapa_margin": round(float(np.mean([m["ecapa_margin"] for m in seg_stats])), 5),
                "cents": round(float(np.mean([m["cents"] for m in seg_stats])), 4),
                "over100_pct": round(float(np.mean([m["over100_pct"] for m in seg_stats])), 4),
                "harmonicity": round(float(np.mean([m["harmonicity"] for m in seg_stats])), 5),
                "bw_hz": float(measure_spectrum(out_u)["bw40_median_hz"]),
                "sibilant_delta_db": h_full["classes"]["sibilant"].get("band_delta_db"),
                "pause_band_dbfs": h_full["classes"]["pause"].get("band_output_dbfs"),
            }
        report["scen2_uploaded_track"] = scen2

    # 3. Extreme pitch shifts
    lov2_refs = [_build_arbitrary_seg_ref(seg, f"lov_{i}", ev) for i, seg in enumerate(held6_segs[:2])]
    for r in lov2_refs:
        r["src_centroid"] = lov_tgt_centroid
    scen3 = {}
    for vtag in ("nsf24", "pc25"):
        scen3[vtag] = {}
        for st in (-12.0, -6.0, 6.0, 12.0):
            st_tag = f"{int(st):+d}st"
            rows = {}
            for name, ref_obj, key in [
                ("alive", refs_main["alive"], f"shift_{vtag}_alive_{st_tag}"),
                ("vocal4", refs_main["vocal4"], f"shift_{vtag}_vocal4_{st_tag}"),
            ]:
                ow, _ = sf.read(str(gen_paths[key]["path"]), dtype="float32")
                rows[name] = _eval_arbitrary_clip(ref_obj, ow, lov_tgt_centroid, ev, shift_st=st)
            lov_ms = []
            for i, lr in enumerate(lov2_refs):
                ow, _ = sf.read(str(gen_paths[f"shift_{vtag}_lov{i}_{st_tag}"]["path"]), dtype="float32")
                lov_ms.append(_eval_arbitrary_clip(lr, ow, lov_tgt_centroid, ev, shift_st=st))
            rows["lovern_held2_mean"] = {
                k: round(float(np.mean([m[k] for m in lov_ms])), 4)
                for k in ("ecapa_tgt", "cents", "over100_pct", "voicing_err_pct", "harmonicity", "bw_hz", "hiss90", "off1800", "off4300", "off8000")
            }
            scen3[vtag][st_tag] = rows
    report["scen3_extreme_pitch_shifts"] = scen3

    # 4. Cross-gender Female -> Male
    xg_refs = {
        k: _build_arbitrary_seg_ref(w, k, ev)
        for k, w in [("vocalset_female_sustained", stress_std["vocalset_female_sustained"]), ("vs_female_varied", extra_probes["vocalset_female_varied"])]
    }
    scen4 = {}
    for fn, gpref in [("vocalset_female_sustained", "xgender_vocalset_female_sustained"), ("vs_female_varied", "xgender_vs_female_varied")]:
        scen4[fn] = {}
        for st in (-12.0, -6.0, 0.0):
            ow, _ = sf.read(str(gen_paths[f"{gpref}_{int(st):+d}st"]["path"]), dtype="float32")
            scen4[fn][f"{int(st):+d}st"] = _eval_arbitrary_clip(xg_refs[fn], ow, lov_tgt_centroid, ev, shift_st=st)
    report["scen4_cross_gender_f2m"] = scen4

    # 5. Extreme vocals (EMVD screams)
    em_refs = {
        k: _build_arbitrary_seg_ref(w, k, ev)
        for k, w in [("emvd_screams", stress_std["emvd_screams"]), ("emvd_extra", extra_probes["emvd_extra"])]
    }
    scen5 = {}
    for en in ("emvd_screams", "emvd_extra"):
        scen5[en] = {}
        for st in (0.0, 6.0, 12.0):
            ow, _ = sf.read(str(gen_paths[f"scream_{en}_{int(st):+d}st"]["path"]), dtype="float32")
            scen5[en][f"{int(st):+d}st"] = _eval_arbitrary_clip(em_refs[en], ow, lov_tgt_centroid, ev, shift_st=st)
    report["scen5_extreme_screams"] = scen5

    # 6. Whisper & breathy
    wh_ref = _build_arbitrary_seg_ref(wh_raw, "ears_whisper", ev)
    wh_norm_ref = _build_arbitrary_seg_ref(wh_norm_m20, "ears_whisper_m20db", ev)
    br_ref = _build_arbitrary_seg_ref(extra_probes["vocalset_female_breathy"], "vocalset_female_breathy", ev)
    scen6 = {}
    for wkey, wref in [("whisper_match_rms", wh_ref), ("whisper_nomatch_rms", wh_ref), ("whisper_norm_m20db", wh_norm_ref)]:
        ow, _ = sf.read(str(gen_paths[wkey]["path"]), dtype="float32")
        scen6[wkey] = _eval_arbitrary_clip(wref, ow, lov_tgt_centroid, ev)
    for st in (-4.0, 0.0):
        ow, _ = sf.read(str(gen_paths[f"breathy_vs_f_{int(st):+d}st"]["path"]), dtype="float32")
        scen6[f"breathy_vs_f_{int(st):+d}st"] = _eval_arbitrary_clip(br_ref, ow, lov_tgt_centroid, ev, shift_st=st)
    report["scen6_whisper_breathy"] = scen6

    # 7. Sibilants, hiss_py, and Lovern self-recon
    lov_recon_wavs = [sf.read(str(gen_paths[f"lov_self_pref08_seg{i}"]["path"]), dtype="float32")[0] for i in range(len(held6_segs))]
    dense_sib_track = max(main_pref08["per_track"].items(), key=lambda kv: kv[1]["hiss_floor_delta_db"]["sibilant"][2] if kv[1]["hiss_floor_delta_db"]["sibilant"] else -99)[0]
    report["scen7_sibilants_and_self_recon"] = {
        "main_hiss_py": main_pref08["summary"]["hiss_py"],
        "main_mel_bias_db": main_pref08["summary"]["mel_bias_db"],
        "worst_sibilant_track": dense_sib_track,
        "lovern_self_recon": _eval_self_recon(held6_segs, held6_embs, orig_vs_lov, lov_recon_wavs, held6_f0s, ev, mel_ext, acfg, device),
    }

    # 8. Degraded stems evaluated against CLEAN refs
    scen8 = {"alive": {}, "lovern_seg0": {}}
    lov0_clean_ref = _build_arbitrary_seg_ref(held6_segs[0], "lov0_clean", ev)
    lov0_clean_ref["src_centroid"] = lov_tgt_centroid
    for dname in degs_alive:
        owa, _ = sf.read(str(gen_paths[f"deg_alive_{dname}"]["path"]), dtype="float32")
        scen8["alive"][dname] = _eval_arbitrary_clip(refs_main["alive"], owa, lov_tgt_centroid, ev)
        owl, _ = sf.read(str(gen_paths[f"deg_lov0_{dname}"]["path"]), dtype="float32")
        scen8["lovern_seg0"][dname] = _eval_arbitrary_clip(lov0_clean_ref, owl, lov_tgt_centroid, ev)
    report["scen8_degraded_stems"] = scen8

    # 9. Dynamic range quiet / loud
    alive_sil_ref = _build_arbitrary_seg_ref(alive_with_sil, "alive_with_sil", ev)
    alive_sil_ref["src_centroid"] = refs_main["alive"]["src_centroid"]
    scen9 = {}
    for dname, ref_obj in [("alive_quiet_m24db", alive_sil_ref), ("lov0_quiet_m24db", lov0_clean_ref), ("alive_hot_clip_p6db", refs_main["alive"])]:
        ow, _ = sf.read(str(gen_paths[f"dyn_{dname}"]["path"]), dtype="float32")
        scen9[dname] = _eval_arbitrary_clip(ref_obj, ow, lov_tgt_centroid, ev)
        if dname == "alive_quiet_m24db":
            scen9[dname]["tail_3s_db"] = round(20.0 * float(np.log10(np.sqrt(np.mean(ow[-3 * SR :].astype(np.float64) ** 2)) + 1e-12)), 2)
    report["scen9_dynamic_range"] = scen9

    # 10. Chunk seam check
    seam_lov, _ = sf.read(str(gen_paths["seam_lov_held_30s"]["path"]), dtype="float32")
    seam_lov_single, _ = sf.read(str(gen_paths["seam_lov_held_6s_single"]["path"]), dtype="float32")
    seam_alive, _ = sf.read(str(gen_paths["main_pref08_alive"]["path"]), dtype="float32")
    n_cmp = min(len(seam_lov), len(seam_lov_single))
    tail_diff_db = round(float(np.mean(np.abs(mel_ext(torch.from_numpy(seam_lov[int(4.5 * SR) : n_cmp]).to(device)).cpu().numpy()
                                              - mel_ext(torch.from_numpy(seam_lov_single[int(4.5 * SR) : n_cmp]).to(device)).cpu().numpy())) * 20.0 / math.log(10.0)), 3)
    report["scen10_chunk_seams"] = {
        "lovern_held_30s": _measure_seams(seam_lov, mel_ext, acfg, device),
        "alive_30s": _measure_seams(seam_alive, mel_ext, acfg, device),
        "single_vs_chunked_45_60s_mel_diff_db": tail_diff_db,
    }

    # 11. CFG comparison
    scen11 = {"pref08": {"main": main_pref08["summary"], "lovern_self_recon": report["scen7_sibilants_and_self_recon"]["lovern_self_recon"]}}
    for cname in ("self08", "dry"):
        mb = eval_main_block(f"main_{cname}")
        rw = [sf.read(str(gen_paths[f"lov_self_{cname}_seg{i}"]["path"]), dtype="float32")[0] for i in range(len(held6_segs))]
        vs_ow, _ = sf.read(str(gen_paths[f"cfgstress_{cname}_vs_f_-6st"]["path"]), dtype="float32")
        em_ow, _ = sf.read(str(gen_paths[f"cfgstress_{cname}_emvd_+12st"]["path"]), dtype="float32")
        scen11[cname] = {
            "main": mb["summary"],
            "lovern_self_recon": _eval_self_recon(held6_segs, held6_embs, orig_vs_lov, rw, held6_f0s, ev, mel_ext, acfg, device),
            "vs_female_-6st": _eval_arbitrary_clip(xg_refs["vocalset_female_sustained"], vs_ow, lov_tgt_centroid, ev, shift_st=-6.0),
            "emvd_+12st": _eval_arbitrary_clip(em_refs["emvd_screams"], em_ow, lov_tgt_centroid, ev, shift_st=12.0),
        }
    report["scen11_cfg_ablation"] = scen11

    # 12. ODE step sweep
    scen12 = {12: main_pref08["summary"]}
    for n_steps in (4, 6, 8, 16):
        scen12[n_steps] = eval_main_block(f"ode_{n_steps}")["summary"]
    report["scen12_ode_steps"] = {str(k): v for k, v in sorted(scen12.items())}

    # 13. Low-data finetune generalization
    t60_ref = train60_ref
    t60_orig_tgt = round(float(np.dot(ev.embed(lov_train_60s[: 18 * SR]), lov_tgt_centroid)), 4)
    t60_out, _ = sf.read(str(gen_paths["lov_train60_pref08"]["path"]), dtype="float32")
    full_t60 = ev.evaluate_track(t60_ref, t60_out)
    full_held_tgt = report["scen7_sibilants_and_self_recon"]["lovern_self_recon"]["rec_vs_tgt_centroid_mean"]
    scen13 = {
        "orig_train60_ecapa_tgt": t60_orig_tgt,
        "full_17m_2500_ret75": {
            "main": main_pref08["summary"],
            "lovern_heldout_recon": report["scen7_sibilants_and_self_recon"]["lovern_self_recon"],
            "train60_ecapa_tgt": full_t60["ecapa_tgt"],
            "train_minus_heldout_tgt": round(float(full_t60["ecapa_tgt"] - full_held_tgt), 4),
        }
    }
    for mtag, mpath, _ in lowdata_models:
        if not mpath.is_file():
            continue
        mb = eval_main_block(f"low_{mtag}_main")
        rw = [sf.read(str(gen_paths[f"low_{mtag}_lovself_seg{i}"]["path"]), dtype="float32")[0] for i in range(len(held6_segs))]
        sr = _eval_self_recon(held6_segs, held6_embs, orig_vs_lov, rw, held6_f0s, ev, mel_ext, acfg, device)
        t_ow, _ = sf.read(str(gen_paths[f"low_{mtag}_train60"]["path"]), dtype="float32")
        t_ev = ev.evaluate_track(t60_ref, t_ow)
        scen13[mtag] = {
            "main": mb["summary"],
            "lovern_heldout_recon": sr,
            "train60_ecapa_tgt": t_ev["ecapa_tgt"],
            "train_minus_heldout_tgt": round(float(t_ev["ecapa_tgt"] - sr["rec_vs_tgt_centroid_mean"]), 4),
        }
    report["scen13_low_data_finetune"] = scen13

    # 14. Second diverse female target (gt_RU-Alto-1)
    if "female_m2f_alive_+0st" in gen_paths and ru_segs:
        ru_embs = [ev.embed(seg) for seg in ru_segs]
        ru_centroid = np.mean(ru_embs, axis=0)
        ru_centroid /= np.linalg.norm(ru_centroid) + 1e-8
        ru_self_check = round(float(np.mean([np.dot(e, ru_centroid) for e in ru_embs])), 4)
        scen14 = {"female_target": "gt_RU-Alto-1", "heldout_self_sim": ru_self_check, "m2f": {}, "f2f": {}}
        for name, ref_obj, pref in [("alive", refs_main["alive"], "female_m2f_alive"), ("glock", refs_main["glock"], "female_m2f_glock"), ("lov0", lov0_clean_ref, "female_m2f_lov0")]:
            scen14["m2f"][name] = {}
            for st in (0.0, 6.0, 12.0):
                ow, _ = sf.read(str(gen_paths[f"{pref}_{int(st):+d}st"]["path"]), dtype="float32")
                scen14["m2f"][name][f"{int(st):+d}st"] = _eval_arbitrary_clip(ref_obj, ow, ru_centroid, ev, shift_st=st)
        for st in (-4.0, 0.0):
            ow, _ = sf.read(str(gen_paths[f"female_f2f_vs_{int(st):+d}st"]["path"]), dtype="float32")
            scen14["f2f"][f"vocalset_female_{int(st):+d}st"] = _eval_arbitrary_clip(xg_refs["vocalset_female_sustained"], ow, ru_centroid, ev, shift_st=st)
        if len(ru_segs) >= 2:
            r_self = []
            for i in range(2):
                rref = _build_arbitrary_seg_ref(ru_segs[i], f"ru_self_{i}", ev)
                ow, _ = sf.read(str(gen_paths[f"female_self_seg{i}"]["path"]), dtype="float32")
                r_self.append(_eval_arbitrary_clip(rref, ow, ru_centroid, ev, shift_st=0.0))
            scen14["f2f"]["self_recon_mean"] = {
                k: round(float(np.mean([m[k] for m in r_self])), 4)
                for k in ("ecapa_tgt", "ecapa_src", "cents", "harmonicity", "bw_hz")
            }
        report["scen14_female_target"] = scen14

    args.out.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(f"SAVED {args.out} ({args.out.stat().st_size} B)", flush=True)


if __name__ == "__main__":
    main()
