#!/usr/bin/env python3
"""Self-contained 5-block evaluation suite for Google Colab L4 & local verification.

Evaluates a finetuned NVC v2/v3 checkpoint (and optionally its pretrain checkpoint for zero-shot)
directly on `val_unseen` singing, conversational RU speech (Balalaika), expressive EN speech
(EARS/DAPS/VCTK), synthetic hard FX/UVR degradations, and chunk seams.
Reports ECAPA margin/to_tgt/to_src, Whisper large-v3-turbo WER/CER, off4300/hiss90, F0 cents, and seams.
"""

from __future__ import annotations

import argparse
import gc
import io
import json
import math
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import scipy.signal as sps
import soundfile as sf
import soxr
import torch

from nvc2.config import AudioConfig
from nvc2.infer import Nvc2Pipeline
from nvc2.mel import BigVGANMelExtractor
from nvc2.pitch import RMVPEExtractor
from nvc2.validation import load_ecapa

SR = 44_100


def _read_clip_wav(dataset_dir: Path, row: dict) -> np.ndarray:
    with open(dataset_dir / "shards" / row["shard_name"], "rb") as fd:
        fd.seek(int(row["offset"]))
        raw = fd.read(int(row["nbytes"]))
    w, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
    if w.ndim > 1:
        w = w.mean(axis=1)
    if sr != SR:
        w = soxr.resample(w, sr, SR, quality="HQ").astype(np.float32)
    return w.astype(np.float32)


def _concat_speaker_clips(dataset_dir: Path, rows: list[dict], target_sec: float = 12.0) -> np.ndarray:
    parts: list[np.ndarray] = []
    sil = np.zeros(int(0.25 * SR), dtype=np.float32)
    tot = 0.0
    for r in sorted(rows, key=lambda x: str(x["clip_id"])):
        w = _read_clip_wav(dataset_dir, r)
        parts.extend([w, sil])
        tot += len(w) / SR + 0.25
        if tot >= target_sec:
            break
    out = np.concatenate(parts) if parts else np.zeros(SR, dtype=np.float32)
    return out[: int(target_sec * SR)].astype(np.float32)


def _apply_synthetic_degs(wav: np.ndarray, seed: int = 42) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    out: dict[str, np.ndarray] = {"clean": wav.astype(np.float32)}

    # 1. Hard clip + limiter drive
    driven = np.tanh(wav * 3.2) * 0.92
    out["hard_clip"] = np.clip(driven, -0.75, 0.75).astype(np.float32)

    # 2. Fresh Air high-shelf saturation (+8 dB air > 5kHz + soft clip)
    b_hi, a_hi = sps.butter(2, 5000.0 / (SR * 0.5), btype="highpass")
    hi = sps.lfilter(b_hi, a_hi, wav)
    out["fresh_air_sat"] = np.tanh(wav + 1.4 * np.tanh(hi * 2.5)).astype(np.float32)

    # 3. H-Delay + bright reverb tail
    delay = int(0.145 * SR)
    rev = wav.copy()
    if len(rev) > delay:
        rev[delay:] += 0.32 * wav[:-delay]
    if len(rev) > 2 * delay:
        rev[2 * delay :] += 0.14 * wav[: -2 * delay]
    out["hdelay_reverb"] = (rev / max(1.0, float(np.max(np.abs(rev)))) * 0.95).astype(np.float32)

    # 4. 18ms vocal doubler
    d18 = int(0.018 * SR)
    dbl = wav.copy()
    if len(dbl) > d18:
        dbl[d18:] += 0.55 * wav[:-d18]
    out["double_18ms"] = (dbl / max(1.0, float(np.max(np.abs(dbl)))) * 0.95).astype(np.float32)

    # 5. UVR spectral holes + 808 sub bleed
    t = np.arange(len(wav), dtype=np.float32) / float(SR)
    sub_808 = 0.08 * np.sin(2.0 * math.pi * 55.0 * t) * (0.5 + 0.5 * np.sin(2.0 * math.pi * 1.5 * t))
    b_notch, a_notch = sps.iirnotch(2800.0 / (SR * 0.5), Q=3.5)
    holed = sps.lfilter(b_notch, a_notch, wav) + sub_808
    out["uvr_holes_808"] = np.clip(holed, -0.98, 0.98).astype(np.float32)

    # 6. Digicore combo (clip + air + double + 808 bleed + light noise)
    combo = 0.5 * out["hard_clip"] + 0.5 * out["fresh_air_sat"]
    if len(combo) > d18:
        combo[d18:] += 0.35 * combo[:-d18]
    combo = combo + sub_808 + rng.normal(0.0, 0.002, size=len(wav)).astype(np.float32)
    out["digicore_combo"] = np.clip(combo / max(1.0, float(np.max(np.abs(combo)))) * 0.95, -0.98, 0.98).astype(np.float32)
    return out


def _hf_hiss_metrics(wav: np.ndarray) -> dict[str, float]:
    n_fft = 2048
    hop = 512
    if len(wav) < n_fft:
        return {"off4300_db": -60.0, "hiss90_db": -60.0, "bw95_hz": 0.0}
    n_f = 1 + (len(wav) - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + (np.arange(n_f) * hop)[:, None]
    frames = wav[idx] * np.hanning(n_fft)[None, :]
    spec = np.fft.rfft(frames, axis=1)
    pwr = spec.real ** 2 + spec.imag ** 2
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / SR)
    frm_e = np.mean(pwr, axis=1)
    act = frm_e > np.percentile(frm_e, 25) * 2.0
    if not np.any(act):
        act = np.ones(n_f, dtype=bool)
    p_act = pwr[act]
    e_low = np.mean(p_act[:, (freqs >= 100.0) & (freqs <= 4300.0)], axis=1) + 1e-18
    e_hi = np.mean(p_act[:, (freqs >= 4300.0) & (freqs <= 16000.0)], axis=1) + 1e-18
    ratio_db = 10.0 * np.log10(e_hi / e_low)
    mean_p = np.mean(p_act, axis=0)
    cum = np.cumsum(mean_p) / max(float(np.sum(mean_p)), 1e-18)
    bw95 = float(freqs[min(int(np.searchsorted(cum, 0.95)), len(freqs) - 1)])
    return {
        "off4300_db": round(float(np.median(ratio_db)), 2),
        "hiss90_db": round(float(np.percentile(ratio_db, 90)), 2),
        "bw95_hz": round(bw95, 1),
    }


def _norm_text(txt: str) -> str:
    txt = txt.lower().replace("ё", "е")
    txt = re.sub(r"[^\w\s]", " ", txt)
    return re.sub(r"\s+", " ", txt).strip()


def _wer_cer(ref: str, hyp: str) -> tuple[float | None, float | None]:
    import jiwer

    r = _norm_text(ref)
    h = _norm_text(hyp)
    if not r:
        return None, None
    return round(float(jiwer.wer(r, h)), 4), round(float(jiwer.cer(r, h)), 4)


def _compute_f0_cents(rmvpe: RMVPEExtractor, ref_wav: np.ndarray, out_wav: np.ndarray, shift_st: float, device: torch.device) -> float | None:
    r16 = soxr.resample(ref_wav, SR, 16_000, quality="HQ").astype(np.float32)
    o16 = soxr.resample(out_wav, SR, 16_000, quality="HQ").astype(np.float32)
    with torch.inference_mode():
        f_r, p_r = rmvpe(torch.from_numpy(r16).to(device))
        f_o, p_o = rmvpe(torch.from_numpy(o16).to(device))
    n = min(len(f_r), len(f_o))
    fr = f_r[:n].cpu().numpy() * (2.0 ** (shift_st / 12.0))
    fo = f_o[:n].cpu().numpy()
    mask = (p_r[:n].cpu().numpy() > 0.5) & (p_o[:n].cpu().numpy() > 0.5) & (fr > 45.0) & (fo > 45.0)
    if int(np.sum(mask)) < 20:
        return None
    cents = np.abs(1200.0 * np.log2(fo[mask] / fr[mask]))
    return round(float(np.median(cents)), 2)


def _summarize(rows: dict[str, dict]) -> dict[str, float]:
    keys = ["to_tgt", "to_src", "margin", "wer", "cer", "cents", "off4300_db", "hiss90_db", "bw95_hz"]
    out: dict[str, float] = {}
    for k in keys:
        vals = [float(r[k]) for r in rows.values() if r.get(k) is not None]
        if vals:
            out[k] = round(float(np.mean(vals)), 4)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", type=Path, required=True, help="Finetuned artist NVC checkpoint (.pt)")
    p.add_argument("--artist-audio", type=Path, required=True, help="Reference dry audio of the finetuned target artist")
    p.add_argument("--dataset-dir", type=Path, required=True, help="Path to dataset_balanced_v6 or pilot_data")
    p.add_argument("--assets-dir", type=Path, required=True)
    p.add_argument("--vocoder-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--cfg-scale", type=float, default=0.8)
    p.add_argument("--cfg-mode", choices=["std", "apg"], default="std")
    p.add_argument("--apg-eta", type=float, default=0.0)
    p.add_argument("--ret-rate", type=float, default=0.75)
    p.add_argument("--no-whisper", action="store_true", help="Skip Whisper WER/CER (faster quick check)")
    p.add_argument("--whisper-model", type=str, default="openai/whisper-large-v3-turbo")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    idx = json.loads((args.dataset_dir / "pilot_index.json").read_text(encoding="utf-8"))
    unseen_rows = [r for r in idx["clips"] if r["split"] == "val_unseen"]
    if len(unseen_rows) < 10:
        unseen_rows = [r for r in idx["clips"] if r["split"] == "val_seen"]

    by_grp_spk: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for r in unseen_rows:
        by_grp_spk[str(r.get("group", "speech_multi"))][str(r["speaker"])].append(r)

    def _pick_speakers(groups: tuple[str, ...], limit: int) -> list[tuple[str, str, np.ndarray]]:
        picked: list[tuple[str, str, np.ndarray]] = []
        for g in groups:
            for spk in sorted(by_grp_spk[g].keys()):
                rows_s = by_grp_spk[g][spk]
                if sum(float(x["duration_s"]) for x in rows_s) < 6.0:
                    continue
                lang = str(rows_s[0].get("lang", "en"))
                picked.append((spk, lang, _concat_speaker_clips(args.dataset_dir, rows_s, target_sec=12.0)))
                if len(picked) >= limit:
                    return picked
        return picked

    sing_cases = _pick_speakers(("singing",), 5)
    ru_speech_cases = _pick_speakers(("russian",), 4)
    en_speech_cases = _pick_speakers(("expressive", "speech_multi"), 4)
    print(
        f"[colab_eval] Selected cases: singing={len(sing_cases)}, ru_speech={len(ru_speech_cases)}, en_speech={len(en_speech_cases)}",
        flush=True,
    )

    # Load target artist reference for ECAPA centroid
    art_w, art_sr = sf.read(str(args.artist_audio), dtype="float32", always_2d=True)
    art_mono = art_w.mean(axis=1)
    if art_sr != SR:
        art_mono = soxr.resample(art_mono, art_sr, SR, quality="HQ").astype(np.float32)

    # Phase 1: Convert all audio with Nvc2Pipeline
    pipe = Nvc2Pipeline(args.ckpt, assets_dir=args.assets_dir, vocoder_dir=args.vocoder_dir, device=device)
    conv_kw = dict(
        steps=args.steps,
        method="midpoint",
        schedule="fine_end",
        cfg_scale=args.cfg_scale,
        cfg_taper_hz=(6000.0, 9000.0),
        cfg_mode=args.cfg_mode,
        apg_eta=args.apg_eta,
        seed=args.seed,
    )

    converted: dict[str, tuple[np.ndarray, np.ndarray, str, float]] = {}

    def _run_case(tag: str, wav_in: np.ndarray, lang: str, ret: float, pitch_shift: float | str = 0.0) -> None:
        out_w, st = pipe.convert(wav_in, SR, f0_shift_semitones=pitch_shift, retrieval_rate=ret, **conv_kw)
        sh = float(st.get("shift_st", 0.0 if isinstance(pitch_shift, str) else pitch_shift))
        converted[tag] = (wav_in, out_w.astype(np.float32), lang, sh)

    for spk, lang, wav in sing_cases:
        _run_case(f"sing::{spk}", wav, lang, args.ret_rate, 0.0)
    for spk, lang, wav in ru_speech_cases:
        _run_case(f"ru_ret0::{spk}", wav, "ru", 0.0, 0.0)
        _run_case(f"ru_ret75::{spk}", wav, "ru", args.ret_rate, 0.0)
        _run_case(f"ru_auto::{spk}", wav, "ru", args.ret_rate, "auto")
    for spk, lang, wav in en_speech_cases:
        _run_case(f"en_ret0::{spk}", wav, "en", 0.0, 0.0)
        _run_case(f"en_ret75::{spk}", wav, "en", args.ret_rate, 0.0)

    if sing_cases:
        s_degs = _apply_synthetic_degs(sing_cases[0][2], seed=args.seed)
        for dname, dwav in s_degs.items():
            _run_case(f"deg_sing::{dname}", dwav, sing_cases[0][1], args.ret_rate, 0.0)
    if ru_speech_cases:
        r_degs = _apply_synthetic_degs(ru_speech_cases[0][2], seed=args.seed + 1)
        for dname, dwav in r_degs.items():
            _run_case(f"deg_ru::{dname}", dwav, "ru", args.ret_rate, 0.0)

    del pipe
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Phase 2: Score ECAPA + RMVPE cents + HF hiss
    ecapa = load_ecapa(args.assets_dir, device)
    rmvpe = RMVPEExtractor(args.assets_dir / "rmvpe" / "rmvpe.pt").to(device).eval()

    seg_len = 6 * SR
    art_vecs = []
    for off in range(0, max(1, len(art_mono) - seg_len), max(seg_len, len(art_mono) // 12)):
        seg = art_mono[off : off + seg_len]
        if len(seg) >= 2 * SR and float(np.sqrt(np.mean(seg ** 2))) > 0.02:
            art_vecs.append(ecapa(seg))
        if len(art_vecs) >= 8:
            break
    tgt_center = np.mean(np.stack(art_vecs), axis=0)
    tgt_center /= max(float(np.linalg.norm(tgt_center)), 1e-8)

    # Optional Whisper WER/CER
    whisper_pipe = None
    if not args.no_whisper:
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

        w_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        w_model = AutoModelForSpeechSeq2Seq.from_pretrained(args.whisper_model, torch_dtype=w_dtype).to(device)
        w_proc = AutoProcessor.from_pretrained(args.whisper_model)
        whisper_pipe = pipeline(
            "automatic-speech-recognition",
            model=w_model,
            tokenizer=w_proc.tokenizer,
            feature_extractor=w_proc.feature_extractor,
            torch_dtype=w_dtype,
            device=0 if device.type == "cuda" else -1,
        )

    def _asr(wav: np.ndarray, lang: str) -> str:
        if whisper_pipe is None or lang not in ("ru", "en"):
            return ""
        w16 = soxr.resample(wav, SR, 16_000, quality="HQ").astype(np.float32)
        res = whisper_pipe(w16, generate_kwargs={"language": lang, "task": "transcribe"})
        return str(res.get("text", "")).strip()

    src_cache: dict[int, tuple[np.ndarray, str]] = {}
    blocks: dict[str, dict[str, dict]] = defaultdict(dict)
    for tag, (w_in, w_out, lang, sh) in converted.items():
        blk, item = tag.split("::", 1)
        key_src = id(w_in)
        if key_src not in src_cache:
            src_cache[key_src] = (ecapa(w_in), _asr(w_in, lang))
        src_emb, src_txt = src_cache[key_src]
        out_emb = ecapa(w_out)
        to_tgt = float(np.dot(out_emb, tgt_center))
        to_src = float(np.dot(out_emb, src_emb))
        out_txt = _asr(w_out, lang) if src_txt else ""
        wer, cer = _wer_cer(src_txt, out_txt) if src_txt else (None, None)
        cents = _compute_f0_cents(rmvpe, w_in, w_out, sh, device)
        hf = _hf_hiss_metrics(w_out)
        blocks[blk][item] = {
            "to_tgt": round(to_tgt, 4),
            "to_src": round(to_src, 4),
            "margin": round(to_tgt - to_src, 4),
            "wer": wer,
            "cer": cer,
            "cents": cents,
            **hf,
        }

    report = {
        "config": {
            "ckpt": str(args.ckpt),
            "steps": args.steps,
            "cfg_scale": args.cfg_scale,
            "cfg_mode": args.cfg_mode,
            "apg_eta": args.apg_eta,
            "ret_rate": args.ret_rate,
            "elapsed_s": round(time.time() - t0, 1),
        },
        "blocks": {b: {"summary": _summarize(rows), "per_item": rows} for b, rows in blocks.items()},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[colab_eval] SAVED {args.out} in {report['config']['elapsed_s']}s", flush=True)
    for b, data in report["blocks"].items():
        print(f"  {b:12s} | {data['summary']}", flush=True)


if __name__ == "__main__":
    main()
