"""Zero-DSP Pass 9 evaluation across both OpenVPI vocoders at temp=1.0 and 6-9 kHz CFG taper."""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
import torch

from rvc_cfm.scripts.stage1_eval import active_6s_segments, prepare_stress_items
from scripts.diag_metrics import DiagnosticEvaluator, summarize_results
from scripts.diag_pass6_bottlenecks import MAIN_TRACKS, SR, load_track_30s

from .eval_pass8 import _build_seg_ref, _compact_hiss, _eval_self_recon, compute_mel_bias_db
from .infer import Nvc2Pipeline
from .mel import BigVGANMelExtractor
from .vocoder import load_pc_nsf_hifigan_fp32


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--pretrain", type=Path, default=Path("runs/nvc2_pass9_pilot/ckpt_12000.pt"))
    p.add_argument("--pretrain-log", type=Path, default=Path("runs/nvc2_pass9_pilot/train_log.jsonl"))
    p.add_argument("--finetune-log", type=Path, default=Path("runs/nvc2_pass9_lovern_ft/finetune_log.jsonl"))
    p.add_argument("--assets-dir", type=Path, default=Path("assets"))
    p.add_argument("--audio-dir", type=Path, default=Path("audio"))
    p.add_argument("--pilot-dir", type=Path, default=Path("pilot_data"))
    p.add_argument("--pc25-dir", type=Path, default=Path("vocoders/pc_nsf_hifigan_2025"))
    p.add_argument("--nsf24-dir", type=Path, default=Path("vocoders/nsf_hifigan_2024"))
    p.add_argument("--out-dir", type=Path, default=Path("eval/nvc2_pass9"))
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_float32_matmul_precision("high")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    pipe = Nvc2Pipeline(
        args.ckpt,
        assets_dir=args.assets_dir,
        vocoder_dir=args.pc25_dir,
        ref_pretrain=args.pretrain,
        device=device,
    )
    acfg = pipe.audio_cfg
    tracks_30s = {name: load_track_30s(args.audio_dir, name, st) for name, st in MAIN_TRACKS}
    stress_items = prepare_stress_items(args.pilot_dir)

    lov, sr_l = sf.read(str(args.audio_dir / "lovern.flac"), dtype="float32", always_2d=True)
    lov = lov.mean(axis=1)
    if sr_l != SR:
        lov = soxr.resample(lov, sr_l, SR, quality="HQ").astype(np.float32)
    heldout = lov[-int(180.0 * SR) :]
    lov_segs = active_6s_segments(heldout, seg_s=6.0, gap_s=1.0, min_rms=0.03, max_n=12)
    held6_segs = [seg.astype(np.float32) for _, seg in lov_segs[:6]]
    shift2_segs = [seg.astype(np.float32) for _, seg in lov_segs[6:8]]

    stress_shifts = {}
    for it in stress_items:
        w16 = soxr.resample(it["wav_44"], SR, 16_000, quality="HQ").astype(np.float32)
        f0_p, _ = pipe.rmvpe(torch.from_numpy(w16[: min(len(w16), 30 * 16_000)]).to(device))
        vf0 = f0_p[f0_p > 40.0]
        sh = 0.0
        if len(vf0) > 20:
            auto_st = 12.0 * math.log2(pipe.target_f0_median_hz / max(float(torch.median(vf0).item()), 40.0))
            if abs(auto_st) >= 3.0:
                sh = round(max(-12.0, min(12.0, auto_st)))
        stress_shifts[it["name"]] = sh

    configs = [
        {"tag": "P9_pc25_dry", "voc": "pc25", "cfg": 0.0, "taper": None, "ret": 0.0, "ref": False, "shift_ab": False},
        {"tag": "P9_pc25_ret75", "voc": "pc25", "cfg": 0.0, "taper": None, "ret": 0.75, "ref": False, "shift_ab": False},
        {"tag": "P9_pc25_pref06_t69_r0", "voc": "pc25", "cfg": 0.6, "taper": (6000.0, 9000.0), "ret": 0.0, "ref": True, "shift_ab": False},
        {"tag": "P9_pc25_pref08_t69_r75", "voc": "pc25", "cfg": 0.8, "taper": (6000.0, 9000.0), "ret": 0.75, "ref": True, "shift_ab": True},
        {"tag": "P9_nsf24_dry", "voc": "nsf24", "cfg": 0.0, "taper": None, "ret": 0.0, "ref": False, "shift_ab": False},
        {"tag": "P9_nsf24_ret75", "voc": "nsf24", "cfg": 0.0, "taper": None, "ret": 0.75, "ref": False, "shift_ab": False},
        {"tag": "P9_nsf24_pref06_t69_r0", "voc": "nsf24", "cfg": 0.6, "taper": (6000.0, 9000.0), "ret": 0.0, "ref": True, "shift_ab": False},
        {"tag": "P9_nsf24_pref08_t69_r75", "voc": "nsf24", "cfg": 0.8, "taper": (6000.0, 9000.0), "ret": 0.75, "ref": True, "shift_ab": True},
    ]

    _ = pipe.convert(np.zeros(SR, dtype=np.float32), SR, steps=4, seed=42)
    if device.type == "cuda":
        torch.cuda.synchronize()

    cur_voc = "pc25"
    generated: dict[str, dict] = {}
    for cfg in configs:
        if cfg["voc"] != cur_voc:
            del pipe.vocoder
            pipe.vocoder = load_pc_nsf_hifigan_fp32(args.nsf24_dir if cfg["voc"] == "nsf24" else args.pc25_dir, device)
            cur_voc = cfg["voc"]
            _ = pipe.convert(np.zeros(SR, dtype=np.float32), SR, steps=2, seed=42)

        tag = cfg["tag"]
        cdir = args.out_dir / tag
        cdir.mkdir(parents=True, exist_ok=True)
        sil_w, _ = pipe.convert(
            np.zeros(2 * SR, dtype=np.float32),
            SR,
            steps=12,
            cfg_scale=cfg["cfg"],
            cfg_taper_hz=cfg["taper"],
            retrieval_rate=cfg["ret"],
            temperature=1.0,
            use_ref_cfg=cfg["ref"],
            seed=42,
        )
        sil_db = round(20.0 * float(np.log10(np.sqrt(np.mean(sil_w.astype(np.float64) ** 2)) + 1e-12)), 2)

        rtfs = []
        track_paths = {}
        for tname, w30 in tracks_30s.items():
            out_w, timing = pipe.convert(
                w30,
                SR,
                steps=12,
                cfg_scale=cfg["cfg"],
                cfg_taper_hz=cfg["taper"],
                retrieval_rate=cfg["ret"],
                temperature=1.0,
                use_ref_cfg=cfg["ref"],
                seed=42,
            )
            rtfs.append(float(timing["rtf"]))
            wp = cdir / f"{tname}_30s.wav"
            sf.write(str(wp), out_w, SR, subtype="PCM_16")
            track_paths[tname] = wp

        stress_paths = {}
        for it in stress_items:
            sname = it["name"]
            out_s, _ = pipe.convert(
                it["wav_44"],
                SR,
                f0_shift_semitones=stress_shifts[sname],
                steps=12,
                cfg_scale=cfg["cfg"],
                cfg_taper_hz=cfg["taper"],
                retrieval_rate=cfg["ret"],
                temperature=1.0,
                use_ref_cfg=cfg["ref"],
                seed=42,
            )
            sp = cdir / f"{sname}.wav"
            sf.write(str(sp), out_s, SR, subtype="PCM_16")
            stress_paths[sname] = sp

        recon_wavs = [
            pipe.convert(
                seg,
                SR,
                steps=12,
                cfg_scale=cfg["cfg"],
                cfg_taper_hz=cfg["taper"],
                retrieval_rate=cfg["ret"],
                temperature=1.0,
                use_ref_cfg=cfg["ref"],
                seed=42,
            )[0]
            for seg in held6_segs
        ]

        shift_wavs = {}
        if cfg["shift_ab"]:
            for shift_st in (-6.0, 6.0):
                key_s = f"shift_{int(shift_st):+d}st"
                shift_wavs[key_s] = [
                    pipe.convert(
                        seg,
                        SR,
                        f0_shift_semitones=shift_st,
                        steps=12,
                        cfg_scale=cfg["cfg"],
                        cfg_taper_hz=cfg["taper"],
                        retrieval_rate=cfg["ret"],
                        temperature=1.0,
                        use_ref_cfg=cfg["ref"],
                        seed=42,
                    )[0]
                    for seg in shift2_segs
                ]

        generated[tag] = {
            "silence_2s_db": sil_db,
            "mean_rtf": round(float(np.mean(rtfs)), 4),
            "track_paths": track_paths,
            "stress_paths": stress_paths,
            "recon_wavs": recon_wavs,
            "shift_wavs": shift_wavs,
        }
        print(f"  [gen {tag:24s}] rtf={generated[tag]['mean_rtf']:.4f} sil2s={sil_db:.2f}dB", flush=True)

    del pipe
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    ev = DiagnosticEvaluator(args.assets_dir, args.audio_dir, device)
    mel_ext = BigVGANMelExtractor(acfg).to(device)
    refs = {name: ev.build_src_ref(name, args.audio_dir / f"{name}.flac", st) for name, st in MAIN_TRACKS}
    stress_src_embs = {it["name"]: ev.embed(it["wav_44"]) for it in stress_items}
    held6_embs = [ev.embed(seg) for seg in held6_segs]
    orig_vs_tgt_mean = round(float(np.mean([np.dot(e, ev.tgt_centroid) for e in held6_embs])), 4)
    held6_f0s = [ev.extract_f0_100hz(seg) for seg in held6_segs]
    shift2_refs = [_build_seg_ref(seg, f"lov_shift_{i}", ev.tgt_centroid, ev) for i, seg in enumerate(shift2_segs)]

    summary = {}
    per_track = {}
    stress_summary = {}
    self_recon_summary = {}
    f0_shift_summary = {}

    for cfg in configs:
        tag = cfg["tag"]
        g = generated[tag]
        pt = {}
        bias_pairs = []
        for tname, wp in g["track_paths"].items():
            wav_g = sf.read(str(wp), dtype="float32")[0]
            pt[tname] = ev.evaluate_track(refs[tname], wav_g)
            bias_pairs.append((refs[tname]["wav_44"], wav_g, refs[tname]["f0_src"]))

        per_track[tag] = {
            tname: {
                **{k: v for k, v in m.items() if k != "hiss_py"},
                "hiss_floor_delta_db": {c: m["hiss_py"]["classes"][c].get("floor_delta_db") for c in ("vowel", "sibilant", "breath", "pause")},
                "hiss_band_delta_db": {c: m["hiss_py"]["classes"][c].get("band_delta_db") for c in ("vowel", "sibilant", "breath", "pause")},
            }
            for tname, m in pt.items()
        }
        s = _compact_hiss(summarize_results(pt))
        s["mean_rtf"] = g["mean_rtf"]
        s["silence_2s_db"] = g["silence_2s_db"]
        s["mel_bias_db"] = compute_mel_bias_db(bias_pairs, mel_ext, acfg, device)
        summary[tag] = s

        st_res = {}
        for sname, sp in g["stress_paths"].items():
            w_s, _ = sf.read(str(sp), dtype="float32")
            emb_o = ev.embed(w_s)
            to_tgt = float(np.dot(emb_o, ev.tgt_centroid))
            to_src = float(np.dot(emb_o, stress_src_embs[sname]))
            st_res[sname] = {
                "shift_st": stress_shifts[sname],
                "to_tgt": round(to_tgt, 4),
                "to_src": round(to_src, 4),
                "margin": round(to_tgt - to_src, 4),
            }
        stress_summary[tag] = st_res

        sr_res = _eval_self_recon(
            held6_segs,
            held6_embs,
            orig_vs_tgt_mean,
            g["recon_wavs"],
            held6_f0s,
            ev,
            mel_ext,
            acfg,
            device,
        )
        self_recon_summary[tag] = sr_res

        if g["shift_wavs"]:
            sh_res = {}
            for shift_st in (-6.0, 6.0):
                key_s = f"shift_{int(shift_st):+d}st"
                scale = 2.0 ** (shift_st / 12.0)
                seg_ms = []
                for ref_s, y_sh in zip(shift2_refs, g["shift_wavs"][key_s]):
                    y_arr = y_sh[: len(ref_s["wav_44"])].astype(np.float32)
                    shifted_ref = {
                        **ref_s,
                        "f0_src": np.where(ref_s["f0_src"] > 0.0, ref_s["f0_src"] * scale, 0.0).astype(np.float32),
                    }
                    m = ev.evaluate_track(shifted_ref, y_arr)
                    m["shift_ecapa_tgt"] = float(np.dot(ev.embed(y_arr), ev.tgt_centroid))
                    seg_ms.append(m)
                sh_res[key_s] = {
                    "cents": round(float(np.mean([m["cents"] for m in seg_ms])), 4),
                    "over100_pct": round(float(np.mean([m["over100_pct"] for m in seg_ms])), 4),
                    "voicing_err_pct": round(float(np.mean([m["voicing_err_pct"] for m in seg_ms])), 4),
                    "harmonicity": round(float(np.mean([m["harmonicity"] for m in seg_ms])), 5),
                    "off1800": round(float(np.mean([m["off1800"] for m in seg_ms])), 3),
                    "off4300": round(float(np.mean([m["off4300"] for m in seg_ms])), 3),
                    "off8000": round(float(np.mean([m["off8000"] for m in seg_ms])), 3),
                    "hiss90": round(float(np.mean([m["hiss90"] for m in seg_ms])), 3),
                    "bw_hz": round(float(np.mean([m["bw_hz"] for m in seg_ms])), 1),
                    "ecapa_tgt": round(float(np.mean([m["shift_ecapa_tgt"] for m in seg_ms])), 5),
                }
            f0_shift_summary[tag] = sh_res

        vf = s["hiss_py"]["vowel"]["mean_floor_delta_db"]
        print(
            f"  [eval {tag:24s}] ecapa={s['ecapa_margin']:+.4f} (tgt={s['ecapa_tgt']:.4f}, src={s['ecapa_src']:.4f}) "
            f"cents={s['cents']:.2f} >100={s['over100_pct']:.2f}% harm={s['harmonicity']:.4f} "
            f"off43={s['off4300']:.2f} h90={s['hiss90']:+.2f} vf={[round(x, 2) for x in vf]} "
            f"| lov_o={sr_res['rec_vs_orig_ecapa_mean']:.4f} lov_t={sr_res['rec_vs_tgt_centroid_mean']:.4f}",
            flush=True,
        )

    pretrain_vals = []
    if args.pretrain_log.is_file():
        for line in args.pretrain_log.read_text(encoding="utf-8").splitlines():
            obj = json.loads(line)
            if "val" in obj:
                pretrain_vals.append({"step": obj["step"], **{k: v for k, v in obj["val"].items() if k != "pairs"}, "stop_reason": obj.get("stop_reason")})

    finetune_summary = {}
    if args.finetune_log.is_file():
        ft_rows = [json.loads(l) for l in args.finetune_log.read_text(encoding="utf-8").splitlines() if l.strip()]
        if ft_rows:
            finetune_summary = {
                "first": ft_rows[0],
                "last": ft_rows[-1],
                "peak_vram_mb": max(float(r.get("peak_vram_mb", 0.0)) for r in ft_rows),
            }

    payload = {
        "ckpt": str(args.ckpt),
        "pretrain": str(args.pretrain),
        "audio_cfg": {
            "sr": acfg.sr,
            "fmin": acfg.fmin,
            "fmax": acfg.fmax,
            "mel_mean": acfg.mel_mean,
            "mel_std": acfg.mel_std,
            "vocoder_type": acfg.vocoder_type,
        },
        "pretrain_val_trajectory": pretrain_vals,
        "finetune_summary": finetune_summary,
        "summary_table": summary,
        "stress": stress_summary,
        "lovern_self_recon": self_recon_summary,
        "f0_shift_stability_lov_segs_6_8": f0_shift_summary,
        "per_track": per_track,
    }
    out_json = args.out_dir / "pass9_pilot_eval.json"
    out_json.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    print(f"SAVED {out_json} ({out_json.stat().st_size} B)", flush=True)


if __name__ == "__main__":
    main()
