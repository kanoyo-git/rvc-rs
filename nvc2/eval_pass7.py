"""Zero-DSP Pass 7 evaluation across 6 main tracks, 3 stress clips, heldout recon, and silence."""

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

from .infer import Nvc2Pipeline


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--pretrain-log", type=Path, default=Path("runs/nvc2_pass7_pilot/train_log.jsonl"))
    p.add_argument("--assets-dir", type=Path, default=Path("assets"))
    p.add_argument("--audio-dir", type=Path, default=Path("audio"))
    p.add_argument("--pilot-dir", type=Path, default=Path("pilot_data"))
    p.add_argument("--bigvgan-repo", type=Path, default=Path("bigvgan"))
    p.add_argument("--out-dir", type=Path, default=Path("eval/nvc2_pass7"))
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_float32_matmul_precision("high")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    pipe = Nvc2Pipeline(args.ckpt, assets_dir=args.assets_dir, bigvgan_repo=args.bigvgan_repo, device=device)
    tracks_30s = {name: load_track_30s(args.audio_dir, name, st) for name, st in MAIN_TRACKS}
    stress_items = prepare_stress_items(args.pilot_dir)

    lov, sr_l = sf.read(str(args.audio_dir / "lovern.flac"), dtype="float32", always_2d=True)
    lov = lov.mean(axis=1)
    if sr_l != SR:
        lov = soxr.resample(lov, sr_l, SR, quality="HQ").astype(np.float32)
    heldout = lov[-int(180.0 * SR) :]
    lov_segs = active_6s_segments(heldout, seg_s=6.0, gap_s=1.0, min_rms=0.03, max_n=12)
    self_recon_segs = [seg for _, seg in lov_segs[6:8]]

    # Precompute auto F0 shift per stress item using pipeline RMVPE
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
        {"tag": "P7_pure_dry", "steps": 12, "cfg": 0.0, "taper": False, "temp": 1.0, "ret": 0.0},
        {"tag": "P7_dry_ret", "steps": 12, "cfg": 0.0, "taper": False, "temp": 1.0, "ret": 0.5},
        {"tag": "P7_freq_cfg_noret", "steps": 12, "cfg": 0.35, "taper": True, "temp": 0.9, "ret": 0.0},
        {"tag": "P7_freq_cfg_ret", "steps": 12, "cfg": 0.35, "taper": True, "temp": 0.9, "ret": 0.5},
    ]

    _ = pipe.convert(np.zeros(SR, dtype=np.float32), SR, steps=4, seed=42)
    if device.type == "cuda":
        torch.cuda.synchronize()

    generated: dict[str, dict] = {}
    for cfg in configs:
        tag = cfg["tag"]
        cdir = args.out_dir / tag
        cdir.mkdir(parents=True, exist_ok=True)
        sil_w, _ = pipe.convert(
            np.zeros(2 * SR, dtype=np.float32),
            SR,
            steps=cfg["steps"],
            cfg_scale=cfg["cfg"],
            cfg_taper_4k_6k=cfg["taper"],
            retrieval_rate=cfg["ret"],
            temperature=cfg["temp"],
            seed=42,
        )
        sil_db = round(20.0 * float(np.log10(np.sqrt(np.mean(sil_w.astype(np.float64) ** 2)) + 1e-12)), 2)

        rtfs = []
        track_paths = {}
        for tname, w30 in tracks_30s.items():
            out_w, timing = pipe.convert(
                w30,
                SR,
                steps=cfg["steps"],
                cfg_scale=cfg["cfg"],
                cfg_taper_4k_6k=cfg["taper"],
                retrieval_rate=cfg["ret"],
                temperature=cfg["temp"],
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
                steps=cfg["steps"],
                cfg_scale=cfg["cfg"],
                cfg_taper_4k_6k=cfg["taper"],
                retrieval_rate=cfg["ret"],
                temperature=cfg["temp"],
                seed=42,
            )
            sp = cdir / f"{sname}.wav"
            sf.write(str(sp), out_s, SR, subtype="PCM_16")
            stress_paths[sname] = sp

        recon_wavs = []
        for s_seg in self_recon_segs:
            rw, _ = pipe.convert(
                s_seg,
                SR,
                steps=cfg["steps"],
                cfg_scale=cfg["cfg"],
                cfg_taper_4k_6k=cfg["taper"],
                retrieval_rate=cfg["ret"],
                temperature=cfg["temp"],
                seed=42,
            )
            recon_wavs.append(rw)

        generated[tag] = {
            "silence_2s_db": sil_db,
            "mean_rtf": round(float(np.mean(rtfs)), 4),
            "track_paths": track_paths,
            "stress_paths": stress_paths,
            "recon_wavs": recon_wavs,
        }
        print(f"  [gen {tag:18s}] rtf={generated[tag]['mean_rtf']:.4f} sil2s={sil_db:.2f}dB", flush=True)

    del pipe
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    ev = DiagnosticEvaluator(args.assets_dir, args.audio_dir, device)
    refs = {name: ev.build_src_ref(name, args.audio_dir / f"{name}.flac", st) for name, st in MAIN_TRACKS}
    stress_src_embs = {it["name"]: ev.embed(it["wav_44"]) for it in stress_items}

    summary = {}
    per_track = {}
    stress_summary = {}
    self_recon_summary = {}

    for cfg in configs:
        tag = cfg["tag"]
        g = generated[tag]
        pt = {tname: ev.evaluate_track(refs[tname], sf.read(str(wp), dtype="float32")[0]) for tname, wp in g["track_paths"].items()}
        per_track[tag] = {
            tname: {
                **{k: v for k, v in m.items() if k != "hiss_py"},
                "hiss_floor_delta_db": {c: m["hiss_py"]["classes"][c].get("floor_delta_db") for c in ("vowel", "sibilant", "breath", "pause")},
                "hiss_band_delta_db": {c: m["hiss_py"]["classes"][c].get("band_delta_db") for c in ("vowel", "sibilant", "breath", "pause")},
            }
            for tname, m in pt.items()
        }
        s = summarize_results(pt)
        s["mean_rtf"] = g["mean_rtf"]
        s["silence_2s_db"] = g["silence_2s_db"]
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
        self_recon_scores = [round(float(np.dot(ev.embed(rw), ev.tgt_centroid)), 4) for rw in g["recon_wavs"]]
        self_recon_summary[tag] = {
            "scores": self_recon_scores,
            "mean": round(float(np.mean(self_recon_scores)), 4) if self_recon_scores else 0.0,
        }
        print(
            f"  [eval {tag:18s}] ecapa={s['ecapa_margin']:+.4f} (tgt={s['ecapa_tgt']:.4f}, src={s['ecapa_src']:.4f}) "
            f"cents={s['cents']:.2f} >100={s['over100_pct']:.2f}% vuv={s['voicing_err_pct']:.2f}% harm={s['harmonicity']:.4f} "
            f"off43={s['off4300']:.2f} v6k={s['voice6k']:.2f} h90={s['hiss90']:+.2f} sil={s['silence']}",
            flush=True,
        )

    pretrain_vals = []
    if args.pretrain_log.is_file():
        for line in args.pretrain_log.read_text(encoding="utf-8").splitlines():
            obj = json.loads(line)
            if "val" in obj:
                pretrain_vals.append({"step": obj["step"], **{k: v for k, v in obj["val"].items() if k != "pairs"}, "stop_reason": obj.get("stop_reason")})

    payload = {
        "ckpt": str(args.ckpt),
        "pretrain_val_trajectory": pretrain_vals,
        "summary_table": summary,
        "stress": stress_summary,
        "lovern_self_recon": self_recon_summary,
        "per_track": per_track,
    }
    (args.out_dir / "pass7_eval.json").write_text(json.dumps(payload, indent=2, allow_nan=False))
    (args.out_dir / "pass7_pilot_eval.json").write_text(json.dumps(payload, indent=2, allow_nan=False))
    print("PASS 7 EVALUATION COMPLETE.", flush=True)


if __name__ == "__main__":
    main()
