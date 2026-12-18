"""Phase 3B Empirical Vocoder A/B Gate: BigVGAN-v2 vs OpenVPI NSF-HiFiGAN 2024.02 vs PC-NSF-HiFiGAN 2025.02."""

from __future__ import annotations

import gc
import glob
import importlib.util
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
import torch
import torch.nn.functional as F

from nvc2.config import AudioConfig
from nvc2.engine import count_parameters, decode_bigvgan_context_trim, load_bigvgan_fp32
from nvc2.mel import BigVGANMelExtractor
from nvc2.pitch import align_f0_vuv_to_mel
from rvc_cfm.scripts.stage1_eval import active_6s_segments
from scripts.diag_metrics import DiagnosticEvaluator, _stft_44k, summarize_results
from scripts.diag_pass6_bottlenecks import MAIN_TRACKS, SR


def load_module(name: str, path: str | Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {name} from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def interp_f0_torch(f0_86: torch.Tensor) -> torch.Tensor:
    """Log-linear interpolation across unvoiced frames matching SingingVocoders/utils/wav2F0.py."""
    f0_np = f0_86[0].detach().cpu().numpy().copy()
    uv = f0_np <= 0.0
    if uv.any() and not uv.all():
        lf = np.log2(np.where(uv, 1.0, f0_np))
        lf[uv] = np.interp(np.where(uv)[0], np.where(~uv)[0], lf[~uv])
        return torch.from_numpy((2.0 ** lf).astype(np.float32)).unsqueeze(0).to(f0_86.device)
    return f0_86


def compact_summary(s: dict) -> dict:
    hiss = {
        cls: {
            "total_frames": s["hiss_py"][cls]["total_frames"],
            "floor": s["hiss_py"][cls]["mean_floor_delta_db"],
            "band": s["hiss_py"][cls]["mean_band_delta_db"],
        }
        for cls in ("vowel", "sibilant", "breath", "pause")
    }
    return {
        **{k: v for k, v in s.items() if k != "hiss_py"},
        "hiss_py": hiss,
    }


def simulate_cfm_mel(mel_gt: torch.Tensor, seed: int, sigma: float = 0.35) -> torch.Tensor:
    """Apply deterministic 3-frame box blur + additive N(0, sigma^2) noise in natural log-mel units."""
    blurred = F.avg_pool1d(mel_gt, kernel_size=3, stride=1, padding=1, count_include_pad=False)
    gen = torch.Generator(device=mel_gt.device).manual_seed(seed)
    noise = torch.randn(mel_gt.shape, device=mel_gt.device, dtype=mel_gt.dtype, generator=gen) * sigma
    return blurred + noise


def bigvgan_ckpt_size_mb() -> float:
    hf_home = os.environ.get("HF_HOME", os.path.expanduser("~/rvc_cfm_work/hf_cache"))
    snaps = sorted(glob.glob(os.path.join(hf_home, "hub", "models--nvidia--bigvgan_v2_44khz_128band_512x", "snapshots", "*")))
    if not snaps:
        return 0.0
    pt = Path(snaps[-1]) / "bigvgan_generator.pt"
    return round(pt.stat().st_size / (1024 ** 2), 2) if pt.is_file() else 0.0


def build_seg_ref(seg_wav: np.ndarray, name: str, src_centroid: np.ndarray, ev: DiagnosticEvaluator) -> dict:
    f0_src = ev.extract_f0_100hz(seg_wav)
    Ps, fr_s, freqs = _stft_44k(seg_wav, n_fft=2048, hop=441)
    return {
        "name": name,
        "wav_44": seg_wav.astype(np.float32),
        "src_centroid": src_centroid,
        "f0_src": f0_src,
        "Ps": Ps,
        "fr_s": fr_s,
        "freqs": freqs,
    }


def load_openvpi_generator(ckpt_dir: Path, nsf_models, device: torch.device):
    cfg = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))
    cfg.setdefault("mini_nsf", False)
    cfg.setdefault("noise_sigma", 0.0)
    gen = nsf_models.Generator(nsf_models.AttrDict(cfg))
    sd = torch.load(str(ckpt_dir / "model.ckpt"), map_location="cpu", weights_only=False)["generator"]
    gen.load_state_dict(sd, strict=True)
    gen.remove_weight_norm()
    gen = gen.eval().float().to(device)
    for p in gen.parameters():
        p.requires_grad_(False)
    ckpt_mb = round((ckpt_dir / "model.ckpt").stat().st_size / (1024 ** 2), 2)
    return gen, cfg, ckpt_mb


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_float32_matmul_precision("high")
    assets_dir = Path("assets")
    audio_dir = Path("audio")
    bigvgan_repo = Path("bigvgan")
    out_path = Path("eval/nvc2_pass7/vocoder_ab_3b.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    nsf_models = load_module("nsf_models", "vocoders/SingingVocoders/models/nsf_HiFigan/models.py")
    wav2mel = load_module("wav2mel", "vocoders/SingingVocoders/utils/wav2mel.py")

    print("=== [Phase 3B] Building 6 track refs & Lovern heldout segments ===", flush=True)
    ev = DiagnosticEvaluator(assets_dir, audio_dir, device)
    refs = {name: ev.build_src_ref(name, audio_dir / f"{name}.flac", st) for name, st in MAIN_TRACKS}

    lov, sr_l = sf.read(str(audio_dir / "lovern.flac"), dtype="float32", always_2d=True)
    lov = lov.mean(axis=1)
    if sr_l != SR:
        lov = soxr.resample(lov, sr_l, SR, quality="HQ").astype(np.float32)
    heldout = lov[-int(180.0 * SR) :]
    lov_segs = active_6s_segments(heldout, seg_s=6.0, gap_s=1.0, min_rms=0.03, max_n=12)
    held6_segs = [seg.astype(np.float32) for _, seg in lov_segs[:6]]
    shift2_segs = [seg.astype(np.float32) for _, seg in lov_segs[6:8]]

    held6_embs = [ev.embed(seg) for seg in held6_segs]
    orig_vs_tgt_mean = round(float(np.mean([np.dot(e, ev.tgt_centroid) for e in held6_embs])), 5)
    shift2_refs = [build_seg_ref(seg, f"lov_shift_{i}", ev.tgt_centroid, ev) for i, seg in enumerate(shift2_segs)]

    # Mel extractors
    bv_mel_ext = BigVGANMelExtractor(AudioConfig()).to(device)
    ov_mel_fn = wav2mel.PitchAdjustableMelSpectrogram(
        sample_rate=44100, n_fft=2048, win_length=2048, hop_length=512, f_min=40, f_max=16000, n_mels=128
    )

    def extract_bv_mel(wav_np: np.ndarray) -> torch.Tensor:
        with torch.no_grad():
            return bv_mel_ext(torch.from_numpy(wav_np).unsqueeze(0).to(device))

    def extract_ov_mel(wav_np: np.ndarray) -> torch.Tensor:
        with torch.no_grad():
            w_t = torch.from_numpy(wav_np).unsqueeze(0).to(device)
            return torch.log(torch.clamp(ov_mel_fn(w_t), min=1e-9))

    def extract_ov_f0(f0_100_np: np.ndarray, n_mel: int) -> torch.Tensor:
        f0_t = torch.from_numpy(f0_100_np.astype(np.float32)).unsqueeze(0).to(device)
        f0_86, _ = align_f0_vuv_to_mel(f0_t, (f0_t > 30.0).float(), n_mel, centered=True)
        return interp_f0_torch(f0_86)

    # Precompute clean & simulated mels + aligned F0 once so timing/VRAM measure vocoding fairly
    pre_bv = {"main": {}, "held6": []}
    pre_ov = {"main": {}, "held6": [], "shift2": []}
    for i, (tname, _) in enumerate(MAIN_TRACKS):
        w = refs[tname]["wav_44"]
        mb = extract_bv_mel(w)
        mo = extract_ov_mel(w)
        pre_bv["main"][tname] = (mb, simulate_cfm_mel(mb, 42 + i))
        pre_ov["main"][tname] = (mo, simulate_cfm_mel(mo, 42 + i), extract_ov_f0(refs[tname]["f0_src"], mo.shape[-1]))

    for j, seg in enumerate(held6_segs):
        mb = extract_bv_mel(seg)
        mo = extract_ov_mel(seg)
        f0_seg = ev.extract_f0_100hz(seg)
        pre_bv["held6"].append((mb, simulate_cfm_mel(mb, 142 + j)))
        pre_ov["held6"].append((mo, simulate_cfm_mel(mo, 142 + j), extract_ov_f0(f0_seg, mo.shape[-1])))

    for j, ref_s in enumerate(shift2_refs):
        mo = extract_ov_mel(ref_s["wav_44"])
        pre_ov["shift2"].append((mo, extract_ov_f0(ref_s["f0_src"], mo.shape[-1]), ref_s))

    base_vram_mb = torch.cuda.memory_allocated(device) / (1024 ** 2)

    results = {}
    vocoder_meta = {}
    f0_shift_results = {}

    def run_vocoder_bench(vkey: str, loader_fn, is_nsf: bool, mel_src: dict):
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        voc, cfg_info, ckpt_mb = loader_fn()
        params_m = round(count_parameters(voc) / 1e6, 2)
        model_vram_mb = round(torch.cuda.memory_allocated(device) / (1024 ** 2) - base_vram_mb, 1)

        # Warmup + silence_2s
        sil_w = np.zeros(2 * SR, dtype=np.float32)
        with torch.no_grad():
            if is_nsf:
                sm = extract_ov_mel(sil_w)
                sf0 = torch.zeros(1, sm.shape[-1], device=device)
                ys = voc(sm, sf0).squeeze().cpu().numpy()[: len(sil_w)]
            else:
                sm = extract_bv_mel(sil_w)
                ys = decode_bigvgan_context_trim(voc, sm.squeeze(0), sr=SR, hop_size=512, core_sec=6.0, ctx_frames=16, xfade_ms=15.0)[: len(sil_w)]
        sil_2s_db = round(20.0 * float(np.log10(float(np.sqrt(np.mean(ys.astype(np.float64) ** 2))) + 1e-12)), 2)

        vocoder_meta[vkey] = {
            "params_M": params_m,
            "ckpt_size_mb": ckpt_mb,
            "model_vram_mb": model_vram_mb,
            "silence_2s_db": sil_2s_db,
            "config_json": cfg_info,
        }

        for mode_idx, mode in enumerate(("clean", "cfm_sim")):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(device)
            rtfs = []
            pt = {}
            for tname, _ in MAIN_TRACKS:
                n_samp = len(refs[tname]["wav_44"])
                if is_nsf:
                    mel_clean, mel_sim, f0_t = mel_src["main"][tname]
                    mel_in = mel_clean if mode == "clean" else mel_sim
                else:
                    mel_clean, mel_sim = mel_src["main"][tname]
                    mel_in = mel_clean if mode == "clean" else mel_sim

                torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.no_grad():
                    if is_nsf:
                        wav_out = voc(mel_in, f0_t).squeeze().cpu().numpy()[:n_samp]
                    else:
                        wav_out = decode_bigvgan_context_trim(
                            voc, mel_in.squeeze(0), sr=SR, hop_size=512, core_sec=6.0, ctx_frames=16, xfade_ms=15.0
                        )[:n_samp]
                torch.cuda.synchronize()
                dt = time.perf_counter() - t0
                rtfs.append(dt / (n_samp / float(SR)))
                pt[tname] = ev.evaluate_track(refs[tname], wav_out.astype(np.float32))

            peak_mb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1)
            summ = compact_summary(summarize_results(pt))
            summ["mean_rtf"] = round(float(np.mean(rtfs)), 4)
            summ["peak_vram_mb"] = peak_mb
            summ["silence_2s_db"] = sil_2s_db

            rec_to_tgt = []
            rec_to_orig = []
            for j, seg in enumerate(held6_segs):
                if is_nsf:
                    mc, ms, f0_t = mel_src["held6"][j]
                    mi = mc if mode == "clean" else ms
                    with torch.no_grad():
                        rw = voc(mi, f0_t).squeeze().cpu().numpy()[: len(seg)]
                else:
                    mc, ms = mel_src["held6"][j]
                    mi = mc if mode == "clean" else ms
                    with torch.no_grad():
                        rw = decode_bigvgan_context_trim(
                            voc, mi.squeeze(0), sr=SR, hop_size=512, core_sec=6.0, ctx_frames=16, xfade_ms=15.0
                        )[: len(seg)]
                emb_r = ev.embed(rw.astype(np.float32))
                rec_to_tgt.append(round(float(np.dot(emb_r, ev.tgt_centroid)), 5))
                rec_to_orig.append(round(float(np.dot(emb_r, held6_embs[j])), 5))

            summ["lovern_heldout"] = {
                "orig_vs_tgt_centroid_mean": orig_vs_tgt_mean,
                "rec_vs_tgt_centroid_mean": round(float(np.mean(rec_to_tgt)), 5),
                "rec_vs_orig_ecapa_mean": round(float(np.mean(rec_to_orig)), 5),
                "rec_vs_orig_per_seg": rec_to_orig,
            }
            tag = f"{vkey}_{mode}"
            results[tag] = summ
            print(
                f"  [{tag:27s}] cents={summ['cents']:.2f} >100={summ['over100_pct']:.2f}% vuv={summ['voicing_err_pct']:.2f}% "
                f"harm={summ['harmonicity']:.4f} off43={summ['off4300']:.2f} h90={summ['hiss90']:+.2f} bw={summ['bw_hz']:.0f} "
                f"lov_orig={summ['lovern_heldout']['rec_vs_orig_ecapa_mean']:.4f} rtf={summ['mean_rtf']:.4f} vram={peak_mb:.0f}MB",
                flush=True,
            )

        if is_nsf:
            sh_res = {}
            for shift_st in (-6, 6):
                scale = 2.0 ** (shift_st / 12.0)
                seg_metrics = []
                for mo, f0_t, ref_s in mel_src["shift2"]:
                    with torch.no_grad():
                        y_sh = voc(mo, f0_t * scale).squeeze().cpu().numpy()[: len(ref_s["wav_44"])]
                    y_arr = y_sh.astype(np.float32)
                    shifted_ref = {
                        **ref_s,
                        "f0_src": np.where(ref_s["f0_src"] > 0.0, ref_s["f0_src"] * scale, 0.0).astype(np.float32),
                    }
                    m = ev.evaluate_track(shifted_ref, y_arr)
                    m["shift_ecapa_tgt"] = float(np.dot(ev.embed(y_arr), ev.tgt_centroid))
                    seg_metrics.append(m)
                key_s = f"shift_{shift_st:+d}st"
                sh_res[key_s] = {
                    "cents": round(float(np.mean([m["cents"] for m in seg_metrics])), 4),
                    "over100_pct": round(float(np.mean([m["over100_pct"] for m in seg_metrics])), 4),
                    "voicing_err_pct": round(float(np.mean([m["voicing_err_pct"] for m in seg_metrics])), 4),
                    "harmonicity": round(float(np.mean([m["harmonicity"] for m in seg_metrics])), 5),
                    "off1800": round(float(np.mean([m["off1800"] for m in seg_metrics])), 3),
                    "off4300": round(float(np.mean([m["off4300"] for m in seg_metrics])), 3),
                    "off8000": round(float(np.mean([m["off8000"] for m in seg_metrics])), 3),
                    "hiss90": round(float(np.mean([m["hiss90"] for m in seg_metrics])), 3),
                    "bw_hz": round(float(np.mean([m["bw_hz"] for m in seg_metrics])), 1),
                    "ecapa_tgt": round(float(np.mean([m["shift_ecapa_tgt"] for m in seg_metrics])), 5),
                }
                print(
                    f"  [{vkey} {key_s}] cents={sh_res[key_s]['cents']:.2f} >100={sh_res[key_s]['over100_pct']:.2f}% "
                    f"harm={sh_res[key_s]['harmonicity']:.4f} off43={sh_res[key_s]['off4300']:.2f} "
                    f"h90={sh_res[key_s]['hiss90']:+.2f} ecapa_tgt={sh_res[key_s]['ecapa_tgt']:.4f}",
                    flush=True,
                )
            f0_shift_results[vkey] = sh_res

        del voc
        gc.collect()
        torch.cuda.empty_cache()

    print("=== Bench 1: BigVGAN-v2 (FP32) ===", flush=True)
    run_vocoder_bench(
        "bigvgan_v2",
        lambda: (
            load_bigvgan_fp32(bigvgan_repo, device),
            {"sr": 44100, "n_mels": 128, "hop": 512, "fmin": 0, "fmax": 22050, "model": "nvidia/bigvgan_v2_44khz_128band_512x"},
            bigvgan_ckpt_size_mb(),
        ),
        False,
        pre_bv,
    )

    print("=== Bench 2: OpenVPI NSF-HiFiGAN 2024.02 (FP32) ===", flush=True)
    d24 = Path("vocoders/nsf_hifigan_2024/nsf_hifigan_44.1k_hop512_128bin_2024.02")
    run_vocoder_bench(
        "nsf_hifigan_2024",
        lambda: load_openvpi_generator(d24, nsf_models, device),
        True,
        pre_ov,
    )

    print("=== Bench 3: OpenVPI PC-NSF-HiFiGAN 2025.02 (FP32) ===", flush=True)
    d25 = Path("vocoders/pc_nsf_hifigan_2025/pc_nsf_hifigan_44.1k_hop512_128bin_2025.02")
    run_vocoder_bench(
        "pc_nsf_hifigan_2025",
        lambda: load_openvpi_generator(d25, nsf_models, device),
        True,
        pre_ov,
    )

    payload = {
        "vocoder_meta": vocoder_meta,
        "conditions": results,
        "f0_shift_stability_lov_segs_6_8": f0_shift_results,
    }
    out_path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    print(f"SAVED {out_path} ({out_path.stat().st_size} B)", flush=True)


if __name__ == "__main__":
    main()
