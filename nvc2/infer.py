"""Chunked mel-space OLA + context-trimmed BigVGAN-v2 FP32 inference for NVC v2 (zero DSP)."""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
import torch
import torch.nn.functional as F

from .bottleneck import InvBottleneck
from .config import AudioConfig, ModelConfig
from .content import MaskedHubertExtractor, normalize_content, resample_content_to_mel
from .engine import decode_bigvgan_context_trim, load_bigvgan_fp32
from .mel import BigVGANMelExtractor, build_harmonic_mel_comb, extract_log_rms_86hz
from .model import Nvc2Cfm
from .pitch import RMVPEExtractor, align_f0_vuv_to_mel, encode_f0_features
from .retrieval import ArtistIndex
from .vocoder import decode_pc_nsf_context_trim, load_pc_nsf_hifigan_fp32


class Nvc2Pipeline:
    """Zero-DSP end-to-end 44.1 kHz inference pipeline."""

    def __init__(
        self,
        ckpt_path: str | Path,
        assets_dir: str | Path = "assets",
        bigvgan_repo: str | Path = "bigvgan",
        vocoder_dir: str | Path = "vocoders/pc_nsf_hifigan_2025",
        ref_pretrain: str | Path | None = None,
        device: torch.device | None = None,
    ) -> None:
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        blob = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        self.audio_cfg = AudioConfig.from_dict(blob["audio_cfg"])
        self.model_cfg = ModelConfig.from_dict(blob["model_cfg"])
        self.target_f0_median_hz = float(blob.get("target_f0_median_hz", 220.0))
        self.target_active_rms = float(blob.get("target_active_rms", 0.0))

        self.bottleneck = InvBottleneck(
            in_dim=self.model_cfg.content_in_dim,
            bottleneck_dim=self.model_cfg.bottleneck_dim,
            out_dim=self.model_cfg.content_dim,
            use_bn=self.model_cfg.use_bn_bottleneck,
        )
        self.bottleneck.load_state_dict(blob["bottleneck"], strict=True)
        self.bottleneck.eval().to(self.device)

        self.cfm = Nvc2Cfm(self.model_cfg)
        self.cfm.load_state_dict(blob["cfm"], strict=True)
        self.cfm.eval().to(self.device)

        self.ref_cfm = None
        if ref_pretrain is not None:
            ref_blob = torch.load(str(ref_pretrain), map_location="cpu", weights_only=False)
            self.ref_cfm = Nvc2Cfm(ModelConfig.from_dict(ref_blob["model_cfg"]))
            self.ref_cfm.load_state_dict(ref_blob["cfm"], strict=True)
            self.ref_cfm.eval().to(self.device)

        self.index = ArtistIndex(blob["artist_index"], self.model_cfg.content_in_dim, self.device) if "artist_index" in blob else None

        assets = Path(assets_dir)
        self.extractor = MaskedHubertExtractor(
            assets / self.model_cfg.encoder_name,
            layer=self.model_cfg.encoder_layer,
            do_normalize=self.model_cfg.do_normalize,
            dtype=torch.bfloat16,
        ).to(self.device)
        self.rmvpe = RMVPEExtractor(assets / "rmvpe" / "rmvpe.pt").to(self.device)
        self.mel_ext = BigVGANMelExtractor(self.audio_cfg).to(self.device)
        if self.audio_cfg.vocoder_type == "pc_nsf_hifigan":
            self.vocoder = load_pc_nsf_hifigan_fp32(vocoder_dir, self.device)
        else:
            self.vocoder = load_bigvgan_fp32(bigvgan_repo, self.device)

    @torch.no_grad()
    def _extract_full_f0(self, wav_44: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        wav_16 = soxr.resample(wav_44, self.audio_cfg.sr, self.audio_cfg.analysis_sr, quality="HQ").astype(np.float32)
        if len(wav_44) <= 60 * self.audio_cfg.sr:
            return self.rmvpe(torch.from_numpy(wav_16).to(self.device))

        hop_16 = 160
        total_100 = len(wav_16) // hop_16 + 1
        f0_full = torch.zeros(total_100, device=self.device, dtype=torch.float32)
        vuv_full = torch.zeros(total_100, device=self.device, dtype=torch.float32)
        core_f = 1400  # 14.0s core within 15.0s window (0.5s ctx each side)
        ctx_f = 50
        for s_f in range(0, total_100, core_f):
            e_f = min(total_100, s_f + core_f)
            pad_l = min(s_f, ctx_f)
            w_start = (s_f - pad_l) * hop_16
            w_end = min(len(wav_16), (e_f + ctx_f) * hop_16)
            f0_c, vuv_c = self.rmvpe(torch.from_numpy(wav_16[w_start:w_end]).to(self.device))
            take = min(e_f - s_f, max(0, f0_c.shape[0] - pad_l))
            f0_full[s_f : s_f + take] = f0_c[pad_l : pad_l + take]
            vuv_full[s_f : s_f + take] = vuv_c[pad_l : pad_l + take]
        return f0_full, vuv_full

    @torch.no_grad()
    def convert(
        self,
        wav_in: np.ndarray,
        sr_in: int,
        spk_id: int = 0,
        f0_shift_semitones: float | str = 0.0,
        steps: int = 12,
        schedule: str = "fine_end",
        method: str = "midpoint",
        cfg_scale: float = 0.0,
        cfg_taper_4k_6k: bool = False,
        cfg_taper_hz: tuple[float, float] | None = None,
        retrieval_rate: float = 0.0,
        temperature: float = 1.0,
        use_ref_cfg: bool = False,
        match_input_rms: bool = True,
        whisper_safe_rms: bool = True,
        seed: int = 42,
    ) -> tuple[np.ndarray, dict[str, float]]:
        t0 = time.perf_counter()
        if use_ref_cfg and self.ref_cfm is None:
            raise ValueError("use_ref_cfg=True requires ref_pretrain")
        if wav_in.ndim > 1:
            wav_in = wav_in.mean(axis=1)
        wav_44 = soxr.resample(wav_in.astype(np.float32), sr_in, self.audio_cfg.sr, quality="HQ").astype(np.float32) if sr_in != self.audio_cfg.sr else wav_in.astype(np.float32)
        orig_len = len(wav_44)

        rms_gain = 1.0
        if match_input_rms and self.target_active_rms > 0.01 and orig_len > 0:
            win_n = max(1, self.audio_cfg.sr // 2)
            wins = [wav_44[i : i + win_n] for i in range(0, orig_len - win_n + 1, win_n)] if orig_len >= win_n else [wav_44]
            active_thr = 0.0018 if whisper_safe_rms else 0.0056
            active_rms = [float(np.sqrt(np.mean(w.astype(np.float64) ** 2))) for w in wins if float(np.sqrt(np.mean(w.astype(np.float64) ** 2))) > active_thr]
            if active_rms:
                med_rms = float(np.median(active_rms))
                max_g = 4.0
                if whisper_safe_rms and med_rms < 0.015:
                    probe_44 = wav_44[: min(orig_len, 15 * self.audio_cfg.sr)]
                    p_scale = min(0.08 / max(med_rms, 1e-5), 0.90 / max(float(np.max(np.abs(probe_44))), 1e-5))
                    p16 = soxr.resample((probe_44 * p_scale).astype(np.float32), self.audio_cfg.sr, self.audio_cfg.analysis_sr, quality="HQ").astype(np.float32)
                    f0_p, vuv_p = self.rmvpe(torch.from_numpy(p16).to(self.device))
                    voiced_ratio = float(((f0_p > 40.0) & (vuv_p > 0.15)).float().mean().item())
                    max_g = 2.0 if voiced_ratio < 0.18 else 8.0
                g = max(0.25, min(max_g, self.target_active_rms / med_rms))
                pk = float(np.max(np.abs(wav_44)))
                if pk > 1e-6:
                    g = min(g, 0.98 / pk)
                rms_gain = g
                wav_44 = (wav_44 * g).astype(np.float32)

        hop = self.audio_cfg.hop_size
        rem = orig_len % hop
        if rem > 0:
            wav_44 = np.pad(wav_44, (0, hop - rem))

        f0_100_full, vuv_100_full = self._extract_full_f0(wav_44)

        if isinstance(f0_shift_semitones, str) and f0_shift_semitones == "auto":
            voiced_vals = f0_100_full[: min(len(f0_100_full), 3000)]
            voiced_vals = voiced_vals[voiced_vals > 40.0]
            if len(voiced_vals) > 20:
                st = 12.0 * math.log2(self.target_f0_median_hz / max(float(torch.median(voiced_vals).item()), 40.0))
                shift_st = float(max(-12.0, min(12.0, st)))
            else:
                shift_st = 0.0
        else:
            shift_st = float(f0_shift_semitones)

        taper_band = cfg_taper_hz if cfg_taper_hz is not None else ((4000.0, 6000.0) if cfg_taper_4k_6k else None)
        if taper_band is not None and cfg_scale > 0.0:
            lo_hz, hi_hz = float(taper_band[0]), float(taper_band[1])
            cfg_arg: float | torch.Tensor = (
                torch.clamp((hi_hz - self.mel_ext.mel_centers_hz) / max(hi_hz - lo_hz, 1.0), 0.0, 1.0) * float(cfg_scale)
            ).view(1, self.audio_cfg.n_mels, 1)
        else:
            cfg_arg = float(cfg_scale)

        chunk_frames = round(6.0 * self.audio_cfg.sr / hop)
        ov_frames = round(1.0 * self.audio_cfg.sr / hop)
        chunk_samp = chunk_frames * hop
        stride_samp = (chunk_frames - ov_frames) * hop
        total_frames = max(1, len(wav_44) // hop)

        mel_accum = torch.zeros((self.audio_cfg.n_mels, total_frames), device=self.device, dtype=torch.float32)
        mel_w = torch.zeros((1, total_frames), device=self.device, dtype=torch.float32)
        spk_t = torch.tensor([spk_id], device=self.device, dtype=torch.long)
        pitch_scale = 2.0 ** (shift_st / 12.0)
        if abs(shift_st) > 1e-4:
            f0_100_full = torch.where(f0_100_full > 30.0, (f0_100_full * pitch_scale).clamp(40.0, 1200.0), f0_100_full)
        f0_86_full, vuv_86_full = align_f0_vuv_to_mel(f0_100_full.unsqueeze(0), vuv_100_full.unsqueeze(0), total_frames, centered=True)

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

            seg_16 = soxr.resample(seg_44, self.audio_cfg.sr, self.audio_cfg.analysis_sr, quality="HQ").astype(np.float32)
            f_start = pos // hop
            f_avail = min(total_frames, f_start + n_frames) - f_start
            f0_86 = f0_86_full[:, f_start : f_start + f_avail]
            vuv_86 = vuv_86_full[:, f_start : f_start + f_avail]
            if f_avail < n_frames:
                f0_86 = F.pad(f0_86, (0, n_frames - f_avail))
                vuv_86 = F.pad(vuv_86, (0, n_frames - f_avail))
            f0_feats = encode_f0_features(f0_86, vuv_86, harmonics=self.model_cfg.f0_harmonics)
            harm_mel = build_harmonic_mel_comb(f0_86, vuv_86, self.mel_ext) if self.model_cfg.use_harm_comb else None
            rms_norm = extract_log_rms_86hz(torch.from_numpy(seg_44).to(self.device), self.audio_cfg).unsqueeze(0)

            w16_t = torch.from_numpy(seg_16).to(self.device).unsqueeze(0)
            len16 = torch.tensor([len(seg_16)], device=self.device, dtype=torch.long)
            h50, m50 = self.extractor(w16_t, len16)
            h_in, act50 = normalize_content(h50, w16_t, len16, m50, content_norm=self.model_cfg.content_norm, rms_db_thr=self.model_cfg.active_in_rms_db)
            if retrieval_rate > 0.0 and self.index is not None:
                h_in = self.index.mix(h_in, retrieval_rate, act_mask=act50)
            c50, _, _ = self.bottleneck(h_in, act50)
            c_512, _ = resample_content_to_mel(c50, m50, n_frames)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                pred_mel = self.cfm.sample(
                    c_512,
                    f0_feats,
                    rms_norm,
                    spk_t,
                    harm_mel=harm_mel,
                    steps=steps,
                    schedule=schedule,
                    method=method,
                    seed=seed + chunk_idx,
                    cfg_scale=cfg_arg,
                    temperature=temperature,
                    ref_cfm=(self.ref_cfm if use_ref_cfg else None),
                )
            pred_log_mel = self.mel_ext.denormalize(pred_mel.float()).squeeze(0)

            f_end = min(total_frames, f_start + pred_log_mel.shape[-1])
            use_f = f_end - f_start
            w_f = torch.ones(use_f, device=self.device, dtype=torch.float32)
            fade_f = min(ov_frames, use_f // 2)
            if pos > 0 and fade_f > 0:
                w_f[:fade_f] = torch.sin(torch.linspace(0.0, 0.5 * math.pi, fade_f, device=self.device)) ** 2
            if end < len(wav_44) and fade_f > 0:
                w_f[-fade_f:] = torch.cos(torch.linspace(0.0, 0.5 * math.pi, fade_f, device=self.device)) ** 2

            mel_accum[:, f_start:f_end] += pred_log_mel[:, :use_f] * w_f.unsqueeze(0)
            mel_w[:, f_start:f_end] += w_f.unsqueeze(0)
            chunk_idx += 1
            if end >= len(wav_44):
                break
            pos += stride_samp

        blended_mel = mel_accum / mel_w.clamp_min(1e-8)
        if self.audio_cfg.vocoder_type == "pc_nsf_hifigan":
            res = decode_pc_nsf_context_trim(
                self.vocoder,
                blended_mel,
                f0_86_full.squeeze(0),
                sr=self.audio_cfg.sr,
                hop_size=hop,
                core_sec=6.0,
                ctx_frames=16,
                xfade_ms=15.0,
            )
        else:
            res = decode_bigvgan_context_trim(self.vocoder, blended_mel, sr=self.audio_cfg.sr, hop_size=hop, core_sec=6.0, ctx_frames=16, xfade_ms=15.0)
        res = res[:orig_len].astype(np.float32)
        pk = float(np.max(np.abs(res)))
        if pk > 0.99:
            res = (res * (0.99 / pk)).astype(np.float32)
        elapsed = time.perf_counter() - t0
        dur = orig_len / float(self.audio_cfg.sr)
        return res, {
            "wall_s": round(elapsed, 3),
            "dur_s": round(dur, 3),
            "rtf": round(elapsed / max(dur, 1e-6), 4),
            "shift_st": round(shift_st, 2),
            "rms_gain": round(rms_gain, 3),
        }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--assets-dir", type=Path, default=Path("assets"))
    p.add_argument("--vocoder-dir", type=Path, default=Path("vocoders/pc_nsf_hifigan_2025"))
    p.add_argument("--bigvgan-repo", type=Path, default=Path("bigvgan"))
    p.add_argument("--ref-pretrain", type=Path)
    p.add_argument("--f0-shift", default="0.0")
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--schedule", choices=["fine_end", "cos_early", "linear"], default="fine_end")
    p.add_argument("--cfg-scale", type=float, default=0.0)
    p.add_argument("--cfg-taper-4k-6k", action="store_true")
    p.add_argument("--use-ref-cfg", action="store_true")
    p.add_argument("--retrieval-rate", type=float, default=0.0)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    wav, sr = sf.read(str(args.input), dtype="float32", always_2d=False)
    pipe = Nvc2Pipeline(
        args.ckpt,
        assets_dir=args.assets_dir,
        bigvgan_repo=args.bigvgan_repo,
        vocoder_dir=args.vocoder_dir,
        ref_pretrain=args.ref_pretrain,
    )
    f0_shift = "auto" if args.f0_shift == "auto" else float(args.f0_shift)
    out, stats = pipe.convert(
        wav,
        sr,
        f0_shift_semitones=f0_shift,
        steps=args.steps,
        schedule=args.schedule,
        cfg_scale=args.cfg_scale,
        cfg_taper_4k_6k=args.cfg_taper_4k_6k,
        retrieval_rate=args.retrieval_rate,
        temperature=args.temperature,
        use_ref_cfg=args.use_ref_cfg,
        seed=args.seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(args.output), out, pipe.audio_cfg.sr, subtype="PCM_16")
    print(f"Saved {args.output} | {stats}", flush=True)


if __name__ == "__main__":
    main()
