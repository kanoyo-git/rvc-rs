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


CONTENT_WIN_SAMPLES_16K = 384_000
CONTENT_STRIDE_SAMPLES_16K = 352_000


def plan_content_windows(
    n_samples_16k: int,
    win_samples: int = CONTENT_WIN_SAMPLES_16K,
    stride_samples: int = CONTENT_STRIDE_SAMPLES_16K,
) -> list[tuple[int, int]]:
    """Plan 320-sample-aligned overlapping 24s windows at 16 kHz for ContentVec."""
    if n_samples_16k <= win_samples + 319:
        return [(0, n_samples_16k)]
    windows: list[tuple[int, int]] = []
    pos16 = 0
    while pos16 + win_samples + 319 < n_samples_16k:
        windows.append((pos16, pos16 + win_samples))
        pos16 += stride_samples
    s_last = ((n_samples_16k - win_samples) // 320) * 320
    windows.append((s_last, n_samples_16k))
    return windows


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
    def _encode_content_full(
        self,
        wav_44: np.ndarray,
        f0_86_full: torch.Tensor,
        total_frames: int,
        retrieval_rate: float,
        protect: float,
        ood_sim_lo: float,
        ood_sim_hi: float,
    ) -> torch.Tensor:
        """Encode global 50 Hz content with 24s windows (2s overlap) and resample once to 86 Hz."""
        wav_16_full = soxr.resample(
            wav_44, self.audio_cfg.sr, self.audio_cfg.analysis_sr, quality="HQ"
        ).astype(np.float32)
        if len(wav_16_full) < 400:
            wav_16_full = np.pad(wav_16_full, (0, 400 - len(wav_16_full)))
        n16 = len(wav_16_full)
        t50_full = (n16 - 400) // 320 + 1
        windows = plan_content_windows(n16)

        if len(windows) == 1:
            w16_t = torch.from_numpy(wav_16_full).to(self.device).unsqueeze(0)
            len16 = torch.tensor([n16], device=self.device, dtype=torch.long)
            h50, m50_full = self.extractor(w16_t, len16)
            h_in, act50 = normalize_content(
                h50,
                w16_t,
                len16,
                m50_full,
                content_norm=self.model_cfg.content_norm,
                rms_db_thr=self.model_cfg.active_in_rms_db,
            )
            if retrieval_rate > 0.0 and self.index is not None:
                vuv_50 = F.interpolate(
                    (f0_86_full > 30.0).float().unsqueeze(1),
                    size=h_in.shape[1],
                    mode="linear",
                    align_corners=False,
                ).squeeze(1)
                h_in = self.index.mix(
                    h_in,
                    retrieval_rate,
                    act_mask=act50,
                    vuv_mask=vuv_50,
                    protect=protect,
                    ood_sim_lo=ood_sim_lo,
                    ood_sim_hi=ood_sim_hi,
                )
            c50_full, _, _ = self.bottleneck(h_in, act50)
        else:
            ov_50 = (CONTENT_WIN_SAMPLES_16K - 400) // 320 + 1 - (CONTENT_STRIDE_SAMPLES_16K // 320)
            fade_idx = torch.arange(ov_50, device=self.device, dtype=torch.float32) + 0.5
            fade_in = 0.5 - 0.5 * torch.cos(math.pi * fade_idx / float(ov_50))
            c50_accum: torch.Tensor | None = None
            c50_w_sum = torch.zeros((1, t50_full, 1), device=self.device, dtype=torch.float32)
            m50_full: torch.Tensor | None = None

            for idx, (s16, e16) in enumerate(windows):
                seg_16 = wav_16_full[s16:e16]
                w16_t = torch.from_numpy(seg_16).to(self.device).unsqueeze(0)
                len16 = torch.tensor([len(seg_16)], device=self.device, dtype=torch.long)
                h50_w, m50_w = self.extractor(w16_t, len16)
                h_in_w, act50_w = normalize_content(
                    h50_w,
                    w16_t,
                    len16,
                    m50_w,
                    content_norm=self.model_cfg.content_norm,
                    rms_db_thr=self.model_cfg.active_in_rms_db,
                )
                t50_w = h_in_w.shape[1]
                if retrieval_rate > 0.0 and self.index is not None:
                    f86_s = max(0, min(total_frames - 1, int(round(s16 * total_frames / n16))))
                    f86_e = max(f86_s + 1, min(total_frames, int(round(e16 * total_frames / n16))))
                    vuv_50_w = F.interpolate(
                        (f0_86_full[:, f86_s:f86_e] > 30.0).float().unsqueeze(1),
                        size=t50_w,
                        mode="linear",
                        align_corners=False,
                    ).squeeze(1)
                    h_in_w = self.index.mix(
                        h_in_w,
                        retrieval_rate,
                        act_mask=act50_w,
                        vuv_mask=vuv_50_w,
                        protect=protect,
                        ood_sim_lo=ood_sim_lo,
                        ood_sim_hi=ood_sim_hi,
                    )
                c50_w, _, _ = self.bottleneck(h_in_w, act50_w)
                f_off = s16 // 320
                if c50_accum is None or m50_full is None:
                    t_alloc = max(t50_full, f_off + t50_w)
                    c50_accum = torch.zeros(
                        (1, t_alloc, c50_w.shape[-1]), device=self.device, dtype=torch.float32
                    )
                    if t_alloc > t50_full:
                        c50_w_sum = torch.zeros((1, t_alloc, 1), device=self.device, dtype=torch.float32)
                    m50_full = torch.zeros((1, t_alloc), device=self.device, dtype=m50_w.dtype)
                elif f_off + t50_w > c50_accum.shape[1]:
                    extra = f_off + t50_w - c50_accum.shape[1]
                    c50_accum = F.pad(c50_accum, (0, 0, 0, extra))
                    c50_w_sum = F.pad(c50_w_sum, (0, 0, 0, extra))
                    m50_full = F.pad(m50_full, (0, extra), value=False)

                win_w = torch.ones(t50_w, device=self.device, dtype=torch.float32)
                k_fade = min(ov_50, max(1, t50_w // 2))
                if idx > 0:
                    win_w[:k_fade] *= fade_in[:k_fade]
                if idx + 1 < len(windows):
                    win_w[-k_fade:] *= 1.0 - fade_in[:k_fade]
                w_col = win_w.view(1, t50_w, 1)
                c50_accum[:, f_off : f_off + t50_w, :] += c50_w.float() * w_col
                c50_w_sum[:, f_off : f_off + t50_w, :] += w_col
                m50_full[:, f_off : f_off + t50_w] |= m50_w

            assert c50_accum is not None and m50_full is not None
            c50_full = c50_accum / c50_w_sum.clamp_min(1e-6)

        c_512_full, _ = resample_content_to_mel(c50_full, m50_full, total_frames)
        return c_512_full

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
        cfg_mode: str = "std",
        apg_eta: float = 0.0,
        cfg_taper_4k_6k: bool = False,
        cfg_taper_hz: tuple[float, float] | None = None,
        retrieval_rate: float = 0.0,
        protect: float = 0.8,
        ood_sim_lo: float = 0.45,
        ood_sim_hi: float = 0.62,
        temperature: float = 1.0,
        use_ref_cfg: bool = False,
        match_input_rms: bool = True,
        whisper_safe_rms: bool = True,
        max_uv_interp_frames: int = 0,
        f0_offset: float | None = None,
        f0_interp_mode: str = "loglin",
        seed: int = 42,
        ref_wav: np.ndarray | None = None,
        ref_sr: int | None = None,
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
                    max_g = 2.0 if voiced_ratio < 0.18 else 4.0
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
        mel_ref_t: torch.Tensor | None = None
        ref_mask_t: torch.Tensor | None = None
        if ref_wav is not None and self.model_cfg.use_timbre_perceiver and not self.model_cfg.use_baked_timbre_tokens:
            rw = ref_wav.mean(axis=1) if ref_wav.ndim > 1 else ref_wav
            rsr = int(ref_sr if ref_sr is not None else self.audio_cfg.sr)
            rw44 = soxr.resample(rw.astype(np.float32), rsr, self.audio_cfg.sr, quality="HQ").astype(np.float32) if rsr != self.audio_cfg.sr else rw.astype(np.float32)
            raw_ref = self.mel_ext(torch.from_numpy(rw44).to(self.device).unsqueeze(0))
            mel_ref_t = self.mel_ext.normalize(raw_ref)
            ref_mask_t = raw_ref.amax(dim=1) > -10.5
            if not bool(ref_mask_t.any().item()):
                ref_mask_t = torch.ones_like(ref_mask_t)
        pitch_scale = 2.0 ** (shift_st / 12.0)
        if abs(shift_st) > 1e-4:
            f0_100_full = torch.where(f0_100_full > 30.0, (f0_100_full * pitch_scale).clamp(40.0, 1200.0), f0_100_full)
        eff_f0_offset = float(f0_offset) if f0_offset is not None else (0.0 if bool(getattr(self.vocoder, "mini_nsf", True)) else 0.07)
        f0_86_full, vuv_86_full = align_f0_vuv_to_mel(
            f0_100_full.unsqueeze(0),
            vuv_100_full.unsqueeze(0),
            total_frames,
            centered=True,
            offset=eff_f0_offset,
            mode=f0_interp_mode,
        )
        c_512_full = self._encode_content_full(
            wav_44,
            f0_86_full,
            total_frames,
            retrieval_rate=retrieval_rate,
            protect=protect,
            ood_sim_lo=ood_sim_lo,
            ood_sim_hi=ood_sim_hi,
        )
        rms_norm_full = extract_log_rms_86hz(
            torch.from_numpy(wav_44).to(self.device), self.audio_cfg
        ).unsqueeze(0)
        gen_eps = torch.Generator(device=self.device).manual_seed(int(seed))
        eps_full = torch.randn(
            (1, self.audio_cfg.n_mels, total_frames + 16),
            device=self.device,
            dtype=torch.float32,
            generator=gen_eps,
        )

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

            f_start = pos // hop
            f_avail = min(total_frames, f_start + n_frames) - f_start
            f0_86 = f0_86_full[:, f_start : f_start + f_avail]
            vuv_86 = vuv_86_full[:, f_start : f_start + f_avail]
            c_512 = c_512_full[:, f_start : f_start + f_avail, :]
            if f_avail < n_frames:
                f0_86 = F.pad(f0_86, (0, n_frames - f_avail))
                vuv_86 = F.pad(vuv_86, (0, n_frames - f_avail))
                c_512 = F.pad(c_512, (0, 0, 0, n_frames - f_avail))
            r_avail = min(rms_norm_full.shape[-1], f_start + n_frames) - f_start
            rms_norm = rms_norm_full[:, f_start : f_start + r_avail]
            if r_avail < n_frames:
                rms_norm = F.pad(rms_norm, (0, n_frames - r_avail), value=-2.0)

            f0_feats = encode_f0_features(f0_86, vuv_86, harmonics=self.model_cfg.f0_harmonics)
            harm_mel = build_harmonic_mel_comb(f0_86, vuv_86, self.mel_ext) if self.model_cfg.use_harm_comb else None
            eps_chunk = eps_full[:, :, f_start : f_start + n_frames]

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
                    cfg_mode=cfg_mode,
                    apg_eta=apg_eta,
                    temperature=temperature,
                    ref_cfm=(self.ref_cfm if use_ref_cfg else None),
                    initial_noise=eps_chunk,
                    mel_ref=mel_ref_t,
                    ref_mask=ref_mask_t,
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
                max_uv_interp_frames=max_uv_interp_frames,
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
