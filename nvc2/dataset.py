"""Datasets and speaker-balanced sampler for multi-speaker pretraining and single-artist finetuning."""

from __future__ import annotations

import io
import json
import math
import random
from collections import Counter
from itertools import zip_longest
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
import torch
from torch.utils.data import Dataset, Sampler

from .config import AudioConfig
from .perturb import praat_psola_pitch_shift
from .pitch import RMVPE_HOP, RMVPEExtractor


@torch.no_grad()
def extract_artist_pitch(wav_16: np.ndarray, rmvpe: RMVPEExtractor, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    chunk = 30 * 16_000
    if not len(wav_16):
        raise ValueError("Empty artist recording")
    frames = len(wav_16) // RMVPE_HOP + 1
    f0 = np.empty(frames, dtype=np.float32)
    vuv = np.empty_like(f0)
    for start in range(0, len(wav_16), chunk):
        pitch, prob = rmvpe(torch.from_numpy(wav_16[start : start + chunk]).to(device))
        first = start // RMVPE_HOP
        stop = frames if start + chunk >= len(wav_16) else first + chunk // RMVPE_HOP
        n = stop - first
        f0[first:stop] = pitch[:n].cpu().numpy()
        vuv[first:stop] = prob[:n].cpu().numpy()
    return f0, vuv


class PilotShardDataset(Dataset):
    """Random-crop 44.1 kHz shard dataset paired with 100 Hz RMVPE prosody caches."""

    def __init__(
        self,
        pilot_dir: str | Path,
        split: str = "train",
        cfg: AudioConfig | None = None,
        max_clips: int | None = None,
        metadata: dict | None = None,
        pitch_perturb_range: tuple[float, float] = (0.0, 0.0),
        pitch_perturb_prob: float = 0.0,
        return_ref: bool = False,
    ) -> None:
        self.pilot_dir = Path(pilot_dir)
        self.split = split
        self.cfg = cfg or AudioConfig()
        self.pitch_perturb_range = (float(pitch_perturb_range[0]), float(pitch_perturb_range[1]))
        self.pitch_perturb_prob = float(pitch_perturb_prob)
        self.return_ref = bool(return_ref)

        meta = metadata if metadata is not None else json.loads((self.pilot_dir / "pilot_index.json").read_text(encoding="utf-8"))
        self.num_speakers = int(meta["num_speakers"])
        self.rows = [r for r in meta["clips"] if r["split"] == split]
        if max_clips is not None:
            grouped: dict[str, list[dict]] = {}
            for row in self.rows:
                grouped.setdefault(row["speaker"], []).append(row)
            self.rows = [row for group in zip_longest(*grouped.values()) for row in group if row][:max_clips]

        self._by_speaker: dict[str, list[int]] = {}
        if self.return_ref:
            for i, row in enumerate(self.rows):
                self._by_speaker.setdefault(str(row["speaker"]), []).append(i)

        self._shard_fds: dict[str, object] = {}
        self._prosody: dict[str, dict] = {}

    def _get_prosody(self, shard_name: str) -> dict:
        stem = shard_name[:-4]
        if stem not in self._prosody:
            self._prosody[stem] = torch.load(
                str(self.pilot_dir / "prosody" / f"{stem}.pt"),
                map_location="cpu",
                weights_only=False,
            )
        return self._prosody[stem]

    def _read_flac_crop(self, row: dict, crop_44: int, rng: random.Random) -> tuple[np.ndarray, int, int]:
        sn = row["shard_name"]
        if sn not in self._shard_fds:
            self._shard_fds[sn] = open(self.pilot_dir / "shards" / sn, "rb")
        f = self._shard_fds[sn]
        f.seek(row["offset"])
        raw = f.read(row["nbytes"])
        with sf.SoundFile(io.BytesIO(raw)) as sff:
            if sff.samplerate == self.cfg.sr:
                n_wav = len(sff)
                if n_wav > crop_44:
                    start_44 = rng.randint(0, n_wav - crop_44) if self.split == "train" else (n_wav - crop_44) // 2
                    sff.seek(start_44)
                    wav = sff.read(crop_44, dtype="float32", always_2d=False)
                else:
                    start_44 = 0
                    wav = sff.read(dtype="float32", always_2d=False)
                if wav.ndim > 1:
                    wav = wav.mean(axis=1)
                valid_44 = min(len(wav), crop_44)
                if valid_44 == crop_44:
                    return np.ascontiguousarray(wav[:crop_44], dtype=np.float32), start_44, crop_44
                wav_seg = np.zeros(crop_44, dtype=np.float32)
                wav_seg[:valid_44] = wav[:valid_44]
                return wav_seg, start_44, valid_44

            wav = sff.read(dtype="float32", always_2d=False)
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            wav = soxr.resample(wav, sff.samplerate, self.cfg.sr, quality="HQ").astype(np.float32)
            n_wav = len(wav)
            if n_wav > crop_44:
                start_44 = rng.randint(0, n_wav - crop_44) if self.split == "train" else (n_wav - crop_44) // 2
                return np.ascontiguousarray(wav[start_44 : start_44 + crop_44], dtype=np.float32), start_44, crop_44
            valid_44 = min(n_wav, crop_44)
            wav_seg = np.zeros(crop_44, dtype=np.float32)
            wav_seg[:valid_44] = wav[:valid_44]
            return wav_seg, 0, valid_44

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int | tuple[int, int]) -> dict:
        rng = random
        if isinstance(idx, tuple):
            idx, seed = idx
            rng = random.Random(seed)
        row = self.rows[idx]
        crop_44 = self.cfg.crop_samples
        wav_seg, start_44, valid_44 = self._read_flac_crop(row, crop_44, rng)
        pros = self._get_prosody(row["shard_name"])[row["clip_idx"]]
        f0_full = np.asarray(pros[0], dtype=np.float32)
        vuv_full = np.asarray(pros[1], dtype=np.float32) / 255.0

        f0_start = int(round((start_44 / float(self.cfg.sr)) * 100.0))
        f0_len = max(1, int(round((valid_44 / float(self.cfg.sr)) * 100.0)))
        target_f0_len = max(1, int(round((crop_44 / float(self.cfg.sr)) * 100.0)))

        f0_slice = f0_full[f0_start : f0_start + f0_len]
        vuv_slice = vuv_full[f0_start : f0_start + f0_len]
        f0_out = np.zeros(target_f0_len, dtype=np.float32)
        vuv_out = np.zeros(target_f0_len, dtype=np.float32)
        copy_n = min(len(f0_slice), target_f0_len)
        if copy_n > 0:
            f0_out[:copy_n] = f0_slice[:copy_n]
            vuv_out[:copy_n] = vuv_slice[:copy_n]

        wav_16_valid = soxr.resample(wav_seg[:valid_44], self.cfg.sr, self.cfg.analysis_sr, quality="HQ").astype(np.float32)
        target_16_len = int(round(crop_44 * (self.cfg.analysis_sr / float(self.cfg.sr))))
        wav_16 = np.zeros(target_16_len, dtype=np.float32)
        valid_16 = min(len(wav_16_valid), target_16_len)
        wav_16[:valid_16] = wav_16_valid[:valid_16]
        wav_16_ps = wav_16.copy()
        lo_st, hi_st = self.pitch_perturb_range
        if self.split == "train" and self.pitch_perturb_prob > 0.0 and abs(hi_st - lo_st) > 1e-3 and rng.random() < self.pitch_perturb_prob:
            st = rng.uniform(lo_st, hi_st)
            wav_16_ps[:valid_16] = praat_psola_pitch_shift(wav_16[:valid_16], st, sr=self.cfg.analysis_sr)
        valid_mel = self.cfg.crop_frames if valid_44 >= crop_44 else max(1, min(self.cfg.crop_frames, (valid_44 - self.cfg.hop_size) // self.cfg.hop_size))

        out_item = {
            "wav_44": torch.from_numpy(wav_seg),
            "wav_16": torch.from_numpy(wav_16),
            "wav_16_ps": torch.from_numpy(wav_16_ps),
            "valid_44": int(valid_44),
            "valid_16": int(valid_16),
            "valid_mel": int(valid_mel),
            "f0_100": torch.from_numpy(f0_out),
            "vuv_100": torch.from_numpy(vuv_out),
            "sid": int(row["local_sid"]),
            "group": row["group"],
        }
        if self.return_ref:
            peers = self._by_speaker.get(str(row["speaker"]), [idx])
            if len(peers) >= 2:
                ref_idx = peers[rng.randrange(len(peers))]
                if ref_idx == idx:
                    ref_idx = peers[(peers.index(idx) + 1) % len(peers)]
            else:
                ref_idx = idx
            ref_row = self.rows[ref_idx]
            ref_wav, _, ref_valid_44 = self._read_flac_crop(ref_row, crop_44, rng)
            ref_valid_mel = (
                self.cfg.crop_frames
                if ref_valid_44 >= crop_44
                else max(1, min(self.cfg.crop_frames, (ref_valid_44 - self.cfg.hop_size) // self.cfg.hop_size))
            )
            out_item["wav_44_ref"] = torch.from_numpy(ref_wav)
            out_item["valid_mel_ref"] = int(ref_valid_mel)
        return out_item


class SpeakerBalancedSampler(Sampler[tuple[int, int]]):
    def __init__(self, rows: list[dict], power: float = 0.35, num_samples: int = 200_000, seed: int = 1337, start: int = 0) -> None:
        if not rows or not 0 <= start <= num_samples:
            raise ValueError("Invalid training split or sampler position")
        self.start = start
        self.num_samples = num_samples
        self.seed = seed
        counts = Counter(r["local_sid"] for r in rows)
        weights = np.array([(counts[r["local_sid"]] ** (power - 1.0)) for r in rows], dtype=np.float64)
        self.probs = weights / weights.sum()
        self.n_items = len(rows)

    def __iter__(self):
        rng = np.random.default_rng(self.seed)
        rng.bit_generator.advance(self.start)
        for offset in range(self.start, self.num_samples, 8192):
            indices = rng.choice(self.n_items, size=min(8192, self.num_samples - offset), p=self.probs)
            for i, index in enumerate(indices):
                yield int(index), self.seed + offset + i

    def __len__(self) -> int:
        return self.num_samples - self.start


DEFAULT_GROUP_WEIGHTS = {
    "singing": 0.42,
    "singing_extreme": 0.04,
    "expressive": 0.20,
    "russian": 0.08,
    "speech_multi": 0.26,
}


class HierarchicalGroupSampler(Sampler[tuple[int, int]]):
    """Group-balanced + within-group speaker-temperature sampler with clip & speaker oversample caps."""

    def __init__(
        self,
        rows: list[dict],
        group_weights: dict[str, float] | None = None,
        power: float = 0.35,
        max_group_oversample: float = 8.0,
        max_spk_oversample: float = 4.0,
        num_samples: int = 200_000,
        seed: int = 1337,
        start: int = 0,
    ) -> None:
        if not rows or not 0 <= start <= num_samples:
            raise ValueError("Invalid training split or sampler position")
        self.start = start
        self.num_samples = num_samples
        self.seed = seed
        self.n_items = len(rows)

        target_w = dict(DEFAULT_GROUP_WEIGHTS if group_weights is None else group_weights)
        total_spk = max(1, len({row["local_sid"] for row in rows}))
        by_group: dict[str, list[int]] = {}
        for idx, row in enumerate(rows):
            by_group.setdefault(str(row.get("group", "speech_multi")), []).append(idx)

        raw_g_weights: dict[str, float] = {}
        for grp, idxs in by_group.items():
            share = float(target_w.get(grp, 0.10))
            clip_cap = float(max_group_oversample) * (len(idxs) / float(len(rows)))
            grp_spk = len({rows[i]["local_sid"] for i in idxs})
            spk_cap = float(max_spk_oversample) * (grp_spk / float(total_spk))
            raw_g_weights[grp] = min(share, clip_cap, spk_cap)
        g_sum = max(sum(raw_g_weights.values()), 1e-12)
        norm_g = {grp: w / g_sum for grp, w in raw_g_weights.items()}

        weights = np.zeros(len(rows), dtype=np.float64)
        for grp, idxs in by_group.items():
            counts = Counter(rows[i]["local_sid"] for i in idxs)
            sub_w = np.array([(counts[rows[i]["local_sid"]] ** (power - 1.0)) for i in idxs], dtype=np.float64)
            sub_w /= sub_w.sum()
            for local_pos, row_idx in enumerate(idxs):
                weights[row_idx] = norm_g[grp] * sub_w[local_pos]
        self.probs = weights / weights.sum()

    def __iter__(self):
        rng = np.random.default_rng(self.seed)
        rng.bit_generator.advance(self.start)
        for offset in range(self.start, self.num_samples, 8192):
            indices = rng.choice(self.n_items, size=min(8192, self.num_samples - offset), p=self.probs)
            for i, index in enumerate(indices):
                yield int(index), self.seed + offset + i

    def __len__(self) -> int:
        return self.num_samples - self.start


class SingleArtistDataset(Dataset):
    """Single-artist dataset strictly holding out the trailing heldout_tail_sec."""

    def __init__(
        self,
        audio_path: str | Path,
        rmvpe_ckpt: str | Path,
        cfg: AudioConfig | None = None,
        heldout_tail_sec: float = 180.0,
        epoch_samples: int = 4096,
        device: torch.device | None = None,
        pitch_perturb_range: tuple[float, float] = (0.0, 0.0),
        pitch_perturb_prob: float = 0.0,
    ) -> None:
        self.cfg = cfg or AudioConfig()
        self.epoch_samples = epoch_samples
        self.pitch_perturb_range = (float(pitch_perturb_range[0]), float(pitch_perturb_range[1]))
        self.pitch_perturb_prob = float(pitch_perturb_prob)
        wav, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
        mono = wav.mean(axis=1)
        if sr != self.cfg.sr:
            mono = soxr.resample(mono, sr, self.cfg.sr, quality="HQ").astype(np.float32)

        cut = max(self.cfg.crop_samples * 2, len(mono) - int(heldout_tail_sec * self.cfg.sr))
        self.train_wav_44 = mono[:cut].copy()
        self.heldout_wav_44 = mono[cut:].copy()

        crop_44 = self.cfg.crop_samples
        step = self.cfg.sr // 2
        self.active_starts = []
        for s in range(0, max(1, len(self.train_wav_44) - crop_44), step):
            seg = self.train_wav_44[s : s + crop_44]
            rms_db = 20.0 * math.log10(float(np.sqrt(np.mean(seg.astype(np.float64) ** 2) + 1e-12)))
            if rms_db > -38.0:
                self.active_starts.append(s)
        if not self.active_starts:
            self.active_starts = [0]

        self.train_wav_16 = soxr.resample(self.train_wav_44, self.cfg.sr, self.cfg.analysis_sr, quality="HQ").astype(np.float32)
        dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        rmvpe = RMVPEExtractor(rmvpe_ckpt).to(dev)
        self.f0_100, self.vuv_100 = extract_artist_pitch(self.train_wav_16, rmvpe, dev)
        del rmvpe
        torch.cuda.empty_cache()

    def __len__(self) -> int:
        return self.epoch_samples

    def __getitem__(self, idx: int) -> dict:
        crop_44 = self.cfg.crop_samples
        base = self.active_starts[random.randrange(len(self.active_starts))]
        jitter = random.randint(-self.cfg.sr // 4, self.cfg.sr // 4)
        s44 = max(0, min(len(self.train_wav_44) - crop_44, base + jitter))
        wav_44 = self.train_wav_44[s44 : s44 + crop_44].copy()

        target_16_len = int(round(crop_44 * (self.cfg.analysis_sr / float(self.cfg.sr))))
        s16 = max(0, min(len(self.train_wav_16) - target_16_len, int(round(s44 * (self.cfg.analysis_sr / float(self.cfg.sr))))))
        wav_16 = self.train_wav_16[s16 : s16 + target_16_len].copy()

        target_f0_len = max(1, int(round((crop_44 / float(self.cfg.sr)) * 100.0)))
        s100 = int(round((s44 / float(self.cfg.sr)) * 100.0))
        f0_slice = self.f0_100[s100 : s100 + target_f0_len]
        vuv_slice = self.vuv_100[s100 : s100 + target_f0_len]
        f0_out = np.zeros(target_f0_len, dtype=np.float32)
        vuv_out = np.zeros(target_f0_len, dtype=np.float32)
        copy_n = min(len(f0_slice), target_f0_len)
        if copy_n > 0:
            f0_out[:copy_n] = f0_slice[:copy_n]
            vuv_out[:copy_n] = vuv_slice[:copy_n]

        wav_16_ps = wav_16.copy()
        lo_st, hi_st = self.pitch_perturb_range
        if self.pitch_perturb_prob > 0.0 and abs(hi_st - lo_st) > 1e-3 and random.random() < self.pitch_perturb_prob:
            st = random.uniform(lo_st, hi_st)
            wav_16_ps = praat_psola_pitch_shift(wav_16, st, sr=self.cfg.analysis_sr)

        return {
            "wav_44": torch.from_numpy(wav_44),
            "wav_16": torch.from_numpy(wav_16),
            "wav_16_ps": torch.from_numpy(wav_16_ps),
            "valid_44": int(crop_44),
            "valid_16": int(target_16_len),
            "valid_mel": int(self.cfg.crop_frames),
            "f0_100": torch.from_numpy(f0_out),
            "vuv_100": torch.from_numpy(vuv_out),
            "sid": 0,
            "group": "target_artist",
        }
