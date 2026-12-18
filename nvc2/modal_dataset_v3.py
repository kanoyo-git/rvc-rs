"""Resumable Modal pipeline to build /vol/dataset_v3 (read-only over /vol/dataset_44k).

Stitches cleaned >=44.1 kHz human speech/singing sources onto /vol/dataset_44k
(dropping only the partial 5.5h `langswap_ru` rows in favor of the full 20.6h
corpus) without copying or mutating the legacy 51 GiB shards/prosody.
"""

from __future__ import annotations

import csv
import io
import json
import math
import os
import random
import re
import shutil
import struct
import subprocess
import tarfile
import time
import urllib.request
import zipfile
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal

APP_NAME = "nvc2-dataset-v3"
VOL_NAME = "rvc-cfm-pretrain"
V3_ROOT = Path("/vol/dataset_v3")
LEGACY_ROOT = Path("/vol/dataset_44k")
SR = 44_100
SHARD_MAX_BYTES = 450 * 1024 * 1024
V3_CLIP_IDX_START = 1_000_000

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libsndfile1", "ffmpeg")
    .pip_install("torch==2.7.1", "torchaudio==2.7.1", extra_index_url="https://download.pytorch.org/whl/cu128")
    .pip_install(
        "soundfile==0.14.0",
        "soxr==1.1.0",
        "numpy==1.26.4",
        "scipy==1.17.1",
        "pandas==2.2.3",
        "pyarrow==19.0.1",
        "huggingface_hub==0.36.2",
        "hf-transfer==0.1.9",
        "requests==2.32.3",
    )
    .run_commands("python -c 'import torch, soundfile, soxr, numpy, scipy, pandas, pyarrow.parquet, huggingface_hub, requests'")
    .env({
        "HF_HUB_ENABLE_HF_TRANSFER": "1",
        "PYTHONPATH": "/root",
        "PYTHONUNBUFFERED": "1",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "SOXR_NUM_THREADS": "1",
    })
    .apt_install("git")
    .add_local_dir(
        "/home/kanoyo/Проекты/gem-rvc-rs/nvc2",
        remote_path="/root/nvc2",
        ignore=["__pycache__", "*.pyc", ".pytest_cache"],
    )
)

SOURCES = [
    "hsvc_arabic",
    "hsvc_hifitts",
    "hsvc_hindi",
    "hsvc_pt_br",
    "hsvc_tamil",
    "hsvc_turkish",
    "hsvc_vietnamese",
    "langswap_ru_v3",
    "lem_utau",
    "nus48e",
    "ravdess_song",
    "csd",
    "cantoria",
    "lada",
    "daps_cleanraw",
    "musdb18hq",
]

EXCLUDED_SOURCES = {
    "dagstuhl": {
        "source": "Zenodo 4618287 (DagstuhlChoirSet_V1.2.3.zip)",
        "reason": "Archive contains only audio_wav_22050_mono (22050 Hz); rejected 100% by strict >=44100 Hz filter.",
    }
}

HSVC_LANGS = {
    "arabic": "ar",
    "hifitts": "en",
    "hindi": "hi",
    "pt_br": "pt",
    "tamil": "ta",
    "turkish": "tr",
    "vietnamese": "vi",
}


def _http_download(url: str, dst: Path, retries: int = 4) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "nvc2-dataset-v3/1.0"})
            with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as out:
                shutil.copyfileobj(resp, out, length=4 * 1024 * 1024)
            os.replace(tmp, dst)
            return
        except Exception:
            if attempt + 1 >= retries:
                raise
            time.sleep(2 ** (attempt + 1))


def _trim_silence_bounds(wav: "np.ndarray", sr: int = SR, thresh_db: float = -55.0) -> tuple[int, int]:
    import numpy as np

    win = max(1, int(0.04 * sr))
    hop = max(1, int(0.02 * sr))
    if len(wav) <= win:
        return 0, len(wav)
    n_frames = 1 + (len(wav) - win) // hop
    if n_frames <= 1:
        return 0, len(wav)
    idx = np.arange(win)[None, :] + np.arange(n_frames)[:, None] * hop
    rms = np.sqrt(np.mean(wav[idx].astype(np.float64) ** 2, axis=1) + 1e-12)
    thresh = 10.0 ** (thresh_db / 20.0)
    active = np.flatnonzero(rms >= thresh)
    if len(active) == 0:
        return 0, len(wav)
    pad_samples = int(0.10 * sr)
    s = max(0, int(active[0]) * hop - pad_samples)
    e = min(len(wav), int(active[-1]) * hop + win + pad_samples)
    return s, e


def _segment_on_troughs(wav: "np.ndarray", sr: int = SR, min_sec: float = 2.0, max_sec: float = 12.0, hard_max_sec: float = 14.0) -> list["np.ndarray"]:
    import numpy as np

    if len(wav) <= int(hard_max_sec * sr):
        return [wav]
    hop = int(0.02 * sr)
    win = int(0.04 * sr)
    n_frames = max(1, (len(wav) - win) // hop)
    if n_frames < 10:
        return [wav]
    idx = np.arange(win)[None, :] + np.arange(n_frames)[:, None] * hop
    frame_rms = np.sqrt(np.mean(wav[idx].astype(np.float64) ** 2, axis=1) + 1e-12)

    segs: list[np.ndarray] = []
    pos = 0
    min_s = int(min_sec * sr)
    pref_min = int(4.0 * sr)
    pref_max = int(max_sec * sr)
    while len(wav) - pos > int(hard_max_sec * sr):
        search_lo = pos + pref_min
        search_hi = min(len(wav) - min_s, pos + pref_max)
        if search_hi <= search_lo:
            cut = min(len(wav), pos + int(10.0 * sr))
        else:
            f_lo = search_lo // hop
            f_hi = min(n_frames - 1, search_hi // hop)
            if f_hi <= f_lo:
                cut = min(len(wav), pos + int(10.0 * sr))
            else:
                best_f = f_lo + int(np.argmin(frame_rms[f_lo : f_hi + 1]))
                cut = best_f * hop + win // 2
        segs.append(wav[pos:cut])
        pos = cut
    if len(wav) - pos >= int(1.2 * sr):
        segs.append(wav[pos:])
    elif segs and len(segs[-1]) + (len(wav) - pos) <= int(15.0 * sr):
        segs[-1] = np.concatenate([segs[-1], wav[pos:]])
    elif len(wav) - pos > 0:
        segs.append(wav[pos:])
    return segs


def _spectral_narrowband_reject(wav: "np.ndarray", sr: int = SR) -> tuple[bool, float, float]:
    import numpy as np

    n_fft = 2048
    hop = 1024
    if len(wav) < n_fft:
        pad = np.pad(wav, (0, n_fft - len(wav)))
        frames = pad[None, :]
    else:
        n_f = 1 + (len(wav) - n_fft) // hop
        if n_f > 64:
            picks = np.linspace(0, n_f - 1, 64, dtype=np.int64)
        else:
            picks = np.arange(n_f, dtype=np.int64)
        idx = np.arange(n_fft)[None, :] + (picks * hop)[:, None]
        frames = wav[idx]
    win = np.hanning(n_fft)[None, :]
    spec = np.fft.rfft(frames * win, axis=1)
    pwr = np.mean(spec.real ** 2 + spec.imag ** 2, axis=0)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    m_low = (freqs >= 100.0) & (freqs <= 4000.0)
    m_hi = (freqs >= 8000.0) & (freqs <= 16000.0)
    e_low = float(np.mean(pwr[m_low]))
    e_hi = float(np.mean(pwr[m_hi]))
    ratio_db = 10.0 * math.log10((e_hi + 1e-18) / (e_low + 1e-18))

    tot = float(np.sum(pwr))
    if tot <= 1e-18:
        return True, ratio_db, 0.0
    cum = np.cumsum(pwr) / tot
    bw_idx = int(np.searchsorted(cum, 0.95))
    bw95 = float(freqs[min(bw_idx, len(freqs) - 1)])
    is_nb = (ratio_db < -65.0) and (bw95 < 5500.0)
    return is_nb, ratio_db, bw95


def _process_raw_audio(
    raw_bytes: bytes,
    *,
    group: str,
    stats: Counter | None = None,
    musdb_filter: bool = False,
    allow_split: bool = True,
) -> tuple[list[tuple[bytes, int]], Counter]:
    import numpy as np
    import soundfile as sf
    import soxr

    local_stats: Counter = Counter()
    try:
        wav, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=True)
    except Exception:
        local_stats["decode_error"] += 1
        if stats is not None:
            stats.update(local_stats)
        return [], local_stats

    if sr < SR:
        local_stats["sr_lt_44100"] += 1
        if stats is not None:
            stats.update(local_stats)
        return [], local_stats

    if wav.shape[1] > 1:
        stereo = wav[:, :2].astype(np.float32)
        mono = wav.mean(axis=1).astype(np.float32)
    else:
        stereo = None
        mono = wav[:, 0].astype(np.float32)

    if sr != SR:
        mono = soxr.resample(mono, sr, SR, quality="HQ").astype(np.float32)
        if stereo is not None:
            l_rs = soxr.resample(stereo[:, 0], sr, SR, quality="HQ").astype(np.float32)
            r_rs = soxr.resample(stereo[:, 1], sr, SR, quality="HQ").astype(np.float32)
            stereo = np.stack([l_rs, r_rs], axis=1)

    mono = np.nan_to_num(mono, nan=0.0, posinf=0.0, neginf=0.0)
    if stereo is not None:
        stereo = np.nan_to_num(stereo, nan=0.0, posinf=0.0, neginf=0.0)

    ts, te = _trim_silence_bounds(mono, SR, thresh_db=-55.0)
    mono = mono[ts:te]
    if stereo is not None:
        stereo = stereo[ts:te]

    chunks_mono = _segment_on_troughs(mono, SR) if allow_split else [mono]
    chunks_pairs: list[tuple[np.ndarray, np.ndarray | None]] = []
    off = 0
    for ch in chunks_mono:
        n = len(ch)
        st_ch = stereo[off : off + n] if stereo is not None else None
        chunks_pairs.append((ch, st_ch))
        off += n

    sil_thresh = -48.0 if group in ("expressive", "russian") else -42.0
    out_flacs: list[tuple[bytes, int]] = []

    for seg, st_seg in chunks_pairs:
        s0, s1 = _trim_silence_bounds(seg, SR, thresh_db=-55.0)
        seg = seg[s0:s1]
        if st_seg is not None:
            st_seg = st_seg[s0:s1]
        dur = len(seg) / float(SR)
        if dur < 1.2:
            local_stats["too_short"] += 1
            continue
        if dur > 15.0:
            step = 10 * SR
            sub_chunks = [
                (seg[i : i + step], st_seg[i : i + step] if st_seg is not None else None)
                for i in range(0, len(seg), step)
            ]
        else:
            sub_chunks = [(seg, st_seg)]

        for sub, st_sub in sub_chunks:
            sub_dur = len(sub) / float(SR)
            if sub_dur < 1.2 or sub_dur > 15.0:
                local_stats["too_short" if sub_dur < 1.2 else "too_long"] += 1
                continue

            if musdb_filter:
                active_mask = np.abs(sub) > 1e-4
                active_rms = float(np.sqrt(np.mean(sub[active_mask].astype(np.float64) ** 2) + 1e-12)) if np.any(active_mask) else 0.0
                active_db = 20.0 * math.log10(max(active_rms, 1e-9))
                if active_db <= -35.0:
                    local_stats["musdb_low_rms"] += 1
                    continue
                if st_sub is not None and len(st_sub) >= len(sub):
                    l = st_sub[: len(sub), 0].astype(np.float64)
                    r = st_sub[: len(sub), 1].astype(np.float64)
                    side_mid = math.sqrt(float(np.mean((l - r) ** 2))) / (math.sqrt(float(np.mean((l + r) ** 2))) + 1e-8)
                    if side_mid >= 0.25:
                        local_stats["musdb_wet_stereo"] += 1
                        continue
                w = int(0.05 * SR)
                h = int(0.025 * SR)
                nf = max(1, (len(sub) - w) // h)
                idx = np.arange(w)[None, :] + np.arange(nf)[:, None] * h
                frm_db = 10.0 * np.log10(np.mean(sub[idx].astype(np.float64) ** 2, axis=1) + 1e-12)
                if float(np.percentile(frm_db, 10)) > -32.0:
                    local_stats["musdb_bleed_p10"] += 1
                    continue

            clip_frac = float(np.mean(np.abs(sub) >= 0.999))
            if clip_frac > 0.005:
                local_stats["clipped"] += 1
                continue

            w = int(0.05 * SR)
            h = int(0.025 * SR)
            nf = max(1, (len(sub) - w) // h)
            idx = np.arange(w)[None, :] + np.arange(nf)[:, None] * h
            frm_db = 10.0 * np.log10(np.mean(sub[idx].astype(np.float64) ** 2, axis=1) + 1e-12)
            if float(np.percentile(frm_db, 95)) < sil_thresh:
                local_stats["silent"] += 1
                continue

            is_nb, _, _ = _spectral_narrowband_reject(sub, SR)
            if is_nb:
                local_stats["narrowband"] += 1
                continue

            mx = float(np.max(np.abs(sub)))
            if mx > 0.995:
                sub = (sub * (0.99 / mx)).astype(np.float32)

            buf = io.BytesIO()
            sf.write(buf, sub, SR, format="FLAC", subtype="PCM_16")
            local_stats["kept"] += 1
            out_flacs.append((buf.getvalue(), int(len(sub))))

    if stats is not None:
        stats.update(local_stats)
    return out_flacs, local_stats


class ShardWriter:
    """Writes mono 44.1 kHz FLAC clips sequentially into ~450 MiB .bin shards."""

    def __init__(self, source: str, shards_dir: Path) -> None:
        self.source = source
        self.shards_dir = shards_dir
        self.shards_dir.mkdir(parents=True, exist_ok=True)
        self.shard_idx = 0
        self.offset = 0
        self.fd = None
        self.rows: list[dict] = []
        self._open_next()

    def _open_next(self) -> None:
        if self.fd is not None:
            self.fd.close()
        self.shard_name = f"v3_{self.source}_{self.shard_idx:03d}.bin"
        self.shard_path = self.shards_dir / self.shard_name
        self.tmp_path = self.shards_dir / (self.shard_name + ".tmp")
        self.fd = open(self.tmp_path, "wb")
        self.offset = 0
        self.cur_tmp_paths = getattr(self, "cur_tmp_paths", [])
        self.cur_tmp_paths.append((self.tmp_path, self.shard_path))

    def add(self, flac_bytes: bytes, *, clip_id: str, speaker: str, split_hint: str, group: str, lang: str, n_samples: int) -> None:
        if self.offset > 0 and self.offset + len(flac_bytes) > SHARD_MAX_BYTES:
            self.shard_idx += 1
            self._open_next()
        self.fd.write(flac_bytes)
        nbytes = len(flac_bytes)
        self.rows.append({
            "clip_id": clip_id,
            "speaker": speaker,
            "split_hint": split_hint,
            "group": group,
            "lang": lang,
            "source": self.source,
            "shard_name": self.shard_name,
            "offset": self.offset,
            "nbytes": nbytes,
            "n_samples": int(n_samples),
            "duration_s": round(n_samples / float(SR), 4),
        })
        self.offset += nbytes

    def finalize(self) -> list[dict]:
        if self.fd is not None:
            self.fd.close()
            self.fd = None
        for tmp_p, dst_p in getattr(self, "cur_tmp_paths", []):
            if tmp_p.is_file() and tmp_p.stat().st_size == 0 and not self.rows:
                tmp_p.unlink(missing_ok=True)
            elif tmp_p.is_file():
                os.replace(tmp_p, dst_p)
        return self.rows


def _load_hsvc_manifest_map() -> dict[str, tuple[str, str]]:
    with open(LEGACY_ROOT / "hsvc_manifest.json", "r", encoding="utf-8") as f:
        hm = json.load(f)
    mapping: dict[str, tuple[str, str]] = {}
    for split_name in ("train", "val_seen"):
        for entry in hm.get(split_name, []):
            p = str(entry.get("path", ""))
            bn = os.path.basename(p)
            spk = str(entry.get("speaker", ""))
            if bn and spk:
                mapping[bn] = (spk, split_name)
    return mapping


def _fallback_hsvc_speaker(domain: str, rel_path: str) -> str:
    parts = [p for p in rel_path.split("/") if p]
    folder = parts[1] if len(parts) >= 3 else "unk"
    if domain == "arabic":
        return f"ar_{folder}"
    if domain == "hifitts":
        return f"hifi_{folder}"
    if domain == "hindi":
        return f"hi_indictts_{folder}"
    if domain == "pt_br":
        return "ptbr_edresson"
    if domain == "tamil":
        return f"ta_indictts_{folder}"
    if domain == "turkish":
        return "tr_s_la"
    if domain == "vietnamese":
        return f"vi_{folder.replace('_vi', '')}"
    return f"{domain}_{folder}"


def _read_zip_cd_over_http(url: str) -> tuple[str, list[tuple[str, int, int, int, int]]]:
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "nvc2-v3/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        final_url = resp.geturl()
        size = int(resp.headers["Content-Length"])

    def get_range(s: int, e: int) -> bytes:
        for attempt in range(4):
            try:
                r = urllib.request.Request(final_url, headers={"Range": f"bytes={s}-{e}", "User-Agent": "nvc2-v3/1.0"})
                with urllib.request.urlopen(r, timeout=60) as resp:
                    return resp.read()
            except Exception:
                if attempt + 1 >= 4:
                    raise
                time.sleep(2 ** (attempt + 1))
        return b""

    tail_len = min(size, 512 * 1024)
    tail = get_range(size - tail_len, size - 1)
    idx = tail.rfind(b"PK\x05\x06")
    _, _, _, _, _, cd_sz, cd_off, _ = struct.unpack("<4sHHHHIIH", tail[idx : idx + 22])
    if cd_sz == 0xFFFFFFFF or cd_off == 0xFFFFFFFF:
        loc_idx = tail.rfind(b"PK\x06\x07", 0, idx)
        _, _, rel_off, _ = struct.unpack("<4sIQI", tail[loc_idx : loc_idx + 20])
        z64 = get_range(rel_off, rel_off + 56)
        cd_sz, cd_off = struct.unpack("<QQ", z64[40:56])
    cd = get_range(cd_off, cd_off + cd_sz - 1)
    items: list[tuple[str, int, int, int, int]] = []
    pos = 0
    while pos + 46 <= len(cd):
        if cd[pos : pos + 4] != b"PK\x01\x02":
            break
        vals = struct.unpack("<IHHHHHHIIIHHHHHII", cd[pos : pos + 46])
        comp_m, csz, usz, fnl, exl, cml, loff = vals[4], vals[8], vals[9], vals[10], vals[11], vals[12], vals[16]
        fn = cd[pos + 46 : pos + 46 + fnl].decode("utf-8", errors="replace")
        extra = cd[pos + 46 + fnl : pos + 46 + fnl + exl]
        if usz == 0xFFFFFFFF or csz == 0xFFFFFFFF or loff == 0xFFFFFFFF:
            ep = 0
            while ep + 4 <= len(extra):
                eid, esz = struct.unpack("<HH", extra[ep : ep + 4])
                edata = extra[ep + 4 : ep + 4 + esz]
                ep += 4 + esz
                if eid == 0x0001:
                    off_p = 0
                    if usz == 0xFFFFFFFF and off_p + 8 <= len(edata):
                        usz = struct.unpack("<Q", edata[off_p : off_p + 8])[0]
                        off_p += 8
                    if csz == 0xFFFFFFFF and off_p + 8 <= len(edata):
                        csz = struct.unpack("<Q", edata[off_p : off_p + 8])[0]
                        off_p += 8
                    if loff == 0xFFFFFFFF and off_p + 8 <= len(edata):
                        loff = struct.unpack("<Q", edata[off_p : off_p + 8])[0]
                        off_p += 8
        items.append((fn, comp_m, csz, usz, loff))
        pos += 46 + fnl + exl + cml
    return final_url, items


def _fetch_zip_member_http(final_url: str, comp_m: int, csz: int, loff: int) -> bytes:
    def get_range(s: int, e: int) -> bytes:
        for attempt in range(4):
            try:
                r = urllib.request.Request(final_url, headers={"Range": f"bytes={s}-{e}", "User-Agent": "nvc2-v3/1.0"})
                with urllib.request.urlopen(r, timeout=180) as resp:
                    return resp.read()
            except Exception:
                if attempt + 1 >= 4:
                    raise
                time.sleep(2 ** (attempt + 1))
        return b""

    lh = get_range(loff, loff + 511)
    lfnl, lexl = struct.unpack("<HH", lh[26:30])
    start = loff + 30 + lfnl + lexl
    data = get_range(start, start + csz - 1)
    if comp_m == 8:
        return zlib.decompress(data, -zlib.MAX_WBITS)
    if comp_m == 0:
        return data
    raise ValueError(f"Unsupported zip compression method {comp_m}")


@app.function(
    image=image,
    volumes={"/vol": vol},
    cpu=8,
    memory=32768,
    timeout=14400,
)
def ingest_source(source: str) -> dict:
    import pyarrow as pa
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download, snapshot_download

    shards_dir = V3_ROOT / "shards"
    meta_dir = V3_ROOT / "meta"
    shards_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    done_flag = meta_dir / f"{source}.done"
    meta_pq = meta_dir / f"{source}.parquet"
    stats_json = meta_dir / f"{source}_stats.json"
    if done_flag.is_file() and meta_pq.is_file() and stats_json.is_file():
        tbl = pq.read_table(meta_pq)
        cols = tbl.to_pydict()
        ends: dict[str, int] = {}
        for i in range(tbl.num_rows):
            sn = cols["shard_name"][i]
            ends[sn] = max(ends.get(sn, 0), int(cols["offset"][i]) + int(cols["nbytes"][i]))
        if all((shards_dir / sn).is_file() and (shards_dir / sn).stat().st_size >= end for sn, end in ends.items()):
            stats_prev = json.loads(stats_json.read_text(encoding="utf-8"))
            print(f"[{source}] already done & verified ({tbl.num_rows} clips); skipping.", flush=True)
            return stats_prev

    t0 = time.time()
    stats: Counter = Counter()
    writer = ShardWriter(source, shards_dir)
    counter = 0

    def add_raw(raw_bytes: bytes, *, speaker: str, split_hint: str, group: str, lang: str, musdb_filter: bool = False) -> None:
        nonlocal counter
        flacs, _ = _process_raw_audio(raw_bytes, group=group, stats=stats, musdb_filter=musdb_filter)
        for seg_idx, (fb, ns) in enumerate(flacs):
            writer.add(
                fb,
                clip_id=f"v3_{source}_{counter:07d}_s{seg_idx:02d}",
                speaker=speaker,
                split_hint=split_hint,
                group=group,
                lang=lang,
                n_samples=ns,
            )
        counter += 1

    work_tmp = Path(f"/tmp/v3_{source}")
    shutil.rmtree(work_tmp, ignore_errors=True)
    work_tmp.mkdir(parents=True, exist_ok=True)

    try:
        if source.startswith("hsvc_"):
            domain = source[len("hsvc_"):]
            lang = HSVC_LANGS[domain]
            hsvc_map = _load_hsvc_manifest_map()
            tar_path = Path(
                hf_hub_download(
                    repo_id="IAHispano/hsvc-48k-flac-756h",
                    filename=f"archives/{domain}.tar",
                    repo_type="dataset",
                    local_dir=str(work_tmp / "hf"),
                )
            )
            batch: list[tuple[bytes, str, str]] = []

            with ThreadPoolExecutor(max_workers=8) as pool:

                def flush_batch(items: list[tuple[bytes, str, str]]) -> None:
                    nonlocal counter
                    if not items:
                        return
                    res = list(pool.map(lambda it: _process_raw_audio(it[0], group="speech_multi"), items))
                    for (_, spk, sp_hint), (flacs, st_loc) in zip(items, res):
                        stats.update(st_loc)
                        for seg_idx, (fb, ns) in enumerate(flacs):
                            writer.add(
                                fb,
                                clip_id=f"v3_{source}_{counter:07d}_s{seg_idx:02d}",
                                speaker=spk,
                                split_hint=sp_hint,
                                group="speech_multi",
                                lang=lang,
                                n_samples=ns,
                            )
                        counter += 1

                with tarfile.open(tar_path, "r") as tf:
                    for member in tf:
                        if not member.isfile() or not member.name.lower().endswith((".flac", ".wav")):
                            continue
                        bn = os.path.basename(member.name)
                        if bn in hsvc_map:
                            spk, sp_hint = hsvc_map[bn]
                        else:
                            spk = _fallback_hsvc_speaker(domain, member.name)
                            sp_hint = "train"
                        fobj = tf.extractfile(member)
                        if fobj is None:
                            continue
                        batch.append((fobj.read(), spk, sp_hint))
                        if len(batch) >= 256:
                            flush_batch(batch)
                            batch.clear()
                    flush_batch(batch)
                    batch.clear()

        elif source == "langswap_ru_v3":
            import requests
            from requests.adapters import HTTPAdapter

            repo_dir = work_tmp / "repo"
            subprocess.run(
                [
                    "git",
                    "clone",
                    "--depth",
                    "1",
                    "https://huggingface.co/datasets/langswap/dialogs-ru-emotional-conversations",
                    str(repo_dir),
                ],
                env={**os.environ, "GIT_LFS_SKIP_SMUDGE": "1"},
                check=True,
            )
            spk_map = {"M": "ru_langswap_m", "S": "ru_langswap_s", "D": "ru_langswap_d"}
            seen_rel: set[str] = set()
            entries: list[tuple[str, int, str, str]] = []
            for csv_name, sp_hint in (("train.csv", "train"), ("test.csv", "train"), ("val.csv", "val_seen")):
                csv_p = repo_dir / csv_name
                if not csv_p.is_file():
                    continue
                with open(csv_p, "r", encoding="utf-8") as cf:
                    reader = csv.DictReader(cf, delimiter="|")
                    for row in reader:
                        rel = str(row.get("audio_path", "")).strip()
                        raw_spk = str(row.get("speaker_id", "")).strip()
                        if not rel or rel in seen_rel or raw_spk not in spk_map:
                            continue
                        wav_p = repo_dir / rel
                        if not wav_p.is_file():
                            continue
                        txt = wav_p.read_text(encoding="utf-8", errors="ignore")
                        m_oid = re.search(r"oid sha256:([0-9a-f]{64})", txt)
                        m_sz = re.search(r"size (\d+)", txt)
                        if m_oid and m_sz:
                            seen_rel.add(rel)
                            entries.append((m_oid.group(1), int(m_sz.group(1)), spk_map[raw_spk], sp_hint))

            print(f"[langswap_ru_v3] LFS pointers queued: {len(entries)}", flush=True)
            sess = requests.Session()
            sess.mount("https://", HTTPAdapter(pool_connections=16, pool_maxsize=16))
            batch_url = "https://huggingface.co/datasets/langswap/dialogs-ru-emotional-conversations.git/info/lfs/objects/batch"

            def _fetch_one(spec: tuple[str, dict]) -> tuple[list[tuple[bytes, int]], Counter]:
                dl_url, dl_hdr = spec
                for attempt in range(4):
                    try:
                        r = sess.get(dl_url, headers=dl_hdr, timeout=60)
                        r.raise_for_status()
                        return _process_raw_audio(r.content, group="russian")
                    except Exception:
                        if attempt + 1 >= 4:
                            st_err: Counter = Counter()
                            st_err["download_error"] += 1
                            return [], st_err
                        time.sleep(2 ** (attempt + 1))
                return [], Counter()

            with ThreadPoolExecutor(max_workers=8) as pool:
                for start in range(0, len(entries), 100):
                    chunk = entries[start : start + 100]
                    payload = {
                        "operation": "download",
                        "transfers": ["basic"],
                        "objects": [{"oid": oid, "size": sz} for oid, sz, _, _ in chunk],
                    }
                    b_res = None
                    for attempt in range(5):
                        resp = sess.post(
                            batch_url,
                            json=payload,
                            headers={"Accept": "application/vnd.git-lfs+json", "Content-Type": "application/vnd.git-lfs+json"},
                            timeout=60,
                        )
                        if resp.status_code == 429 or resp.status_code >= 500:
                            time.sleep(3 * (attempt + 1))
                            continue
                        resp.raise_for_status()
                        b_res = resp.json()
                        break
                    if b_res is None:
                        raise RuntimeError(f"LFS batch failed after retries at offset {start}")
                    by_oid = {
                        obj["oid"]: (
                            obj["actions"]["download"]["href"],
                            obj["actions"]["download"].get("header", {}),
                        )
                        for obj in b_res["objects"]
                        if "actions" in obj and "download" in obj["actions"]
                    }
                    fetch_specs = [by_oid[oid] for oid, _, _, _ in chunk if oid in by_oid]
                    chunk_meta = [(spk, sp_hint) for oid, _, spk, sp_hint in chunk if oid in by_oid]
                    res = list(pool.map(_fetch_one, fetch_specs))
                    for (spk, sp_hint), (flacs, st_loc) in zip(chunk_meta, res):
                        stats.update(st_loc)
                        for seg_idx, (fb, ns) in enumerate(flacs):
                            writer.add(
                                fb,
                                clip_id=f"v3_{source}_{counter:07d}_s{seg_idx:02d}",
                                speaker=spk,
                                split_hint=sp_hint,
                                group="russian",
                                lang="ru",
                                n_samples=ns,
                            )
                        counter += 1
                    if counter % 1000 < 100 or start + 100 >= len(entries):
                        print(f"[langswap_ru_v3] {counter}/{len(entries)} processed ({stats['kept']} kept)", flush=True)

        elif source == "lem_utau":
            with ThreadPoolExecutor(max_workers=8) as pool:
                for pq_rel, sp_hint in (("utau/train-00000-of-00001.parquet", "train"), ("utau/validation-00000-of-00001.parquet", "val_seen")):
                    p = Path(
                        hf_hub_download(
                            repo_id="wik-wav/lem-singing-corpus",
                            filename=pq_rel,
                            repo_type="dataset",
                            local_dir=str(work_tmp / "hf"),
                        )
                    )
                    tbl = pq.read_table(p, columns=["file_name", "audio"])
                    fnames = tbl.column("file_name").to_pylist()
                    audios = tbl.column("audio").to_pylist()
                    for i in range(0, len(fnames), 128):
                        sub_items = []
                        for fn, blob in zip(fnames[i : i + 128], audios[i : i + 128]):
                            raw_b = (blob or {}).get("bytes")
                            if not raw_b:
                                stats["missing_bytes"] += 1
                                continue
                            parts = str(fn).split("/")
                            lang = "ja" if "/ja/" in f"/{fn}" or (len(parts) >= 3 and parts[-2] == "ja") else "en"
                            sub_items.append((raw_b, lang))
                        res = list(pool.map(lambda it: _process_raw_audio(it[0], group="singing"), sub_items))
                        for (_, lang), (flacs, st_loc) in zip(sub_items, res):
                            stats.update(st_loc)
                            for seg_idx, (fb, ns) in enumerate(flacs):
                                writer.add(
                                    fb,
                                    clip_id=f"v3_{source}_{counter:07d}_s{seg_idx:02d}",
                                    speaker="lem_utau",
                                    split_hint=sp_hint,
                                    group="singing",
                                    lang=lang,
                                    n_samples=ns,
                                )
                            counter += 1

        elif source == "nus48e":
            repo_dir = Path(
                snapshot_download(
                    repo_id="guey-khala-mari/NUS-48E",
                    repo_type="dataset",
                    allow_patterns=["corpus/*/*/*.wav"],
                    local_dir=str(work_tmp / "repo"),
                )
            )
            subj_dirs = sorted(p for p in (repo_dir / "corpus").iterdir() if p.is_dir())
            unseen_subjs = {p.name for p in subj_dirs[-2:]} if len(subj_dirs) >= 4 else set()
            for subj_dir in subj_dirs:
                spk = f"nus48e_{subj_dir.name}"
                sp_hint = "val_unseen" if subj_dir.name in unseen_subjs else "train"
                for sub_mode, grp in (("sing", "singing"), ("read", "expressive")):
                    d = subj_dir / sub_mode
                    if not d.is_dir():
                        continue
                    for wp in sorted(d.glob("*.wav")):
                        add_raw(wp.read_bytes(), speaker=spk, split_hint=sp_hint, group=grp, lang="en")

        elif source == "ravdess_song":
            zpath = work_tmp / "ravdess_song.zip"
            _http_download("https://zenodo.org/api/records/1188976/files/Audio_Song_Actors_01-24.zip/content", zpath)
            with zipfile.ZipFile(zpath, "r") as zf:
                for fn in sorted(zf.namelist()):
                    if not fn.lower().endswith(".wav") or "__MACOSX" in fn:
                        continue
                    m = re.search(r"Actor_(\d+)", fn)
                    if not m:
                        continue
                    spk = f"rav_actor_{int(m.group(1)):02d}"
                    add_raw(zf.read(fn), speaker=spk, split_hint="train", group="singing", lang="en")

        elif source == "csd":
            zpath = work_tmp / "csd.zip"
            _http_download("https://zenodo.org/api/records/4785016/files/CSD.zip/content", zpath)
            with zipfile.ZipFile(zpath, "r") as zf:
                for fn in sorted(zf.namelist()):
                    if "__MACOSX" in fn or not fn.lower().endswith(".wav"):
                        continue
                    if "/english/wav/" in fn:
                        lang = "en"
                    elif "/korean/wav/" in fn:
                        lang = "ko"
                    else:
                        continue
                    add_raw(zf.read(fn), speaker="csd_singer1", split_hint="train", group="singing", lang=lang)

        elif source == "cantoria":
            zpath = work_tmp / "cantoria.zip"
            _http_download("https://zenodo.org/api/records/5878677/files/CantoriaDataset_v1.0.0.zip/content", zpath)
            with zipfile.ZipFile(zpath, "r") as zf:
                for fn in sorted(zf.namelist()):
                    if "__MACOSX" in fn or not fn.lower().endswith(".wav"):
                        continue
                    m = re.search(r"_([SATB])\.wav$", fn)
                    if not m:
                        continue
                    spk = f"cantoria_{m.group(1).lower()}"
                    add_raw(zf.read(fn), speaker=spk, split_hint="train", group="singing", lang="es")

        elif source == "lada":
            zpath = work_tmp / "lada.zip"
            _http_download("https://zenodo.org/api/records/7396774/files/dataset_lada_48khz.zip/content", zpath)
            with zipfile.ZipFile(zpath, "r") as zf, ThreadPoolExecutor(max_workers=8) as pool:
                wav_names = [fn for fn in sorted(zf.namelist()) if "__MACOSX" not in fn and fn.lower().endswith((".wav", ".flac"))]
                for i in range(0, len(wav_names), 128):
                    chunk = wav_names[i : i + 128]
                    blobs = [zf.read(fn) for fn in chunk]
                    res = list(pool.map(lambda b: _process_raw_audio(b, group="speech_multi"), blobs))
                    for flacs, st_loc in res:
                        stats.update(st_loc)
                        for seg_idx, (fb, ns) in enumerate(flacs):
                            writer.add(
                                fb,
                                clip_id=f"v3_{source}_{counter:07d}_s{seg_idx:02d}",
                                speaker="uk_lada",
                                split_hint="train",
                                group="speech_multi",
                                lang="uk",
                                n_samples=ns,
                            )
                        counter += 1

        elif source == "daps_cleanraw":
            tgz_path = Path(
                hf_hub_download(
                    repo_id="Scicom-intl/clean-speech-raw-sources",
                    filename="DAPS_daps.tar.gz",
                    repo_type="dataset",
                    local_dir=str(work_tmp / "hf"),
                )
            )
            unseen_daps = {"daps_f10", "daps_m10"}
            with tarfile.open(tgz_path, "r:gz") as tf:
                for member in tf:
                    if not member.isfile() or not member.name.lower().endswith(".wav"):
                        continue
                    bn = os.path.basename(member.name)
                    if "/cleanraw/" not in member.name or bn.startswith("._"):
                        continue
                    raw_spk = bn.split("_", 1)[0].lower()
                    if not re.match(r"^[fm]\d+$", raw_spk):
                        continue
                    spk = f"daps_{raw_spk}"
                    sp_hint = "val_unseen" if spk in unseen_daps else "train"
                    fobj = tf.extractfile(member)
                    if fobj is None:
                        continue
                    add_raw(fobj.read(), speaker=spk, split_hint=sp_hint, group="expressive", lang="en")

        elif source == "musdb18hq":
            url = "https://zenodo.org/api/records/3338373/files/musdb18hq.zip/content"
            final_url, items = _read_zip_cd_over_http(url)
            vocal_entries = [it for it in items if it[0].endswith("/vocals.wav") and "__MACOSX" not in it[0]]
            for fn, comp_m, csz, usz, loff in vocal_entries:
                parts = fn.split("/")
                track_name = parts[1] if len(parts) >= 3 else Path(fn).parent.name
                slug = re.sub(r"[^a-z0-9]+", "_", track_name.lower()).strip("_")[:40]
                spk = f"musdb_{slug}"
                raw_b = _fetch_zip_member_http(final_url, comp_m, csz, loff)
                add_raw(raw_b, speaker=spk, split_hint="train", group="singing", lang="en", musdb_filter=True)

        else:
            raise ValueError(f"Unknown V3 source: {source}")

        rows = writer.finalize()
    finally:
        shutil.rmtree(work_tmp, ignore_errors=True)

    schema = pa.schema([
        ("clip_id", pa.string()),
        ("speaker", pa.string()),
        ("split_hint", pa.string()),
        ("group", pa.string()),
        ("lang", pa.string()),
        ("source", pa.string()),
        ("shard_name", pa.string()),
        ("offset", pa.int64()),
        ("nbytes", pa.int64()),
        ("n_samples", pa.int64()),
        ("duration_s", pa.float64()),
    ])
    tbl = pa.Table.from_pylist(rows, schema=schema)
    tmp_pq = meta_dir / f"{source}.parquet.tmp"
    pq.write_table(tbl, tmp_pq)
    os.replace(tmp_pq, meta_pq)

    summary = {
        "source": source,
        "clips": len(rows),
        "hours": round(sum(r["duration_s"] for r in rows) / 3600.0, 3),
        "speakers": len({r["speaker"] for r in rows}),
        "shards": sorted({r["shard_name"] for r in rows}),
        "filter_stats": dict(stats),
        "wall_seconds": round(time.time() - t0, 1),
    }
    stats_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    done_flag.write_text("ok\n", encoding="utf-8")
    vol.commit()
    print(
        f"[{source}] DONE | clips={summary['clips']} | {summary['hours']}h | spk={summary['speakers']} | stats={summary['filter_stats']} | {summary['wall_seconds']}s",
        flush=True,
    )
    return summary


@app.function(image=image, volumes={"/vol": vol}, cpu=4, memory=16384, timeout=1800)
def prepare_prosody_manifests() -> list[str]:
    import pyarrow as pa
    import pyarrow.parquet as pq

    meta_dir = V3_ROOT / "meta"
    man_dir = meta_dir / "shard_manifests"
    man_dir.mkdir(parents=True, exist_ok=True)
    pros_dir = V3_ROOT / "prosody"
    pros_dir.mkdir(parents=True, exist_ok=True)

    tables = [pq.read_table(meta_dir / f"{src}.parquet") for src in SOURCES]
    combined = pa.concat_tables(tables)
    cols = combined.to_pydict()
    n = combined.num_rows
    clip_idxs = list(range(V3_CLIP_IDX_START, V3_CLIP_IDX_START + n))
    combined = combined.append_column("clip_idx", pa.array(clip_idxs, type=pa.int64()))

    raw_all_tmp = meta_dir / "all_v3_raw.parquet.tmp"
    pq.write_table(combined, raw_all_tmp)
    os.replace(raw_all_tmp, meta_dir / "all_v3_raw.parquet")

    by_shard: dict[str, list[dict]] = {}
    for i in range(n):
        sn = cols["shard_name"][i]
        by_shard.setdefault(sn, []).append({
            "clip_idx": clip_idxs[i],
            "shard_name": sn,
            "offset": int(cols["offset"][i]),
            "nbytes": int(cols["nbytes"][i]),
            "n_samples": int(cols["n_samples"][i]),
        })

    man_schema = pa.schema([
        ("clip_idx", pa.int64()),
        ("shard_name", pa.string()),
        ("offset", pa.int64()),
        ("nbytes", pa.int64()),
        ("n_samples", pa.int64()),
    ])
    for sn, srows in sorted(by_shard.items()):
        stem = sn[:-4]
        out_p = man_dir / f"{stem}.parquet"
        tmp_p = man_dir / f"{stem}.parquet.tmp"
        pq.write_table(pa.Table.from_pylist(srows, schema=man_schema), tmp_p)
        os.replace(tmp_p, out_p)

    vol.commit()
    stems = sorted(sn[:-4] for sn in by_shard)
    print(f"[Manifest] Assigned clip_idx [{V3_CLIP_IDX_START}..{V3_CLIP_IDX_START + n - 1}] across {len(stems)} shards ({n} clips).", flush=True)
    return stems


@app.function(
    image=image,
    volumes={"/vol": vol},
    gpu="L4",
    cpu=4,
    memory=16384,
    timeout=3600,
)
def extract_shard_prosody(shard_stem: str) -> dict:
    import numpy as np
    import pyarrow.parquet as pq
    import soundfile as sf
    import soxr
    import torch

    from nvc2.pitch import RMVPEExtractor

    man_p = V3_ROOT / "meta" / "shard_manifests" / f"{shard_stem}.parquet"
    pros_p = V3_ROOT / "prosody" / f"{shard_stem}.pt"
    shard_p = V3_ROOT / "shards" / f"{shard_stem}.bin"

    tbl = pq.read_table(man_p)
    cols = tbl.to_pydict()
    expected_ids = [int(x) for x in cols["clip_idx"]]
    if pros_p.is_file() and pros_p.stat().st_size > 0:
        try:
            existing = torch.load(str(pros_p), map_location="cpu", weights_only=False)
            if isinstance(existing, dict) and all(cid in existing for cid in expected_ids):
                return {"shard": shard_stem, "clips": len(expected_ids), "skipped": True}
        except Exception:
            pass

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rmvpe = RMVPEExtractor("/vol/assets/rmvpe/rmvpe.pt").to(device)
    out: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    offsets = cols["offset"]
    nbytes_l = cols["nbytes"]

    def _decode_16k(i: int) -> tuple[int, np.ndarray]:
        with open(shard_p, "rb") as sf_fd:
            sf_fd.seek(int(offsets[i]))
            raw = sf_fd.read(int(nbytes_l[i]))
        wav44, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
        if wav44.ndim > 1:
            wav44 = wav44.mean(axis=1)
        w16 = soxr.resample(wav44, sr, 16_000, quality="HQ").astype(np.float32)
        return expected_ids[i], w16

    with ThreadPoolExecutor(max_workers=4) as pool:
        for cid, w16 in pool.map(_decode_16k, range(len(expected_ids))):
            with torch.inference_mode():
                f0, prob = rmvpe(torch.from_numpy(w16).to(device))
            out[int(cid)] = (
                f0.detach().cpu().numpy().astype(np.float16),
                np.clip(np.round(prob.detach().cpu().numpy() * 255.0), 0, 255).astype(np.uint8),
            )

    tmp_pt = pros_p.with_name(pros_p.name + ".tmp")
    torch.save(out, str(tmp_pt))
    os.replace(tmp_pt, pros_p)
    vol.commit()
    dt = round(time.time() - t0, 1)
    print(f"[RMVPE] {shard_stem}: {len(out)} clips in {dt}s", flush=True)
    return {"shard": shard_stem, "clips": len(out), "skipped": False, "wall_seconds": dt}


@app.function(
    image=image,
    volumes={"/vol": vol},
    cpu=8,
    memory=32768,
    timeout=3600,
)
def assemble_v3_index() -> dict:
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch

    from nvc2.config import AudioConfig
    from nvc2.dataset import PilotShardDataset

    t0 = time.time()
    legacy_df = pd.read_parquet(LEGACY_ROOT / "index.parquet")
    dropped_langswap = int((legacy_df["source"] == "langswap_ru").sum())
    legacy_kept = legacy_df[legacy_df["source"] != "langswap_ru"].copy()
    legacy_unseen = set(legacy_kept.loc[legacy_kept["split"] == "val_unseen", "speaker"].unique())

    v3_raw = pd.read_parquet(V3_ROOT / "meta" / "all_v3_raw.parquet")

    # Determine final unseen speaker set (strictly disjoint from all seen/legacy train speakers)
    legacy_seen = set(legacy_kept.loc[legacy_kept["split"].isin(["train", "val_seen"]), "speaker"].unique())
    v3_unseen_req = set(v3_raw.loc[v3_raw["split_hint"] == "val_unseen", "speaker"].unique())
    if v3_unseen_req & legacy_seen:
        raise ValueError(f"Unseen overlap with legacy train speakers: {v3_unseen_req & legacy_seen}")
    unseen_speakers = legacy_unseen | v3_unseen_req

    # Hold out val_seen clips cleanly per speaker for new V3 train speakers that have no val_seen
    v3_raw["split"] = v3_raw["split_hint"]
    v3_raw.loc[v3_raw["speaker"].isin(unseen_speakers), "split"] = "val_unseen"

    rng = random.Random(42)
    for spk, grp_df in v3_raw[v3_raw["split"] != "val_unseen"].groupby("speaker"):
        n_total = len(grp_df)
        n_val = int((grp_df["split"] == "val_seen").sum())
        if n_val == 0 and n_total >= 15:
            want = min(10, max(2, round(0.01 * n_total)))
            want = min(want, n_total - 10)
            if want > 0:
                idxs = list(grp_df.index)
                rng.shuffle(idxs)
                v3_raw.loc[idxs[:want], "split"] = "val_seen"
        elif n_val > max(12, int(0.10 * n_total)):
            # Keep val_seen compact on large corpora while ensuring train >= 10 clips
            excess = list(grp_df[grp_df["split"] == "val_seen"].index)[max(6, min(15, n_total // 20)) :]
            v3_raw.loc[excess, "split"] = "train"

    v3_cols = v3_raw[
        ["clip_id", "speaker", "split", "group", "lang", "source", "shard_name", "offset", "nbytes", "n_samples", "duration_s", "clip_idx"]
    ].copy()
    v3_cols["sid"] = -1

    leg_cols = legacy_kept[
        ["clip_id", "speaker", "split", "group", "lang", "source", "shard_name", "offset", "nbytes", "n_samples", "duration_s", "clip_idx", "sid"]
    ].copy()

    merged = pd.concat([leg_cols, v3_cols], ignore_index=True)

    seen_mask = merged["split"].isin(["train", "val_seen"])
    unseen_mask = merged["split"] == "val_unseen"
    train_speakers = sorted(merged.loc[seen_mask, "speaker"].unique())
    unseen_all = sorted(merged.loc[unseen_mask, "speaker"].unique())
    overlap = set(train_speakers) & set(unseen_all)
    if overlap:
        raise ValueError(f"Speaker overlap between train/val_seen and val_unseen: {sorted(overlap)}")
    # Verify every train speaker has >=1 clip in split=='train'
    train_only_spks = set(merged.loc[merged["split"] == "train", "speaker"].unique())
    missing_train = set(train_speakers) - train_only_spks
    if missing_train:
        # Promote speakers that ended up only in val_seen into train so every sid has >=1 train clip
        merged.loc[merged["speaker"].isin(missing_train), "split"] = "train"

    spk_to_sid = {spk: idx for idx, spk in enumerate(train_speakers)}
    merged["sid"] = merged["speaker"].map(lambda s: spk_to_sid.get(s, -1)).astype("int64")

    # Full structural integrity check over merged shards & prosody caches
    legacy_shards = {p.name: p for p in (LEGACY_ROOT / "shards").iterdir() if p.is_file()}
    v3_shards = {p.name: p for p in (V3_ROOT / "shards").iterdir() if p.is_file()}
    if set(legacy_shards) & set(v3_shards):
        raise ValueError("Shard filename collision between dataset_44k and dataset_v3!")
    all_shards = {**legacy_shards, **v3_shards}
    all_prosody = {
        **{p.name: p for p in (LEGACY_ROOT / "prosody").iterdir() if p.is_file()},
        **{p.name: p for p in (V3_ROOT / "prosody").iterdir() if p.is_file()},
    }

    for sn, grp in merged.groupby("shard_name"):
        if sn not in all_shards:
            raise FileNotFoundError(f"Missing shard {sn}")
        sz = all_shards[sn].stat().st_size
        max_end = int((grp["offset"] + grp["nbytes"]).max())
        min_off = int(grp["offset"].min())
        min_nb = int(grp["nbytes"].min())
        if min_off < 0 or min_nb <= 0 or max_end > sz:
            raise ValueError(f"Invalid byte range in shard {sn}: max_end={max_end} size={sz}")
        p_name = Path(sn).with_suffix(".pt").name
        if p_name not in all_prosody or all_prosody[p_name].stat().st_size == 0:
            raise FileNotFoundError(f"Missing prosody cache {p_name}")
        # Verify keys exist for every v3 shard (and spot-check legacy)
        if sn.startswith("v3_"):
            pdata = torch.load(str(all_prosody[p_name]), map_location="cpu", weights_only=False)
            missing_keys = set(int(x) for x in grp["clip_idx"]) - set(pdata.keys())
            if missing_keys:
                raise KeyError(f"Missing {len(missing_keys)} prosody keys in {p_name}")

    # Smoke-test PilotShardDataset compatibility over combined symlink view
    smoke_dir = Path("/tmp/v3_smoke")
    shutil.rmtree(smoke_dir, ignore_errors=True)
    (smoke_dir / "shards").mkdir(parents=True, exist_ok=True)
    (smoke_dir / "prosody").mkdir(parents=True, exist_ok=True)
    for name, p in all_shards.items():
        (smoke_dir / "shards" / name).symlink_to(p)
    for name, p in all_prosody.items():
        (smoke_dir / "prosody" / name).symlink_to(p)

    v3_sample = merged[merged["shard_name"].str.startswith("v3_") & (merged["split"] == "train")].sample(n=min(10, int((merged["shard_name"].str.startswith("v3_")).sum())), random_state=7)
    leg_sample = merged[~merged["shard_name"].str.startswith("v3_") & (merged["split"] == "train")].sample(n=5, random_state=7)
    smoke_rows = []
    for _, r in pd.concat([v3_sample, leg_sample]).iterrows():
        d = r.to_dict()
        d["local_sid"] = int(d["sid"])
        smoke_rows.append(d)
    smoke_meta = {"num_speakers": len(train_speakers), "clips": smoke_rows}
    ds = PilotShardDataset(smoke_dir, split="train", cfg=AudioConfig(), metadata=smoke_meta)
    for i in range(len(ds)):
        item = ds[i]
        assert item["wav_44"].ndim == 1 and len(item["wav_44"]) == AudioConfig().crop_samples
        assert torch.isfinite(item["wav_44"]).all() and torch.isfinite(item["f0_100"]).all()
        assert float(item["wav_44"].abs().max()) > 0.0
    shutil.rmtree(smoke_dir, ignore_errors=True)

    # Write final parquet & detailed report
    schema = pa.schema([
        ("clip_id", pa.string()),
        ("speaker", pa.string()),
        ("split", pa.string()),
        ("group", pa.string()),
        ("lang", pa.string()),
        ("source", pa.string()),
        ("shard_name", pa.string()),
        ("offset", pa.int64()),
        ("nbytes", pa.int64()),
        ("n_samples", pa.int64()),
        ("duration_s", pa.float64()),
        ("clip_idx", pa.int64()),
        ("sid", pa.int64()),
    ])
    tbl_out = pa.Table.from_pandas(merged, schema=schema, preserve_index=False)
    idx_tmp = V3_ROOT / "index.parquet.tmp"
    pq.write_table(tbl_out, idx_tmp)
    os.replace(idx_tmp, V3_ROOT / "index.parquet")

    per_source_ingest = {}
    for src in SOURCES:
        sp = V3_ROOT / "meta" / f"{src}_stats.json"
        if sp.is_file():
            per_source_ingest[src] = json.loads(sp.read_text(encoding="utf-8"))

    by_source = {
        str(src): {
            "clips": int(len(g)),
            "hours": round(float(g["duration_s"].sum()) / 3600.0, 2),
            "speakers": int(g["speaker"].nunique()),
        }
        for src, g in merged.groupby("source")
    }
    by_group_train = {
        str(grp): round(float(g["duration_s"].sum()) / 3600.0, 2)
        for grp, g in merged[merged["split"] == "train"].groupby("group")
    }
    by_split = {
        str(sp): {
            "clips": int(len(g)),
            "hours": round(float(g["duration_s"].sum()) / 3600.0, 2),
            "speakers": int(g["speaker"].nunique()),
        }
        for sp, g in merged.groupby("split")
    }
    report = {
        "total_clips": int(len(merged)),
        "total_hours": round(float(merged["duration_s"].sum()) / 3600.0, 2),
        "train_speakers": len(train_speakers),
        "unseen_speakers": unseen_all,
        "num_unseen_speakers": len(unseen_all),
        "dropped_legacy_langswap_clips": dropped_langswap,
        "v3_new_shards": len(v3_shards),
        "v3_new_gb": round(sum(p.stat().st_size for p in v3_shards.values()) / (1024 ** 3), 2),
        "hours_by_split": by_split,
        "train_hours_by_group": by_group_train,
        "by_source": by_source,
        "ingest_source_stats": per_source_ingest,
        "excluded_sources": EXCLUDED_SOURCES,
        "smoke_test_passed_clips": len(smoke_rows),
        "assemble_wall_seconds": round(time.time() - t0, 1),
    }
    rep_tmp = V3_ROOT / "dataset_v3_report.json.tmp"
    rep_tmp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    os.replace(rep_tmp, V3_ROOT / "dataset_v3_report.json")
    vol.commit()
    print(f"[V3 Index] DONE | {report['total_clips']} clips | {report['total_hours']}h | {report['train_speakers']} train spk | {report['num_unseen_speakers']} unseen spk", flush=True)
    return report


@app.local_entrypoint()
def main(
    only_sources: str = "",
    skip_ingest: bool = False,
    skip_prosody: bool = False,
    report_out: str = "/home/kanoyo/Проекты/gem-rvc-rs/bench/nvc2/dataset_v3_report.json",
) -> None:
    src_list = [s.strip() for s in only_sources.split(",") if s.strip()] if only_sources else SOURCES
    if not skip_ingest:
        stats_list = list(ingest_source.map(src_list))
        for st in stats_list:
            print(f"Ingest {st['source']}: {st['clips']} clips, {st['hours']}h, stats={st['filter_stats']}", flush=True)

    stems = prepare_prosody_manifests.remote()
    if not skip_prosody and stems:
        p_res = list(extract_shard_prosody.map(stems))
        done_n = sum(1 for r in p_res if not r.get("skipped"))
        print(f"Prosody shards extracted={done_n}, skipped={len(p_res) - done_n}", flush=True)

    report = assemble_v3_index.remote()
    out_p = Path(report_out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {out_p} ({report['total_hours']}h total, {report['total_clips']} clips).", flush=True)
