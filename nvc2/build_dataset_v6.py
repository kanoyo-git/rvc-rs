"""Standalone, resumable builder & verifier for curated >=44.1 kHz `dataset_balanced_v6` (no Modal required).

Works identically on a local workstation and in Google Colab + Google Drive.
Excludes dry audiobooks (HiFi-TTS), speaker-bloating Spanish (OpenSLR-ES), and single-speaker
non-target-language dumps. Balances singing, diverse Russian/Slavic conversational speech
(Balalaika-longform + langswap + ruslan + lada), and expressive/conversational English speech
(EARS + Expresso + VCTK + OpenSLR-UK + DAPS + RAVDESS).
"""

from __future__ import annotations

import argparse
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
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
import torch

from .build_balanced_dataset import (
    SHARD_MAX_BYTES,
    SR,
    _atomic_write_json,
    _atomic_write_jsonl,
    _cap_speaker_train,
    _parse_group_weights,
    _read_jsonl,
    _sampler_group_mass,
    _segment_on_troughs,
    _trim_silence_bounds,
    cmd_cluster_balalaika,
    cmd_ingest_balalaika,
)
from .config import AudioConfig
from .dataset import DEFAULT_GROUP_WEIGHTS, PilotShardDataset
from .pitch import RMVPEExtractor
from .validation import select_transfer_clips

V6_GROUP_WEIGHTS = "singing=0.37,singing_extreme=0.02,russian=0.27,expressive=0.22,speech_multi=0.12"

HSVC_DOMAINS = (
    "v1_wavs",
    "ears",
    "gtsinger_v2",
    "m4singer",
    "openslr_uk",
    "expresso_conv",
    "slavic",
    "ravdess",
)

EXTRA_SOURCES = (
    "langswap_ru_v3",
    "nus48e",
    "daps_cleanraw",
    "ravdess_song",
    "csd",
    "cantoria",
    "lada",
    "musdb18hq",
    "emvd",
)

ALL_NON_BALALAIKA_SOURCES = tuple(f"hsvc_{d}" for d in HSVC_DOMAINS) + EXTRA_SOURCES
SOURCE_IDX_BASE = {name: 10_000_000 + i * 1_000_000 for i, name in enumerate(ALL_NON_BALALAIKA_SOURCES)}

GTSINGER_LANG_MAP = {
    "EN": "en",
    "ZH": "zh",
    "JA": "ja",
    "KO": "ko",
    "RU": "ru",
    "ES": "es",
    "DE": "de",
    "FR": "fr",
    "IT": "it",
}


def _http_download(url: str, dst: Path, retries: int = 4) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and dst.stat().st_size > 0:
        return
    tmp = dst.with_name(dst.name + ".tmp")
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "nvc3-v6/1.0"})
            with urllib.request.urlopen(req, timeout=180) as resp, open(tmp, "wb") as out:
                shutil.copyfileobj(resp, out, length=1024 * 1024)
            os.replace(tmp, dst)
            return
        except Exception:
            if attempt + 1 >= retries:
                raise
            time.sleep(2 ** (attempt + 1))


def _read_zip_cd_over_http(url: str) -> tuple[str, list[tuple[str, int, int, int, int]]]:
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "nvc3-v6/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        final_url = resp.geturl()
        size = int(resp.headers["Content-Length"])

    def _range(start: int, end: int) -> bytes:
        r = urllib.request.Request(
            final_url,
            headers={"Range": f"bytes={start}-{end}", "User-Agent": "nvc3-v6/1.0"},
        )
        with urllib.request.urlopen(r, timeout=60) as resp:
            return resp.read()

    tail = _range(max(0, size - 65557), size - 1)
    eocd = tail.rfind(b"PK\x05\x06")
    if eocd < 0:
        raise RuntimeError("ZIP EOCD signature not found")
    _, _, _, _, cd_size, cd_off = struct.unpack_from("<HHHHII", tail, eocd + 4)
    if cd_size == 0xFFFFFFFF or cd_off == 0xFFFFFFFF:
        loc = tail.rfind(b"PK\x06\x07", 0, eocd)
        z64_off = struct.unpack_from("<Q", tail, loc + 8)[0]
        z64 = _range(z64_off, z64_off + 56)
        cd_size, cd_off = struct.unpack_from("<QQ", z64, 40)

    cd = _range(cd_off, cd_off + cd_size - 1)
    items: list[tuple[str, int, int, int, int]] = []
    pos = 0
    while pos < len(cd):
        if cd[pos : pos + 4] != b"PK\x01\x02":
            break
        comp_m = struct.unpack_from("<H", cd, pos + 10)[0]
        csz, usz = struct.unpack_from("<II", cd, pos + 20)
        nlen, xlen, clen = struct.unpack_from("<HHH", cd, pos + 28)
        loff = struct.unpack_from("<I", cd, pos + 42)[0]
        name = cd[pos + 46 : pos + 46 + nlen].decode("utf-8", errors="replace")
        extra = cd[pos + 46 + nlen : pos + 46 + nlen + xlen]
        if csz == 0xFFFFFFFF or usz == 0xFFFFFFFF or loff == 0xFFFFFFFF:
            ep = 0
            while ep + 4 <= len(extra):
                hdr_id, hdr_sz = struct.unpack_from("<HH", extra, ep)
                ep += 4
                if hdr_id == 0x0001:
                    off_p = ep
                    if usz == 0xFFFFFFFF:
                        usz = struct.unpack_from("<Q", extra, off_p)[0]
                        off_p += 8
                    if csz == 0xFFFFFFFF:
                        csz = struct.unpack_from("<Q", extra, off_p)[0]
                        off_p += 8
                    if loff == 0xFFFFFFFF:
                        loff = struct.unpack_from("<Q", extra, off_p)[0]
                    break
                ep += hdr_sz
        items.append((name, comp_m, int(csz), int(usz), int(loff)))
        pos += 46 + nlen + xlen + clen
    return final_url, items


def _fetch_zip_member_http(final_url: str, comp_m: int, csz: int, loff: int) -> bytes:
    req = urllib.request.Request(
        final_url,
        headers={"Range": f"bytes={loff}-{loff + 30 + csz + 512}", "User-Agent": "nvc3-v6/1.0"},
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        blob = resp.read()
    nlen, xlen = struct.unpack_from("<HH", blob, 26)
    data_off = 30 + nlen + xlen
    raw = blob[data_off : data_off + csz]
    if len(raw) < csz:
        req2 = urllib.request.Request(
            final_url,
            headers={"Range": f"bytes={loff + data_off}-{loff + data_off + csz - 1}", "User-Agent": "nvc3-v6/1.0"},
        )
        with urllib.request.urlopen(req2, timeout=180) as resp2:
            raw = resp2.read()
    if comp_m == 0:
        return raw
    if comp_m == 8:
        return zlib.decompress(raw, -zlib.MAX_WBITS)
    raise ValueError(f"Unsupported ZIP compression method: {comp_m}")


def _spectral_narrowband_reject(wav: np.ndarray, sr: int = SR) -> bool:
    n_fft = 2048
    hop = 1024
    if len(wav) < n_fft:
        frames = np.pad(wav, (0, n_fft - len(wav)))[None, :]
    else:
        n_f = 1 + (len(wav) - n_fft) // hop
        picks = np.linspace(0, n_f - 1, 64, dtype=np.int64) if n_f > 64 else np.arange(n_f, dtype=np.int64)
        idx = np.arange(n_fft)[None, :] + (picks * hop)[:, None]
        frames = wav[idx]
    spec = np.fft.rfft(frames * np.hanning(n_fft)[None, :], axis=1)
    pwr = np.mean(spec.real ** 2 + spec.imag ** 2, axis=0)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    e_low = float(np.mean(pwr[(freqs >= 100.0) & (freqs <= 4000.0)]))
    e_hi = float(np.mean(pwr[(freqs >= 8000.0) & (freqs <= 16000.0)]))
    ratio_db = 10.0 * math.log10((e_hi + 1e-18) / (e_low + 1e-18))
    tot = float(np.sum(pwr))
    if tot <= 1e-18:
        return True
    cum = np.cumsum(pwr) / tot
    bw95 = float(freqs[min(int(np.searchsorted(cum, 0.95)), len(freqs) - 1)])
    return (ratio_db < -65.0) and (bw95 < 5500.0)


def _process_raw_audio(
    raw_bytes: bytes,
    *,
    group: str,
    musdb_filter: bool = False,
) -> tuple[list[tuple[bytes, int]], Counter]:
    st: Counter = Counter()
    try:
        wav, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=True)
    except Exception:
        st["decode_error"] += 1
        return [], st

    if sr < SR:
        st["sr_lt_44100"] += 1
        return [], st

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

    chunks_mono = _segment_on_troughs(mono, SR)
    chunks_pairs: list[tuple[np.ndarray, np.ndarray | None]] = []
    off = 0
    for ch in chunks_mono:
        n = len(ch)
        chunks_pairs.append((ch, stereo[off : off + n] if stereo is not None else None))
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
            st["too_short"] += 1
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
                st["too_short" if sub_dur < 1.2 else "too_long"] += 1
                continue

            if musdb_filter:
                active_mask = np.abs(sub) > 1e-4
                active_rms = float(np.sqrt(np.mean(sub[active_mask].astype(np.float64) ** 2) + 1e-12)) if np.any(active_mask) else 0.0
                if 20.0 * math.log10(max(active_rms, 1e-9)) <= -35.0:
                    st["musdb_low_rms"] += 1
                    continue
                if st_sub is not None and len(st_sub) >= len(sub):
                    l = st_sub[: len(sub), 0].astype(np.float64)
                    r = st_sub[: len(sub), 1].astype(np.float64)
                    side_mid = math.sqrt(float(np.mean((l - r) ** 2))) / (math.sqrt(float(np.mean((l + r) ** 2))) + 1e-8)
                    if side_mid >= 0.25:
                        st["musdb_wet_stereo"] += 1
                        continue
                w = int(0.05 * SR)
                h = int(0.025 * SR)
                nf = max(1, (len(sub) - w) // h)
                idx = np.arange(w)[None, :] + np.arange(nf)[:, None] * h
                frm_db = 10.0 * np.log10(np.mean(sub[idx].astype(np.float64) ** 2, axis=1) + 1e-12)
                if float(np.percentile(frm_db, 10)) > -32.0:
                    st["musdb_bleed_p10"] += 1
                    continue

            if float(np.mean(np.abs(sub) >= 0.999)) > 0.005:
                st["clipped"] += 1
                continue

            w = int(0.05 * SR)
            h = int(0.025 * SR)
            nf = max(1, (len(sub) - w) // h)
            idx = np.arange(w)[None, :] + np.arange(nf)[:, None] * h
            frm_db = 10.0 * np.log10(np.mean(sub[idx].astype(np.float64) ** 2, axis=1) + 1e-12)
            if float(np.percentile(frm_db, 95)) < sil_thresh:
                st["silent"] += 1
                continue

            if _spectral_narrowband_reject(sub, SR):
                st["narrowband"] += 1
                continue

            mx = float(np.max(np.abs(sub)))
            if mx > 0.995:
                sub = (sub * (0.99 / mx)).astype(np.float32)

            buf = io.BytesIO()
            sf.write(buf, sub, SR, format="FLAC", subtype="PCM_16")
            out_flacs.append((buf.getvalue(), int(len(sub))))
            st["kept"] += 1

    return out_flacs, st


class _ShardWriter:
    def __init__(self, source: str, shards_dir: Path, clip_idx_start: int):
        self.source = source
        self.shards_dir = shards_dir
        self.shards_dir.mkdir(parents=True, exist_ok=True)
        self.shard_idx = 0
        self.next_clip_idx = clip_idx_start
        self.offset = 0
        self.fd = None
        self.cur_name = ""
        self.tmp_pairs: list[tuple[Path, Path]] = []
        self.rows: list[dict] = []

    def _open_next(self) -> None:
        if self.fd is not None:
            self.fd.close()
        self.cur_name = f"v6_{self.source}_{self.shard_idx:03d}.bin"
        dst = self.shards_dir / self.cur_name
        tmp = dst.with_name(dst.name + ".tmp")
        self.fd = open(tmp, "wb")
        self.tmp_pairs.append((tmp, dst))
        self.offset = 0
        self.shard_idx += 1

    def add(
        self,
        flac_bytes: bytes,
        *,
        clip_id: str,
        speaker: str,
        split: str,
        group: str,
        lang: str,
        n_samples: int,
    ) -> None:
        if self.fd is None or (self.offset > 0 and self.offset + len(flac_bytes) > SHARD_MAX_BYTES):
            self._open_next()
        off = self.offset
        self.fd.write(flac_bytes)
        self.offset += len(flac_bytes)
        cid = self.next_clip_idx
        self.next_clip_idx += 1
        self.rows.append({
            "clip_idx": cid,
            "clip_id": clip_id,
            "speaker": speaker,
            "split": split,
            "group": group,
            "lang": lang,
            "source": self.source,
            "shard_name": self.cur_name,
            "offset": off,
            "nbytes": len(flac_bytes),
            "n_samples": int(n_samples),
            "duration_s": round(float(n_samples) / float(SR), 4),
        })

    def finalize(self) -> list[dict]:
        if self.fd is not None:
            self.fd.close()
            self.fd = None
        for tmp, dst in self.tmp_pairs:
            if tmp.is_file():
                if tmp.stat().st_size == 0 and not self.rows:
                    tmp.unlink(missing_ok=True)
                else:
                    os.replace(tmp, dst)
        return self.rows


def _load_hsvc_manifest(meta_dir: Path, tmp_dir: Path | None = None) -> dict[str, tuple[str, str, str]]:
    """Download/cache `archives/manifests.tar` and return basename -> (speaker, split, domain)."""
    from huggingface_hub import hf_hub_download

    cache_json = meta_dir / "hsvc_manifest_map.json"
    if cache_json.is_file():
        raw = json.loads(cache_json.read_text(encoding="utf-8"))
        return {k: (v[0], v[1], v[2]) for k, v in raw.items()}

    dl_root = (tmp_dir / "hf_meta") if tmp_dir is not None else (meta_dir / "hf_cache")
    dl_root.mkdir(parents=True, exist_ok=True)
    tar_p = Path(
        hf_hub_download(
            repo_id="IAHispano/hsvc-48k-flac-756h",
            filename="archives/manifests.tar",
            repo_type="dataset",
            local_dir=str(dl_root),
        )
    )
    with tarfile.open(tar_p, "r") as tf:
        data = json.load(tf.extractfile("manifest.json"))

    mapping: dict[str, list[str]] = {}
    for key, split_out in (
        ("train", "train"),
        ("val_seen", "val_seen"),
        ("unseen_vctk", "val_unseen"),
        ("unseen_vocalset", "val_unseen"),
        ("unseen_gtsinger", "val_unseen"),
        ("unseen_ears", "val_unseen"),
        ("unseen_m4singer", "val_unseen"),
        ("unseen_uk", "val_unseen"),
    ):
        for it in data.get(key, []):
            bn = os.path.basename(str(it.get("path", "")))
            spk = str(it.get("speaker", "")).strip()
            dom = str(it.get("domain", "")).strip()
            if bn and spk:
                mapping[bn] = [spk, split_out, dom]
    _atomic_write_json(cache_json, mapping)
    tar_p.unlink(missing_ok=True)
    return {k: (v[0], v[1], v[2]) for k, v in mapping.items()}


def _classify_hsvc(domain_tar: str, manifest_domain: str, speaker: str) -> tuple[str, str]:
    """Return (group, lang) for a clip from an HSVC domain archive."""
    if domain_tar == "gtsinger_v2":
        m = re.match(r"^gt_([A-Z]{2})-", speaker)
        lang = GTSINGER_LANG_MAP.get(m.group(1), "en") if m else "en"
        return "singing", lang
    if domain_tar == "m4singer":
        return "singing", "zh"
    if domain_tar == "slavic":
        return "russian", "ru"
    if domain_tar == "openslr_uk":
        return "speech_multi", "en"
    if domain_tar in ("expresso_conv", "ravdess"):
        return "expressive", "en"
    if domain_tar == "ears":
        if manifest_domain == "singing_techniques":
            return "singing", "en"
        return "expressive", "en"
    # v1_wavs mixes VocalSet (singing), Expresso (expressive), VCTK (speech_multi)
    if manifest_domain == "singing" or speaker.startswith("vs_"):
        return "singing", "en"
    if manifest_domain == "speech_expressive" or speaker.startswith("exp_"):
        return "expressive", "en"
    return "speech_multi", "en"


def _fallback_hsvc_speaker(domain_tar: str, member_name: str) -> str:
    parts = [p for p in member_name.split("/") if p]
    folder = parts[-2] if len(parts) >= 2 else "unk"
    if domain_tar == "slavic":
        return "ru_ruslan"
    if domain_tar == "expresso_conv":
        m = re.search(r"(ex0[1-4])", member_name.lower())
        return f"exp_{m.group(1)}" if m else f"exp_{folder}"
    if domain_tar == "ravdess":
        m = re.search(r"Actor_(\d+)", member_name, re.IGNORECASE)
        return f"rav_actor_{int(m.group(1)):02d}" if m else f"rav_{folder}"
    return f"{domain_tar}_{folder}"


def _verify_source_done(source: str, out_dir: Path) -> bool:
    meta_dir = out_dir / "meta" / "sources"
    done_p = meta_dir / f"{source}.done"
    jsonl_p = meta_dir / f"{source}.jsonl"
    if not (done_p.is_file() and jsonl_p.is_file()):
        return False
    rows = _read_jsonl(jsonl_p)
    if not rows:
        return False
    ends: dict[str, int] = {}
    for r in rows:
        sn = r["shard_name"]
        ends[sn] = max(ends.get(sn, 0), int(r["offset"]) + int(r["nbytes"]))
    return all((out_dir / "shards" / sn).is_file() and (out_dir / "shards" / sn).stat().st_size >= end for sn, end in ends.items())


def ingest_one_source(
    source: str,
    out_dir: Path,
    *,
    workers: int = 8,
    pilot_dir: Path | None = None,
    tmp_dir: Path | None = None,
    hsvc_map: dict[str, tuple[str, str, str]] | None = None,
) -> dict:
    from huggingface_hub import hf_hub_download, snapshot_download

    shards_dir = out_dir / "shards"
    pros_dir = out_dir / "prosody"
    src_meta_dir = out_dir / "meta" / "sources"
    shards_dir.mkdir(parents=True, exist_ok=True)
    pros_dir.mkdir(parents=True, exist_ok=True)
    src_meta_dir.mkdir(parents=True, exist_ok=True)

    if _verify_source_done(source, out_dir):
        st_prev = json.loads((src_meta_dir / f"{source}_stats.json").read_text(encoding="utf-8"))
        print(f"[v6:{source}] already verified ({st_prev.get('kept', 0)} clips, {st_prev.get('hours', 0)}h); skipping.", flush=True)
        return st_prev

    t0 = time.time()
    stats: Counter = Counter()

    if source == "emvd":
        if pilot_dir is None or not (pilot_dir / "shards" / "extra_emvd_000.bin").is_file():
            print(f"[v6:emvd] --pilot-dir not provided or extra_emvd_000.bin missing ({pilot_dir}); skipping optional emvd.", flush=True)
            return {"source": "emvd", "kept": 0, "skipped": True}
        shutil.copyfile(pilot_dir / "shards" / "extra_emvd_000.bin", shards_dir / "extra_emvd_000.bin")
        shutil.copyfile(pilot_dir / "prosody" / "extra_emvd_000.pt", pros_dir / "extra_emvd_000.pt")
        p_idx = json.loads((pilot_dir / "pilot_index.json").read_text(encoding="utf-8"))["clips"]
        rows = [
            {
                "clip_idx": int(r["clip_idx"]),
                "clip_id": str(r["clip_id"]),
                "speaker": str(r["speaker"]),
                "split": str(r["split"]),
                "group": "singing_extreme",
                "lang": str(r.get("lang", "en")),
                "source": "emvd",
                "shard_name": "extra_emvd_000.bin",
                "offset": int(r["offset"]),
                "nbytes": int(r["nbytes"]),
                "n_samples": int(r["n_samples"]),
                "duration_s": float(r["duration_s"]),
            }
            for r in p_idx
            if r.get("shard_name") == "extra_emvd_000.bin"
        ]
        _atomic_write_jsonl(src_meta_dir / "emvd.jsonl", rows)
        summary = {"source": "emvd", "kept": len(rows), "hours": round(sum(r["duration_s"] for r in rows) / 3600.0, 2), "elapsed_s": round(time.time() - t0, 1)}
        _atomic_write_json(src_meta_dir / "emvd_stats.json", summary)
        (src_meta_dir / "emvd.done").write_text("ok\n", encoding="utf-8")
        print(f"[v6:emvd] copied {len(rows)} clips ({summary['hours']}h) from pilot_data", flush=True)
        return summary

    writer = _ShardWriter(source, shards_dir, SOURCE_IDX_BASE[source])
    work_tmp = (tmp_dir / source) if tmp_dir is not None else (out_dir / "tmp_work" / source)
    shutil.rmtree(work_tmp, ignore_errors=True)
    work_tmp.mkdir(parents=True, exist_ok=True)
    counter = 0

    def _add_raw(raw_bytes: bytes, *, speaker: str, split: str, group: str, lang: str, musdb_filter: bool = False) -> None:
        nonlocal counter
        flacs, st_loc = _process_raw_audio(raw_bytes, group=group, musdb_filter=musdb_filter)
        stats.update(st_loc)
        for seg_idx, (fb, ns) in enumerate(flacs):
            writer.add(
                fb,
                clip_id=f"v6_{source}_{counter:07d}_s{seg_idx:02d}",
                speaker=speaker,
                split=split,
                group=group,
                lang=lang,
                n_samples=ns,
            )
        counter += 1

    try:
        if source.startswith("hsvc_"):
            domain = source[len("hsvc_"):]
            if hsvc_map is None:
                hsvc_map = _load_hsvc_manifest(out_dir / "meta")
            tar_path = Path(
                hf_hub_download(
                    repo_id="IAHispano/hsvc-48k-flac-756h",
                    filename=f"archives/{domain}.tar",
                    repo_type="dataset",
                    local_dir=str(work_tmp / "hf"),
                )
            )
            batch: list[tuple[bytes, str, str, str, str]] = []
            with ThreadPoolExecutor(max_workers=workers) as pool:

                def _flush(items: list[tuple[bytes, str, str, str, str]]) -> None:
                    nonlocal counter
                    if not items:
                        return
                    res = list(pool.map(lambda it: _process_raw_audio(it[0], group=it[3]), items))
                    for (_, spk, sp_out, grp, lng), (flacs, st_loc) in zip(items, res):
                        stats.update(st_loc)
                        for seg_idx, (fb, ns) in enumerate(flacs):
                            writer.add(
                                fb,
                                clip_id=f"v6_{source}_{counter:07d}_s{seg_idx:02d}",
                                speaker=spk,
                                split=sp_out,
                                group=grp,
                                lang=lng,
                                n_samples=ns,
                            )
                        counter += 1

                with tarfile.open(tar_path, "r") as tf:
                    for member in tf:
                        if not member.isfile() or not member.name.lower().endswith((".flac", ".wav")):
                            continue
                        bn = os.path.basename(member.name)
                        if bn in hsvc_map:
                            spk, sp_out, m_dom = hsvc_map[bn]
                        else:
                            spk = _fallback_hsvc_speaker(domain, member.name)
                            sp_out = "train"
                            m_dom = ""
                        grp, lng = _classify_hsvc(domain, m_dom, spk)
                        fobj = tf.extractfile(member)
                        if fobj is None:
                            continue
                        batch.append((fobj.read(), spk, sp_out, grp, lng))
                        if len(batch) >= 256:
                            _flush(batch)
                            batch.clear()
                    _flush(batch)
                    batch.clear()

        elif source == "langswap_ru_v3":
            import requests
            from requests.adapters import HTTPAdapter

            repo_dir = work_tmp / "repo"
            subprocess.run(
                ["git", "clone", "--depth", "1", "https://huggingface.co/datasets/langswap/dialogs-ru-emotional-conversations", str(repo_dir)],
                env={**os.environ, "GIT_LFS_SKIP_SMUDGE": "1"},
                check=True,
            )
            spk_map = {"M": "ru_langswap_m", "S": "ru_langswap_s", "D": "ru_langswap_d"}
            seen_rel: set[str] = set()
            entries: list[tuple[str, int, str, str]] = []
            for csv_name, sp_out in (("train.csv", "train"), ("test.csv", "train"), ("val.csv", "val_seen")):
                csv_p = repo_dir / csv_name
                if not csv_p.is_file():
                    continue
                with open(csv_p, "r", encoding="utf-8") as cf:
                    for row in csv.DictReader(cf, delimiter="|"):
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
                            entries.append((m_oid.group(1), int(m_sz.group(1)), spk_map[raw_spk], sp_out))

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
                            return [], Counter({"download_error": 1})
                        time.sleep(2 ** (attempt + 1))
                return [], Counter()

            with ThreadPoolExecutor(max_workers=workers) as pool:
                for start in range(0, len(entries), 100):
                    chunk = entries[start : start + 100]
                    payload = {"operation": "download", "transfers": ["basic"], "objects": [{"oid": oid, "size": sz} for oid, sz, _, _ in chunk]}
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
                        raise RuntimeError(f"LFS batch failed at offset {start}")
                    by_oid = {
                        obj["oid"]: (obj["actions"]["download"]["href"], obj["actions"]["download"].get("header", {}))
                        for obj in b_res["objects"]
                        if "actions" in obj and "download" in obj["actions"]
                    }
                    fetch_specs = [by_oid[oid] for oid, _, _, _ in chunk if oid in by_oid]
                    chunk_meta = [(spk, sp_out) for oid, _, spk, sp_out in chunk if oid in by_oid]
                    for (spk, sp_out), (flacs, st_loc) in zip(chunk_meta, pool.map(_fetch_one, fetch_specs)):
                        stats.update(st_loc)
                        for seg_idx, (fb, ns) in enumerate(flacs):
                            writer.add(
                                fb,
                                clip_id=f"v6_{source}_{counter:07d}_s{seg_idx:02d}",
                                speaker=spk,
                                split=sp_out,
                                group="russian",
                                lang="ru",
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
                sp_out = "val_unseen" if subj_dir.name in unseen_subjs else "train"
                for sub_mode, grp in (("sing", "singing"), ("read", "expressive")):
                    d = subj_dir / sub_mode
                    if d.is_dir():
                        for wp in sorted(d.glob("*.wav")):
                            _add_raw(wp.read_bytes(), speaker=spk, split=sp_out, group=grp, lang="en")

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
                    sp_out = "val_unseen" if spk in unseen_daps else "train"
                    fobj = tf.extractfile(member)
                    if fobj is not None:
                        _add_raw(fobj.read(), speaker=spk, split=sp_out, group="expressive", lang="en")

        elif source == "ravdess_song":
            zpath = work_tmp / "ravdess_song.zip"
            _http_download("https://zenodo.org/api/records/1188976/files/Audio_Song_Actors_01-24.zip/content", zpath)
            with zipfile.ZipFile(zpath, "r") as zf:
                for fn in sorted(zf.namelist()):
                    if not fn.lower().endswith(".wav") or "__MACOSX" in fn:
                        continue
                    m = re.search(r"Actor_(\d+)", fn)
                    if m:
                        _add_raw(zf.read(fn), speaker=f"rav_actor_{int(m.group(1)):02d}", split="train", group="singing", lang="en")

        elif source == "csd":
            zpath = work_tmp / "csd.zip"
            _http_download("https://zenodo.org/api/records/4785016/files/CSD.zip/content", zpath)
            with zipfile.ZipFile(zpath, "r") as zf:
                for fn in sorted(zf.namelist()):
                    if "__MACOSX" in fn or not fn.lower().endswith(".wav"):
                        continue
                    lang = "en" if "/english/wav/" in fn else ("ko" if "/korean/wav/" in fn else None)
                    if lang:
                        _add_raw(zf.read(fn), speaker="csd_singer1", split="train", group="singing", lang=lang)

        elif source == "cantoria":
            zpath = work_tmp / "cantoria.zip"
            _http_download("https://zenodo.org/api/records/5878677/files/CantoriaDataset_v1.0.0.zip/content", zpath)
            with zipfile.ZipFile(zpath, "r") as zf:
                for fn in sorted(zf.namelist()):
                    if "__MACOSX" in fn or not fn.lower().endswith(".wav"):
                        continue
                    m = re.search(r"_([SATB])\.wav$", fn)
                    if m:
                        _add_raw(zf.read(fn), speaker=f"cantoria_{m.group(1).lower()}", split="train", group="singing", lang="es")

        elif source == "lada":
            zpath = work_tmp / "lada.zip"
            _http_download("https://zenodo.org/api/records/7396774/files/dataset_lada_48khz.zip/content", zpath)
            with zipfile.ZipFile(zpath, "r") as zf, ThreadPoolExecutor(max_workers=workers) as pool:
                wav_names = [fn for fn in sorted(zf.namelist()) if "__MACOSX" not in fn and fn.lower().endswith((".wav", ".flac"))]
                for i in range(0, len(wav_names), 128):
                    blobs = [zf.read(fn) for fn in wav_names[i : i + 128]]
                    for flacs, st_loc in pool.map(lambda b: _process_raw_audio(b, group="russian"), blobs):
                        stats.update(st_loc)
                        for seg_idx, (fb, ns) in enumerate(flacs):
                            writer.add(
                                fb,
                                clip_id=f"v6_{source}_{counter:07d}_s{seg_idx:02d}",
                                speaker="uk_lada",
                                split="train",
                                group="russian",
                                lang="uk",
                                n_samples=ns,
                            )
                        counter += 1

        elif source == "musdb18hq":
            final_url, items = _read_zip_cd_over_http("https://zenodo.org/api/records/3338373/files/musdb18hq.zip/content")
            vocal_entries = [it for it in items if it[0].endswith("/vocals.wav") and "__MACOSX" not in it[0]]
            for fn, comp_m, csz, _, loff in vocal_entries:
                parts = fn.split("/")
                track_name = parts[1] if len(parts) >= 3 else Path(fn).parent.name
                slug = re.sub(r"[^a-z0-9]+", "_", track_name.lower()).strip("_")[:40]
                raw_b = _fetch_zip_member_http(final_url, comp_m, csz, loff)
                _add_raw(raw_b, speaker=f"musdb_{slug}", split="train", group="singing", lang="en", musdb_filter=True)

        else:
            raise ValueError(f"Unknown v6 source: {source}")

        rows = writer.finalize()
    finally:
        shutil.rmtree(work_tmp, ignore_errors=True)

    _atomic_write_jsonl(src_meta_dir / f"{source}.jsonl", rows)
    hours = round(sum(r["duration_s"] for r in rows) / 3600.0, 2)
    summary = {
        "source": source,
        "kept": len(rows),
        "hours": hours,
        "speakers": len({r["speaker"] for r in rows}),
        "stats": dict(stats),
        "elapsed_s": round(time.time() - t0, 1),
    }
    _atomic_write_json(src_meta_dir / f"{source}_stats.json", summary)
    (src_meta_dir / f"{source}.done").write_text("ok\n", encoding="utf-8")
    print(f"[v6:{source}] DONE | {len(rows)} clips | {hours}h | {summary['speakers']} spk | {summary['elapsed_s']}s", flush=True)
    return summary


def cmd_ingest_sources(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(args.tmp_dir) if args.tmp_dir is not None else None
    if args.sources == "all":
        sources = list(ALL_NON_BALALAIKA_SOURCES)
    else:
        sources = [s.strip() for s in args.sources.split(",") if s.strip()]
    hsvc_map = _load_hsvc_manifest(out_dir / "meta", tmp_dir=tmp_dir) if any(s.startswith("hsvc_") for s in sources) else None
    for src in sources:
        ingest_one_source(src, out_dir, workers=args.workers, pilot_dir=args.pilot_dir, tmp_dir=tmp_dir, hsvc_map=hsvc_map)


def cmd_extract_prosody(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    shards_dir = out_dir / "shards"
    pros_dir = out_dir / "prosody"
    pros_dir.mkdir(parents=True, exist_ok=True)

    all_rows: list[dict] = []
    src_meta_dir = out_dir / "meta" / "sources"
    if src_meta_dir.is_dir():
        for jp in sorted(src_meta_dir.glob("*.jsonl")):
            all_rows.extend(_read_jsonl(jp))
    bal_p = out_dir / "meta" / "balalaika_clustered.jsonl"
    if bal_p.is_file():
        all_rows.extend(_read_jsonl(bal_p))

    by_shard: dict[str, list[dict]] = defaultdict(list)
    for r in all_rows:
        by_shard[r["shard_name"]].append(r)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rmvpe = RMVPEExtractor(Path(args.assets_dir) / "rmvpe" / "rmvpe.pt").to(device).eval()

    done_n = 0
    skip_n = 0
    for sn, srows in sorted(by_shard.items()):
        stem = Path(sn).stem
        pros_p = pros_dir / f"{stem}.pt"
        if pros_p.is_file() and pros_p.stat().st_size > 0:
            prev = torch.load(str(pros_p), map_location="cpu", weights_only=False)
            if all(int(r["clip_idx"]) in prev for r in srows):
                skip_n += 1
                continue

        t0 = time.time()
        shard_p = shards_dir / sn

        def _dec(row: dict) -> tuple[int, np.ndarray]:
            with open(shard_p, "rb") as fd:
                fd.seek(int(row["offset"]))
                raw = fd.read(int(row["nbytes"]))
            w44, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
            if w44.ndim > 1:
                w44 = w44.mean(axis=1)
            return int(row["clip_idx"]), soxr.resample(w44, sr, 16_000, quality="HQ").astype(np.float32)

        with ThreadPoolExecutor(max_workers=8) as pool:
            decoded = list(pool.map(_dec, srows))
        # Sort by length so length-bucketed batches of 32 have near-zero padding overhead (~5x faster on L4!).
        decoded.sort(key=lambda it: len(it[1]))
        out_map: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        bs = 32 if device.type == "cuda" else 4
        for start in range(0, len(decoded), bs):
            chunk = decoded[start : start + bs]
            max_len = max(len(w) for _, w in chunk)
            batch_np = np.zeros((len(chunk), max_len), dtype=np.float32)
            for bi, (_, w) in enumerate(chunk):
                batch_np[bi, : len(w)] = w
            batch_t = torch.from_numpy(batch_np).to(device, non_blocking=True)
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                f0_b, prob_b = rmvpe(batch_t)
            f0_cpu = f0_b.float().cpu().numpy()
            prob_cpu = prob_b.float().cpu().numpy()
            for bi, (cid, w) in enumerate(chunk):
                nf = min(f0_cpu.shape[1], 1 + len(w) // 160)
                out_map[cid] = (
                    f0_cpu[bi, :nf].astype(np.float16),
                    np.clip(np.round(prob_cpu[bi, :nf] * 255.0), 0, 255).astype(np.uint8),
                )
        tmp_p = pros_p.with_name(pros_p.name + ".tmp")
        torch.save(out_map, str(tmp_p))
        os.replace(tmp_p, pros_p)
        done_n += 1
        print(f"[v6:prosody] {stem}: {len(out_map)} clips in {time.time() - t0:.1f}s ({done_n} done, {skip_n} skipped)", flush=True)
    print(f"[v6:prosody] DONE | extracted={done_n} | skipped={skip_n}", flush=True)


def cmd_assemble(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    shards_dir = out_dir / "shards"
    pros_dir = out_dir / "prosody"
    src_meta_dir = out_dir / "meta" / "sources"
    target_weights = _parse_group_weights(args.group_weights)

    merged: list[dict] = []
    seen_cid: set[int] = set()
    for jp in sorted(src_meta_dir.glob("*.jsonl")):
        for r in _read_jsonl(jp):
            cid = int(r["clip_idx"])
            if cid in seen_cid:
                raise ValueError(f"Duplicate clip_idx {cid} in {jp.name}")
            seen_cid.add(cid)
            merged.append(r)

    bal_p = out_dir / "meta" / "balalaika_clustered.jsonl"
    if bal_p.is_file():
        for r in _read_jsonl(bal_p):
            cid = int(r["clip_idx"])
            if cid in seen_cid:
                raise ValueError(f"Duplicate clip_idx {cid} in balalaika_clustered.jsonl")
            seen_cid.add(cid)
            merged.append(r)
    elif args.require_balalaika:
        raise FileNotFoundError(f"Missing {bal_p}")

    rng = random.Random(42)
    dropped_caps: dict[str, int] = {}
    for spk, cap_s in [
        ("ru_ruslan", float(args.ruslan_max_sec)),
        ("uk_lada", 18_000.0),
        ("exp_ex01", float(args.expresso_max_spk_sec)),
        ("exp_ex02", float(args.expresso_max_spk_sec)),
        ("exp_ex03", float(args.expresso_max_spk_sec)),
        ("exp_ex04", float(args.expresso_max_spk_sec)),
    ]:
        merged, drp = _cap_speaker_train(merged, spk, cap_s, rng)
        if drp:
            dropped_caps[spk] = drp

    # Promote seen speakers missing from train, and enforce >=2 train clips per train speaker (for TimbrePerceiver!).
    train_spks_present = {r["speaker"] for r in merged if r["split"] == "train"}
    val_seen_only = {r["speaker"] for r in merged if r["split"] == "val_seen"} - train_spks_present
    if val_seen_only:
        for r in merged:
            if r["speaker"] in val_seen_only and r["split"] == "val_seen":
                r["split"] = "train"

    # Carve out val_seen clips for sources that had only train clips (for rich TransferCheck).
    train_by_spk: dict[str, list[int]] = defaultdict(list)
    val_seen_spks = {r["speaker"] for r in merged if r["split"] == "val_seen"}
    for i, r in enumerate(merged):
        if r["split"] == "train":
            train_by_spk[r["speaker"]].append(i)
    for spk, idxs in sorted(train_by_spk.items()):
        if spk not in val_seen_spks and len(idxs) >= 12:
            pick = rng.sample(idxs, min(2, max(1, len(idxs) // 20)))
            for idx in pick:
                merged[idx]["split"] = "val_seen"

    # Enforce >=2 train clips per train speaker so distinct-utterance reference sampling always succeeds.
    train_counts = Counter(r["speaker"] for r in merged if r["split"] == "train")
    lt2_spks = {s for s, c in train_counts.items() if c < 2}
    if lt2_spks:
        merged = [r for r in merged if r["speaker"] not in lt2_spks]
        print(f"[v6:assemble] Dropped {len(lt2_spks)} train speakers with <2 clips: {sorted(lt2_spks)[:10]}", flush=True)

    seen_speakers = sorted({r["speaker"] for r in merged if r["split"] in ("train", "val_seen")})
    unseen_speakers = sorted({r["speaker"] for r in merged if r["split"] == "val_unseen"})
    overlap = set(seen_speakers) & set(unseen_speakers)
    if overlap:
        raise ValueError(f"Speaker overlap between seen and unseen: {sorted(overlap)[:10]}")

    spk_to_local = {spk: idx for idx, spk in enumerate(seen_speakers)}
    for r in merged:
        r["orig_sid"] = spk_to_local[r["speaker"]] if r["split"] in ("train", "val_seen") else -1
        r["local_sid"] = r["orig_sid"]

    by_shard: dict[str, list[dict]] = defaultdict(list)
    for r in merged:
        by_shard[r["shard_name"]].append(r)

    print(f"[v6:assemble] Verifying {len(by_shard)} shards and prosody caches...", flush=True)
    for sn, srows in sorted(by_shard.items()):
        sp = shards_dir / sn
        if not sp.is_file():
            raise FileNotFoundError(f"Missing shard: {sp}")
        sz = sp.stat().st_size
        if min(r["offset"] for r in srows) < 0 or min(r["nbytes"] for r in srows) <= 0 or max(r["offset"] + r["nbytes"] for r in srows) > sz:
            raise ValueError(f"Invalid byte range in {sn}")
        pp = pros_dir / Path(sn).with_suffix(".pt").name
        if not pp.is_file() or pp.stat().st_size == 0:
            raise FileNotFoundError(f"Missing or empty prosody: {pp}")
        pdata = torch.load(str(pp), map_location="cpu", weights_only=False)
        missing = [r["clip_idx"] for r in srows if r["clip_idx"] not in pdata]
        if missing:
            raise KeyError(f"Missing {len(missing)} prosody keys in {pp.name} (first={missing[0]})")

    audio_cfg = AudioConfig()
    # Smoke-test return_ref=True across 30 stratified train clips!
    train_only = [r for r in merged if r["split"] == "train"]
    ds_ref = PilotShardDataset(
        out_dir, split="train", cfg=audio_cfg,
        metadata={"num_speakers": len(seen_speakers), "clips": train_only},
        return_ref=True,
    )
    stride = max(1, len(ds_ref) // 30)
    checked_ref = 0
    for idx in range(0, min(len(ds_ref), stride * 30), stride):
        it = ds_ref[idx]
        assert it["wav_44"].shape == (audio_cfg.crop_samples,)
        assert it["wav_44_ref"].shape == (audio_cfg.crop_samples,)
        assert torch.isfinite(it["wav_44"]).all() and torch.isfinite(it["wav_44_ref"]).all()
        assert torch.isfinite(it["f0_100"]).all()
        assert float(it["wav_44"].abs().max()) > 0.0 and float(it["wav_44_ref"].abs().max()) > 0.0
        checked_ref += 1

    # Verify TransferCheck clip selection on val_seen.
    val_seen_ds = PilotShardDataset(
        out_dir, split="val_seen", cfg=audio_cfg,
        metadata={"num_speakers": len(seen_speakers), "clips": [r for r in merged if r["split"] == "val_seen"]},
    )
    xfer_items = select_transfer_clips(val_seen_ds)
    assert len(xfer_items) == 24

    split_counts: Counter = Counter()
    group_counts: Counter = Counter()
    train_group_s: defaultdict[str, float] = defaultdict(float)
    train_group_spks: defaultdict[str, set[str]] = defaultdict(set)
    by_source: defaultdict[str, dict] = defaultdict(lambda: {"clips": 0, "train_s": 0.0, "total_s": 0.0, "spks": set(), "unseen": set()})
    for r in merged:
        split_counts[r["split"]] += 1
        group_counts[r["group"]] += 1
        bs = by_source[r["source"]]
        bs["clips"] += 1
        bs["total_s"] += r["duration_s"]
        if r["split"] == "train":
            train_group_s[r["group"]] += r["duration_s"]
            train_group_spks[r["group"]].add(r["speaker"])
            bs["train_s"] += r["duration_s"]
            bs["spks"].add(r["speaker"])
        elif r["split"] == "val_unseen":
            bs["unseen"].add(r["speaker"])

    total_hours = round(sum(r["duration_s"] for r in merged) / 3600.0, 2)
    payload = {
        "full": True,
        "dataset": "dataset_balanced_v6",
        "speaker_ids": seen_speakers,
        "num_speakers": len(seen_speakers),
        "train_speakers": seen_speakers,
        "unseen_speakers": unseen_speakers,
        "splits": dict(split_counts),
        "groups": dict(group_counts),
        "total_hours": total_hours,
        "clips": merged,
    }
    _atomic_write_json(out_dir / "pilot_index.json", payload)

    report = {
        "dataset": "dataset_balanced_v6",
        "total_clips": len(merged),
        "total_hours": total_hours,
        "train_hours": round(sum(train_group_s.values()) / 3600.0, 2),
        "train_speakers": len(seen_speakers),
        "train_speakers_with_lt2_clips": 0,
        "dropped_lt2_speakers": len(lt2_spks),
        "num_unseen_speakers": len(unseen_speakers),
        "unseen_speakers": unseen_speakers,
        "splits": dict(split_counts),
        "num_shards": len(by_shard),
        "dropped_by_cap": dropped_caps,
        "train_by_group": {
            g: {"hours": round(train_group_s[g] / 3600.0, 2), "speakers": len(train_group_spks[g])}
            for g in sorted(train_group_s)
        },
        "by_source": {
            s: {
                "clips": v["clips"],
                "train_hours": round(v["train_s"] / 3600.0, 2),
                "total_hours": round(v["total_s"] / 3600.0, 2),
                "train_speakers": len(v["spks"]),
                "unseen_speakers": len(v["unseen"]),
            }
            for s, v in sorted(by_source.items(), key=lambda kv: -kv[1]["train_s"])
        },
        "target_group_weights": target_weights,
        "sampler_effective_default": _sampler_group_mass(train_only, DEFAULT_GROUP_WEIGHTS),
        "sampler_effective_target": _sampler_group_mass(train_only, target_weights),
        "return_ref_smoke_clips": checked_ref,
        "transfer_check_clips": len(xfer_items),
    }
    _atomic_write_json(out_dir / "dataset_balanced_v6_report.json", report)
    print(f"[v6:assemble] DONE | {report['train_hours']}h train | {report['train_speakers']} train spk | {report['num_unseen_speakers']} unseen spk", flush=True)


def cmd_download_assets(args: argparse.Namespace) -> None:
    """Download required pretrain/eval assets (`contentvec`, `rmvpe`, `ecapa`, `pc_nsf_hifigan_2025`) to Drive/local."""
    assets_dir = Path(args.assets_dir)
    vocoder_dir = Path(args.vocoder_dir)
    assets_dir.mkdir(parents=True, exist_ok=True)
    vocoder_dir.mkdir(parents=True, exist_ok=True)

    # 1. ContentVec (Applio HF mirror, verified in crates/nvc/src/catalog/embedder.rs)
    cv_dir = assets_dir / "contentvec"
    cv_base = "https://huggingface.co/IAHispano/Applio/resolve/main/Resources/embedders/contentvec"
    for fname in ("config.json", "pytorch_model.bin"):
        _http_download(f"{cv_base}/{fname}", cv_dir / fname)
    print(f"[v6:assets] contentvec OK -> {cv_dir}", flush=True)

    # 1b. mHuBERT-147 (utter-project/mHuBERT-147, verified in crates/nvc/src/catalog/embedder.rs)
    mh_dir = assets_dir / "mhubert147"
    mh_base = "https://huggingface.co/utter-project/mHuBERT-147/resolve/main"
    for fname in ("config.json", "preprocessor_config.json", "model.safetensors"):
        _http_download(f"{mh_base}/{fname}", mh_dir / fname)
    print(f"[v6:assets] mhubert147 OK -> {mh_dir}", flush=True)

    # 2. RMVPE
    rmvpe_path = assets_dir / "rmvpe" / "rmvpe.pt"
    _http_download("https://huggingface.co/Politrees/RVC_resources/resolve/main/predictors/rmvpe.pt", rmvpe_path)
    print(f"[v6:assets] rmvpe OK -> {rmvpe_path}", flush=True)

    # 3. ECAPA-TDNN (SpeechBrain VoxCeleb)
    ecapa_path = assets_dir / "ecapa" / "embedding_model.ckpt"
    _http_download("https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb/resolve/main/embedding_model.ckpt", ecapa_path)
    print(f"[v6:assets] ecapa OK -> {ecapa_path}", flush=True)

    # 4. OpenVPI PC-NSF-HiFiGAN 2025.02 (dynamic asset lookup via GitHub releases API)
    if not ((vocoder_dir / "config.json").is_file() and (vocoder_dir / "model.ckpt").is_file()):
        req = urllib.request.Request(
            "https://api.github.com/repos/openvpi/vocoders/releases",
            headers={"User-Agent": "nvc3-v6/1.0", "Accept": "application/vnd.github+json"},
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            releases = json.loads(resp.read().decode("utf-8"))
        zip_url = None
        for rel in releases:
            for asset in rel.get("assets", []):
                name = str(asset.get("name", ""))
                if "pc_nsf_hifigan_44.1k_hop512_128bin_2025" in name and name.endswith(".zip"):
                    zip_url = str(asset["browser_download_url"])
                    break
            if zip_url:
                break
        if not zip_url:
            raise RuntimeError("Could not locate pc_nsf_hifigan_44.1k_hop512_128bin_2025*.zip on openvpi/vocoders releases")
        zpath = vocoder_dir / "pc_nsf_hifigan_2025.zip"
        _http_download(zip_url, zpath)
        with zipfile.ZipFile(zpath, "r") as zf:
            for fn in zf.namelist():
                bn = os.path.basename(fn)
                if bn in ("config.json", "model.ckpt"):
                    (vocoder_dir / bn).write_bytes(zf.read(fn))
        zpath.unlink(missing_ok=True)
    assert (vocoder_dir / "config.json").is_file() and (vocoder_dir / "model.ckpt").is_file()
    print(f"[v6:assets] pc_nsf_hifigan_2025 OK -> {vocoder_dir}", flush=True)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    pd = sub.add_parser("download-assets")
    pd.add_argument("--assets-dir", type=Path, required=True)
    pd.add_argument("--vocoder-dir", type=Path, required=True)
    pd.set_defaults(func=cmd_download_assets)

    ps = sub.add_parser("ingest-sources")
    ps.add_argument("--out-dir", type=Path, required=True)
    ps.add_argument("--pilot-dir", type=Path, default=None)
    ps.add_argument("--tmp-dir", type=Path, default=None, help="Fast local scratch dir for tar/zip downloads (e.g. /content/tmp_v6)")
    ps.add_argument("--sources", type=str, default="all")
    ps.add_argument("--workers", type=int, default=8)
    ps.set_defaults(func=cmd_ingest_sources)

    pb = sub.add_parser("ingest-balalaika")
    pb.add_argument("--out-dir", type=Path, required=True)
    pb.add_argument("--dl-dir", type=Path, default=None, help="Fast local scratch dir for tar downloads (e.g. /content/tmp_bal)")
    pb.add_argument("--repo-id", type=str, default="lab260/Balalaika-longform")
    pb.add_argument("--workers", type=int, default=8)
    pb.add_argument("--max-train-tars", type=int, default=23)
    pb.add_argument("--include-val", action=argparse.BooleanOptionalAction, default=True)
    pb.add_argument("--include-test", action=argparse.BooleanOptionalAction, default=False)
    pb.set_defaults(func=cmd_ingest_balalaika)

    pc = sub.add_parser("cluster-balalaika")
    pc.add_argument("--out-dir", type=Path, required=True)
    pc.add_argument("--assets-dir", type=Path, required=True)
    pc.add_argument("--same-ch-thr", type=float, default=0.76)
    pc.add_argument("--cross-ch-thr", type=float, default=0.82)
    pc.add_argument("--unseen-leak-thr", type=float, default=0.72)
    pc.add_argument("--min-spk-sec", type=float, default=120.0)
    pc.add_argument("--max-spk-sec", type=float, default=9000.0)
    pc.set_defaults(func=cmd_cluster_balalaika)

    pp = sub.add_parser("extract-prosody")
    pp.add_argument("--out-dir", type=Path, required=True)
    pp.add_argument("--assets-dir", type=Path, required=True)
    pp.set_defaults(func=cmd_extract_prosody)

    pa = sub.add_parser("assemble")
    pa.add_argument("--out-dir", type=Path, required=True)
    pa.add_argument("--ruslan-max-sec", type=float, default=36_000.0)
    pa.add_argument("--expresso-max-spk-sec", type=float, default=14_400.0)
    pa.add_argument("--group-weights", type=str, default=V6_GROUP_WEIGHTS)
    pa.add_argument("--require-balalaika", action=argparse.BooleanOptionalAction, default=True)
    pa.set_defaults(func=cmd_assemble)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
