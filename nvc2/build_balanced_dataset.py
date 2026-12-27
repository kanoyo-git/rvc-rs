"""Build curated balanced >=44.1 kHz dataset (`dataset_balanced_v4`) without Modal or PyArrow."""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import random
import shutil
import tarfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
import torch

from .config import AudioConfig
from .dataset import DEFAULT_GROUP_WEIGHTS, HierarchicalGroupSampler, PilotShardDataset
from .pitch import RMVPEExtractor
from .validation import load_ecapa, select_transfer_clips

SR = 44_100
SHARD_MAX_BYTES = 450 * 1024 * 1024
BALALAIKA_CLIP_IDX_BASE = 2_000_000
BALALAIKA_TAR_STRIDE = 100_000
TARGET_GROUP_WEIGHTS = {
    "singing": 0.38,
    "singing_extreme": 0.04,
    "expressive": 0.20,
    "russian": 0.20,
    "speech_multi": 0.18,
}


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def _read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _trim_silence_bounds(wav: np.ndarray, sr: int = SR, thresh_db: float = -55.0) -> tuple[int, int]:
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
    return max(0, int(active[0]) * hop - pad_samples), min(len(wav), int(active[-1]) * hop + win + pad_samples)


def _segment_on_troughs(
    wav: np.ndarray,
    sr: int = SR,
    min_sec: float = 2.0,
    max_sec: float = 12.0,
    hard_max_sec: float = 14.0,
) -> list[np.ndarray]:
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
    rem = len(wav) - pos
    if rem >= int(1.2 * sr):
        segs.append(wav[pos:])
    elif segs and len(segs[-1]) + rem <= int(15.0 * sr):
        segs[-1] = np.concatenate([segs[-1], wav[pos:]])
    elif rem > 0:
        segs.append(wav[pos:])
    return segs


def _check_fullband_16k(wav: np.ndarray, sr: int = SR) -> tuple[bool, float, float, float]:
    n_fft = 2048
    hop = 1024
    if len(wav) < n_fft:
        frames = np.pad(wav, (0, n_fft - len(wav)))[None, :]
    else:
        n_f = 1 + (len(wav) - n_fft) // hop
        idx_all = np.arange(n_fft)[None, :] + np.arange(n_f)[:, None] * hop
        raw_frames = wav[idx_all]
        frm_db = 10.0 * np.log10(np.mean(raw_frames.astype(np.float64) ** 2, axis=1) + 1e-12)
        active = np.flatnonzero(frm_db >= -50.0)
        if len(active) == 0:
            active = np.flatnonzero(frm_db >= float(np.median(frm_db)))
        if len(active) == 0:
            active = np.arange(n_f)
        if len(active) > 64:
            picks = active[np.linspace(0, len(active) - 1, 64, dtype=np.int64)]
        else:
            picks = active
        frames = raw_frames[picks]
    spec = np.fft.rfft(frames * np.hanning(n_fft)[None, :], axis=1)
    pwr = np.mean(spec.real ** 2 + spec.imag ** 2, axis=0)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    ref = float(np.mean(pwr[(freqs >= 100.0) & (freqs <= 4000.0)]))
    if ref <= 1e-18:
        return False, -120.0, -120.0, -120.0

    def _band_db(lo: float, hi: float) -> float:
        e = float(np.mean(pwr[(freqs >= lo) & (freqs <= hi)]))
        return 10.0 * math.log10((e + 1e-18) / (ref + 1e-18))

    b4_8 = _band_db(4000.0, 8000.0)
    b8_16 = _band_db(8000.0, 16000.0)
    b12_16 = _band_db(12000.0, 16000.0)
    ok = (b8_16 >= -48.0) and (b12_16 >= -52.0)
    return ok, round(b4_8, 2), round(b8_16, 2), round(b12_16, 2)


def _process_balalaika_flac(raw_bytes: bytes) -> tuple[list[tuple[bytes, int, float, float]], Counter]:
    local_stats: Counter = Counter()
    try:
        wav, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=True)
    except Exception:
        local_stats["decode_error"] += 1
        return [], local_stats
    if sr < SR:
        local_stats["sr_lt_44100"] += 1
        return [], local_stats

    if wav.shape[1] >= 2:
        l = wav[:, 0].astype(np.float64)
        r = wav[:, 1].astype(np.float64)
        side_mid = math.sqrt(float(np.mean((l - r) ** 2))) / (math.sqrt(float(np.mean((l + r) ** 2))) + 1e-8)
        if side_mid >= 0.25:
            local_stats["wet_stereo"] += 1
            return [], local_stats
        mono = wav.mean(axis=1).astype(np.float32)
    else:
        mono = wav[:, 0].astype(np.float32)

    if sr != SR:
        mono = soxr.resample(mono, sr, SR, quality="HQ").astype(np.float32)
    mono = np.nan_to_num(mono, nan=0.0, posinf=0.0, neginf=0.0)

    ts, te = _trim_silence_bounds(mono, SR, thresh_db=-55.0)
    mono = mono[ts:te]
    if len(mono) < int(1.2 * SR):
        local_stats["too_short"] += 1
        return [], local_stats

    out: list[tuple[bytes, int, float, float]] = []
    for seg in _segment_on_troughs(mono, SR):
        s0, s1 = _trim_silence_bounds(seg, SR, thresh_db=-55.0)
        seg = seg[s0:s1]
        dur = len(seg) / float(SR)
        if dur < 1.2:
            local_stats["too_short"] += 1
            continue
        sub_chunks = [seg[i : i + 10 * SR] for i in range(0, len(seg), 10 * SR)] if dur > 15.0 else [seg]
        for sub in sub_chunks:
            sdur = len(sub) / float(SR)
            if sdur < 1.2 or sdur > 15.0:
                local_stats["too_short" if sdur < 1.2 else "too_long"] += 1
                continue
            if float(np.mean(np.abs(sub) >= 0.999)) > 0.005:
                local_stats["clipped"] += 1
                continue
            w = int(0.05 * SR)
            h = int(0.025 * SR)
            nf = max(1, (len(sub) - w) // h)
            idx = np.arange(w)[None, :] + np.arange(nf)[:, None] * h
            frm_db = 10.0 * np.log10(np.mean(sub[idx].astype(np.float64) ** 2, axis=1) + 1e-12)
            if float(np.percentile(frm_db, 95)) < -48.0:
                local_stats["silent"] += 1
                continue
            ok, _, b8_16, b12_16 = _check_fullband_16k(sub, SR)
            if not ok:
                local_stats["bandlimit_16k"] += 1
                continue
            mx = float(np.max(np.abs(sub)))
            if mx > 0.995:
                sub = (sub * (0.99 / mx)).astype(np.float32)
            buf = io.BytesIO()
            sf.write(buf, sub, SR, format="FLAC", subtype="PCM_16")
            local_stats["kept"] += 1
            out.append((buf.getvalue(), int(len(sub)), b8_16, b12_16))
    return out, local_stats


class _AtomicShardWriter:
    def __init__(self, prefix: str, shards_dir: Path) -> None:
        self.prefix = prefix
        self.shards_dir = shards_dir
        self.shards_dir.mkdir(parents=True, exist_ok=True)
        self.idx = 0
        self.offset = 0
        self.fd = None
        self.tmp_pairs: list[tuple[Path, Path]] = []
        self._open_next()

    def _open_next(self) -> None:
        if self.fd is not None:
            self.fd.close()
        self.shard_name = f"{self.prefix}_{self.idx:02d}.bin"
        dst = self.shards_dir / self.shard_name
        tmp = self.shards_dir / f"{self.shard_name}.tmp"
        self.fd = open(tmp, "wb")
        self.offset = 0
        self.tmp_pairs.append((tmp, dst))

    def write(self, flac_bytes: bytes) -> tuple[str, int, int]:
        if self.offset > 0 and self.offset + len(flac_bytes) > SHARD_MAX_BYTES:
            self.idx += 1
            self._open_next()
        self.fd.write(flac_bytes)
        off = self.offset
        nb = len(flac_bytes)
        self.offset += nb
        return self.shard_name, off, nb

    def finalize(self) -> None:
        if self.fd is not None:
            self.fd.close()
            self.fd = None
        for tmp_p, dst_p in self.tmp_pairs:
            if tmp_p.is_file():
                if tmp_p.stat().st_size == 0:
                    tmp_p.unlink(missing_ok=True)
                else:
                    os.replace(tmp_p, dst_p)


def cmd_ingest_balalaika(args: argparse.Namespace) -> None:
    from huggingface_hub import hf_hub_download

    out_dir = Path(args.out_dir)
    shards_dir = out_dir / "shards"
    meta_dir = out_dir / "meta"
    done_dir = meta_dir / "balalaika_done"
    tar_meta_dir = meta_dir / "balalaika_tars"
    dl_dir = Path(args.dl_dir) if getattr(args, "dl_dir", None) else (out_dir / "tmp_hf_balalaika")
    for d in (shards_dir, done_dir, tar_meta_dir, dl_dir):
        d.mkdir(parents=True, exist_ok=True)

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None

    def _download(repo_path: str) -> Path:
        for attempt in range(4):
            try:
                return Path(
                    hf_hub_download(
                        repo_id=args.repo_id,
                        filename=repo_path,
                        repo_type="dataset",
                        token=token,
                        local_dir=str(dl_dir),
                    )
                )
            except Exception as exc:
                if attempt + 1 >= 4:
                    raise
                print(f"[ingest] retry {attempt + 1} for {repo_path}: {type(exc).__name__}: {exc}", flush=True)
                time.sleep(2 ** (attempt + 1))
        raise RuntimeError(f"Failed downloading {repo_path}")

    seg_path = _download("metadata/segments.jsonl")
    seg_meta: dict[str, dict] = {}
    with open(seg_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            spk = str(obj.get("speaker_id") or "")
            if not spk:
                continue
            ch = spk.split("/", 1)[0]
            rec = {"diar_spk": spk, "channel": ch, "split": str(obj.get("split", ""))}
            for k in (obj.get("key"), obj.get("id")):
                if k:
                    seg_meta[str(k)] = rec
    print(f"[ingest] Loaded {len(seg_meta)} segment metadata keys from segments.jsonl", flush=True)

    tar_specs: list[tuple[int, str, str, str]] = []
    if args.max_train_tars > 23:
        raise ValueError(f"max_train_tars must be <= 23 to avoid slot collisions, got {args.max_train_tars}")
    for i in range(args.max_train_tars):
        tar_specs.append((i, f"data/train/train-{i:05d}.tar", f"tr{i:03d}", "train"))
    if args.include_test:
        tar_specs.append((23, "data/test/test-00000.tar", "te000", "train"))
        tar_specs.append((24, "data/test/test-00001.tar", "te001", "train"))
    if args.include_val:
        tar_specs.append((25, "data/validation/validation-00000.tar", "val000", "val_unseen"))
        tar_specs.append((26, "data/validation/validation-00001.tar", "val001", "val_unseen"))

    agg_stats: Counter = Counter()
    for slot, repo_path, tag, split_hint in tar_specs:
        done_flag = done_dir / f"{tag}.done"
        tar_jsonl = tar_meta_dir / f"{tag}.jsonl"
        if done_flag.is_file() and tar_jsonl.is_file():
            print(f"[ingest] SKIP {tag} (already done)", flush=True)
            continue

        t0 = time.time()
        tar_path = _download(repo_path)
        t_dl = time.time() - t0
        tar_bytes = tar_path.stat().st_size if tar_path.is_file() else 0

        items: list[tuple[str, dict, bytes]] = []
        skipped_nometa = 0
        with tarfile.open(tar_path, mode="r:") as tf:
            for member in tf:
                if not member.isfile() or not member.name.lower().endswith(".flac"):
                    continue
                stem = Path(member.name).stem
                info = seg_meta.get(stem)
                if info is None:
                    skipped_nometa += 1
                    continue
                fobj = tf.extractfile(member)
                if fobj is None:
                    continue
                items.append((stem, info, fobj.read()))

        prefix = f"balalaika_ru_{tag}"
        # Remove stale shards from interrupted prior attempt for this tar tag.
        for old_p in shards_dir.glob(f"{prefix}_*"):
            old_p.unlink(missing_ok=True)
        writer = _AtomicShardWriter(prefix, shards_dir)
        rows: list[dict] = []
        tar_stats: Counter = Counter()
        if skipped_nometa:
            tar_stats["missing_meta"] += skipped_nometa
        next_cidx = BALALAIKA_CLIP_IDX_BASE + slot * BALALAIKA_TAR_STRIDE

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for (stem, info, _), (flacs, st_loc) in zip(items, pool.map(lambda it: _process_balalaika_flac(it[2]), items)):
                tar_stats.update(st_loc)
                for seg_idx, (fb, ns, b8_16, b12_16) in enumerate(flacs):
                    sn, off, nb = writer.write(fb)
                    rows.append({
                        "clip_idx": next_cidx,
                        "clip_id": f"bal_{stem}_s{seg_idx:02d}",
                        "diar_spk": info["diar_spk"],
                        "channel": info["channel"],
                        "split_hint": split_hint,
                        "group": "russian",
                        "lang": "ru",
                        "source": "balalaika_ru",
                        "shard_name": sn,
                        "offset": off,
                        "nbytes": nb,
                        "n_samples": ns,
                        "duration_s": round(ns / float(SR), 4),
                        "b8_16_db": b8_16,
                        "b12_16_db": b12_16,
                    })
                    next_cidx += 1
        if next_cidx >= BALALAIKA_CLIP_IDX_BASE + (slot + 1) * BALALAIKA_TAR_STRIDE:
            raise RuntimeError(f"clip_idx overflow in {tag}: {next_cidx}")

        writer.finalize()
        _atomic_write_jsonl(tar_jsonl, rows)
        done_flag.write_text("ok\n", encoding="utf-8")
        tar_path.unlink(missing_ok=True)
        shutil.rmtree(dl_dir / ".cache", ignore_errors=True)
        agg_stats.update(tar_stats)
        hrs = sum(r["duration_s"] for r in rows) / 3600.0
        print(
            f"[ingest] {tag} ({split_hint}) | dl={t_dl:.1f}s ({tar_bytes / 1e6:.0f}MB) | "
            f"total={time.time() - t0:.1f}s | kept={len(rows)} ({hrs:.2f}h) | stats={dict(tar_stats)}",
            flush=True,
        )

    shutil.rmtree(dl_dir, ignore_errors=True)
    all_rows: list[dict] = []
    for p in sorted(tar_meta_dir.glob("*.jsonl")):
        all_rows.extend(_read_jsonl(p))
    _atomic_write_jsonl(meta_dir / "balalaika_raw.jsonl", all_rows)
    tr_h = sum(r["duration_s"] for r in all_rows if r["split_hint"] == "train") / 3600.0
    vu_h = sum(r["duration_s"] for r in all_rows if r["split_hint"] == "val_unseen") / 3600.0
    print(
        f"[ingest] DONE | clips={len(all_rows)} | train={tr_h:.2f}h | val_unseen={vu_h:.2f}h | stats={dict(agg_stats)}",
        flush=True,
    )


def _decode_clip_44(shards_dir: Path, row: dict) -> np.ndarray:
    with open(shards_dir / row["shard_name"], "rb") as f:
        f.seek(int(row["offset"]))
        raw = f.read(int(row["nbytes"]))
    wav, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != SR:
        wav = soxr.resample(wav, sr, SR, quality="HQ").astype(np.float32)
    return wav


def _cluster_centroids(
    entries: list[tuple[str, str, float, np.ndarray]],
    *,
    same_ch_thr: float = 0.76,
    cross_ch_thr: float = 0.82,
) -> tuple[dict[str, int], dict[int, np.ndarray]]:
    # Sort descending by duration so largest clean voices anchor clusters.
    ordered = sorted(entries, key=lambda x: -x[2])
    clusters: list[dict] = []
    mapping: dict[str, int] = {}
    for diar_spk, channel, dur_s, emb in ordered:
        best_cid = -1
        best_sim = -1.0
        for cid, cl in enumerate(clusters):
            sim = float(np.dot(emb, cl["centroid"]))
            thr = same_ch_thr if channel in cl["channels"] else cross_ch_thr
            if sim >= thr and sim > best_sim:
                best_sim = sim
                best_cid = cid
        if best_cid < 0:
            cid = len(clusters)
            clusters.append({
                "sum_emb": emb * dur_s,
                "weight": dur_s,
                "centroid": emb.copy(),
                "channels": {channel},
            })
            mapping[diar_spk] = cid
        else:
            cl = clusters[best_cid]
            cl["sum_emb"] = cl["sum_emb"] + emb * dur_s
            cl["weight"] += dur_s
            norm = float(np.linalg.norm(cl["sum_emb"])) + 1e-8
            cl["centroid"] = cl["sum_emb"] / norm
            cl["channels"].add(channel)
            mapping[diar_spk] = best_cid
    centroids = {cid: cl["centroid"] for cid, cl in enumerate(clusters)}
    return mapping, centroids


def cmd_cluster_balalaika(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    shards_dir = out_dir / "shards"
    meta_dir = out_dir / "meta"
    raw_rows = _read_jsonl(meta_dir / "balalaika_raw.jsonl")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    embed = load_ecapa(Path(args.assets_dir), device)

    by_key: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in raw_rows:
        by_key[(r["split_hint"], r["diar_spk"])].append(r)

    print(f"[cluster] Extracting ECAPA centroids for {len(by_key)} (split, diar_spk) groups on {device}", flush=True)
    tr_entries: list[tuple[str, str, float, np.ndarray]] = []
    vu_entries: list[tuple[str, str, float, np.ndarray]] = []
    diar_embs: dict[tuple[str, str], np.ndarray] = {}

    for idx, ((sp_hint, diar_spk), grp) in enumerate(sorted(by_key.items())):
        tot_dur = sum(float(r["duration_s"]) for r in grp)
        cands = [r for r in grp if float(r["duration_s"]) >= 2.5]
        if not cands:
            cands = grp
        cands = sorted(cands, key=lambda r: (-float(r.get("b12_16_db", -99.0)), abs(float(r["duration_s"]) - 6.0)))[:5]
        vecs = []
        for r in cands:
            wav = _decode_clip_44(shards_dir, r)
            v = embed(wav)
            if np.isfinite(v).all() and np.linalg.norm(v) > 0.1:
                vecs.append(v)
        if not vecs:
            continue
        mean_v = np.mean(np.stack(vecs, axis=0), axis=0)
        mean_v = mean_v / (np.linalg.norm(mean_v) + 1e-8)
        diar_embs[(sp_hint, diar_spk)] = mean_v
        channel = grp[0]["channel"]
        if sp_hint == "train":
            tr_entries.append((diar_spk, channel, tot_dur, mean_v))
        else:
            vu_entries.append((diar_spk, channel, tot_dur, mean_v))
        if (idx + 1) % 50 == 0 or idx + 1 == len(by_key):
            print(f"[cluster] embedded {idx + 1}/{len(by_key)} diar_spks", flush=True)

    tr_map, tr_centroids = _cluster_centroids(tr_entries, same_ch_thr=args.same_ch_thr, cross_ch_thr=args.cross_ch_thr)
    vu_map, vu_centroids = _cluster_centroids(vu_entries, same_ch_thr=args.same_ch_thr, cross_ch_thr=args.cross_ch_thr)

    tr_by_cid: dict[int, list[dict]] = defaultdict(list)
    for r in raw_rows:
        if r["split_hint"] == "train" and r["diar_spk"] in tr_map:
            tr_by_cid[tr_map[r["diar_spk"]]].append(r)

    kept_rows: list[dict] = []
    kept_tr_centroids: dict[int, np.ndarray] = {}
    dropped_short_spks = 0
    for cid, rows in sorted(tr_by_cid.items()):
        tot_s = sum(float(r["duration_s"]) for r in rows)
        if tot_s < args.min_spk_sec:
            dropped_short_spks += 1
            continue
        spk_name = f"balalaika_ru_c{cid:03d}"
        kept_tr_centroids[cid] = tr_centroids[cid]
        # Prefer highest b12_16_db clips, deterministic tie-break by clip_id.
        ordered = sorted(rows, key=lambda r: (-float(r.get("b12_16_db", -99.0)), r["clip_id"]))
        n_val = 4 if len(ordered) >= 10 else (2 if len(ordered) >= 6 else 0)
        val_picks: list[dict] = []
        train_pool: list[dict] = []
        for r in ordered:
            if len(val_picks) < n_val and float(r["duration_s"]) >= 3.5:
                val_picks.append(r)
            else:
                train_pool.append(r)
        if len(val_picks) < n_val:
            extra = train_pool[: n_val - len(val_picks)]
            val_picks.extend(extra)
            train_pool = train_pool[len(extra) :]

        for r in val_picks:
            rr = dict(r)
            rr["speaker"] = spk_name
            rr["split"] = "val_seen"
            kept_rows.append(rr)

        acc_s = 0.0
        for r in train_pool:
            dur = float(r["duration_s"])
            if acc_s > 0.0 and acc_s + dur > args.max_spk_sec:
                continue
            rr = dict(r)
            rr["speaker"] = spk_name
            rr["split"] = "train"
            kept_rows.append(rr)
            acc_s += dur

    # Check unseen speakers against ALL kept train speaker centroids (strict < 0.72 cosine).
    tr_mat = np.stack(list(kept_tr_centroids.values()), axis=0) if kept_tr_centroids else np.zeros((0, 192), dtype=np.float32)
    vu_by_uid: dict[int, list[dict]] = defaultdict(list)
    for r in raw_rows:
        if r["split_hint"] == "val_unseen" and r["diar_spk"] in vu_map:
            vu_by_uid[vu_map[r["diar_spk"]]].append(r)

    dropped_leak_unseen = 0
    kept_unseen_spks: list[str] = []
    max_unseen_cos = 0.0
    for uid, rows in sorted(vu_by_uid.items()):
        c_sim = float(np.max(tr_mat @ vu_centroids[uid])) if len(tr_mat) else -1.0
        sub_sims = [
            float(np.max(tr_mat @ diar_embs[("val_unseen", dsp)]))
            for dsp in {r["diar_spk"] for r in rows}
            if ("val_unseen", dsp) in diar_embs and len(tr_mat)
        ]
        worst_sim = max([c_sim] + sub_sims)
        if worst_sim >= args.unseen_leak_thr:
            dropped_leak_unseen += 1
            continue
        tot_s = sum(float(r["duration_s"]) for r in rows)
        if tot_s < 30.0:
            continue
        max_unseen_cos = max(max_unseen_cos, worst_sim)
        spk_name = f"balalaika_ru_u{uid:03d}"
        kept_unseen_spks.append(spk_name)
        for r in rows:
            rr = dict(r)
            rr["speaker"] = spk_name
            rr["split"] = "val_unseen"
            kept_rows.append(rr)

    tr_spks = sorted({r["speaker"] for r in kept_rows if r["split"] == "train"})
    tr_h = sum(float(r["duration_s"]) for r in kept_rows if r["split"] == "train") / 3600.0
    vs_h = sum(float(r["duration_s"]) for r in kept_rows if r["split"] == "val_seen") / 3600.0
    vu_h = sum(float(r["duration_s"]) for r in kept_rows if r["split"] == "val_unseen") / 3600.0

    report = {
        "raw_clips": len(raw_rows),
        "raw_train_diar_spks": len(tr_entries),
        "clustered_train_spks_all": len(tr_centroids),
        "dropped_short_train_spks": dropped_short_spks,
        "kept_train_spks": len(tr_spks),
        "kept_train_hours": round(tr_h, 2),
        "kept_val_seen_hours": round(vs_h, 2),
        "kept_unseen_spks": len(kept_unseen_spks),
        "kept_unseen_hours": round(vu_h, 2),
        "dropped_leaking_unseen_spks": dropped_leak_unseen,
        "max_unseen_train_cos": round(max_unseen_cos, 4),
        "same_ch_thr": args.same_ch_thr,
        "cross_ch_thr": args.cross_ch_thr,
        "unseen_leak_thr": args.unseen_leak_thr,
        "min_spk_sec": args.min_spk_sec,
        "max_spk_sec": args.max_spk_sec,
        "kept_clips": len(kept_rows),
    }
    _atomic_write_jsonl(meta_dir / "balalaika_clustered.jsonl", kept_rows)
    _atomic_write_json(meta_dir / "balalaika_cluster_report.json", report)
    print(f"[cluster] DONE | {json.dumps(report)}", flush=True)


def cmd_prosody_balalaika(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    shards_dir = out_dir / "shards"
    pros_dir = out_dir / "prosody"
    pros_dir.mkdir(parents=True, exist_ok=True)
    rows = _read_jsonl(out_dir / "meta" / "balalaika_clustered.jsonl")

    by_shard: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_shard[r["shard_name"]].append(r)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rmvpe = None
    total_done = 0
    total_skip = 0

    for sn, srows in sorted(by_shard.items()):
        stem = sn[:-4]
        pros_p = pros_dir / f"{stem}.pt"
        expected_ids = [int(r["clip_idx"]) for r in srows]
        if pros_p.is_file() and pros_p.stat().st_size > 0:
            try:
                existing = torch.load(str(pros_p), map_location="cpu", weights_only=False)
                if isinstance(existing, dict) and all(cid in existing for cid in expected_ids):
                    total_skip += 1
                    continue
            except Exception:
                pass

        if rmvpe is None:
            rmvpe = RMVPEExtractor(Path(args.assets_dir) / "rmvpe" / "rmvpe.pt").to(device)

        t0 = time.time()
        shard_p = shards_dir / sn

        def _decode_16k(row: dict) -> tuple[int, np.ndarray]:
            with open(shard_p, "rb") as fd:
                fd.seek(int(row["offset"]))
                raw = fd.read(int(row["nbytes"]))
            wav44, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
            if wav44.ndim > 1:
                wav44 = wav44.mean(axis=1)
            return int(row["clip_idx"]), soxr.resample(wav44, sr, 16_000, quality="HQ").astype(np.float32)

        out: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        with ThreadPoolExecutor(max_workers=4) as pool:
            for cid, w16 in pool.map(_decode_16k, srows):
                with torch.inference_mode():
                    f0, prob = rmvpe(torch.from_numpy(w16).to(device))
                out[cid] = (
                    f0.detach().cpu().numpy().astype(np.float16),
                    np.clip(np.round(prob.detach().cpu().numpy() * 255.0), 0, 255).astype(np.uint8),
                )
        tmp_p = pros_p.with_name(pros_p.name + ".tmp")
        torch.save(out, str(tmp_p))
        os.replace(tmp_p, pros_p)
        total_done += 1
        print(f"[prosody] {stem}: {len(out)} clips in {time.time() - t0:.1f}s", flush=True)

    print(f"[prosody] DONE | extracted={total_done} shards | skipped={total_skip} shards", flush=True)


def _cap_speaker_train(rows: list[dict], speaker: str, max_sec: float, rng: random.Random) -> tuple[list[dict], int]:
    keep: list[dict] = []
    cand_idxs: list[int] = []
    for i, r in enumerate(rows):
        if r["speaker"] == speaker and r["split"] == "train":
            cand_idxs.append(i)
    if not cand_idxs:
        return rows, 0
    total = sum(float(rows[i]["duration_s"]) for i in cand_idxs)
    if total <= max_sec:
        return rows, 0
    shuffled = list(cand_idxs)
    rng.shuffle(shuffled)
    chosen: set[int] = set()
    acc = 0.0
    for i in shuffled:
        dur = float(rows[i]["duration_s"])
        if acc > 0.0 and acc + dur > max_sec:
            continue
        chosen.add(i)
        acc += dur
    dropped = 0
    cand_set = set(cand_idxs)
    for i, r in enumerate(rows):
        if i in cand_set and i not in chosen:
            dropped += 1
            continue
        keep.append(r)
    return keep, dropped


def _sampler_group_mass(rows: list[dict], group_weights: dict[str, float]) -> dict[str, float]:
    sampler = HierarchicalGroupSampler(rows, group_weights=group_weights, power=0.35, num_samples=1000, seed=1337)
    mass: dict[str, float] = {}
    for r, p in zip(rows, sampler.probs):
        g = str(r["group"])
        mass[g] = mass.get(g, 0.0) + float(p)
    return {k: round(v, 4) for k, v in sorted(mass.items(), key=lambda kv: -kv[1])}


def _parse_group_weights(raw: str | None) -> dict[str, float]:
    if not raw or not raw.strip():
        return dict(TARGET_GROUP_WEIGHTS)
    parsed: dict[str, float] = {}
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"Invalid group weight entry {part!r}; expected group=weight")
        k, v = part.split("=", 1)
        k = k.strip()
        w = float(v.strip())
        if not k or w < 0.0:
            raise ValueError(f"Invalid group weight {k}={w}")
        parsed[k] = w
    if not parsed:
        raise ValueError("Empty --group-weights")
    return parsed


def cmd_assemble(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    meta_dir = out_dir / "meta"
    shards_dir = out_dir / "shards"
    pros_dir = out_dir / "prosody"
    dataset_name = str(args.dataset_name)
    target_weights = _parse_group_weights(args.group_weights)

    modal_rows = _read_jsonl(meta_dir / "modal_curated.jsonl")
    bal_rows = _read_jsonl(meta_dir / "balalaika_clustered.jsonl") if (meta_dir / "balalaika_clustered.jsonl").is_file() else []

    merged: list[dict] = []
    seen_clip_idx: set[int] = set()
    for r in modal_rows + bal_rows:
        cid = int(r["clip_idx"])
        if cid in seen_clip_idx:
            raise ValueError(f"Duplicate clip_idx {cid}")
        seen_clip_idx.add(cid)
        row = {
            "clip_idx": cid,
            "clip_id": str(r["clip_id"]),
            "speaker": str(r["speaker"]),
            "orig_sid": int(r.get("orig_sid", r.get("sid", -1))),
            "split": str(r["split"]),
            "group": str(r["group"]),
            "lang": str(r["lang"]),
            "source": str(r["source"]),
            "shard_name": str(r["shard_name"]),
            "offset": int(r["offset"]),
            "nbytes": int(r["nbytes"]),
            "n_samples": int(r["n_samples"]),
            "duration_s": float(r["duration_s"]),
        }
        if row["split"] not in ("train", "val_seen", "val_unseen"):
            raise ValueError(f"Unknown split {row['split']}")
        if row["speaker"] in ("exp_ex01", "exp_ex02", "exp_ex03", "exp_ex04"):
            row["group"] = "expressive"
        if row["source"] == "lada":
            row["group"] = "russian"
        if row["source"] in ("hsvc_hifitts", "hsvc_openslr_es"):
            row["group"] = "speech_multi"
        merged.append(row)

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

    hifitts_spks = sorted({r["speaker"] for r in merged if r["source"] == "hsvc_hifitts" and r["split"] == "train"})
    for spk in hifitts_spks:
        merged, drp = _cap_speaker_train(merged, spk, float(args.hifitts_max_spk_sec), rng)
        if drp:
            dropped_caps[spk] = drp

    # Promote any seen speaker missing from train split so every sid has >=1 train clip.
    train_spks_present = {r["speaker"] for r in merged if r["split"] == "train"}
    val_seen_only = {r["speaker"] for r in merged if r["split"] == "val_seen"} - train_spks_present
    if val_seen_only:
        for r in merged:
            if r["speaker"] in val_seen_only and r["split"] == "val_seen":
                r["split"] = "train"

    seen_speakers = sorted({r["speaker"] for r in merged if r["split"] in ("train", "val_seen")})
    unseen_speakers = sorted({r["speaker"] for r in merged if r["split"] == "val_unseen"})
    overlap = set(seen_speakers) & set(unseen_speakers)
    if overlap:
        raise ValueError(f"Speaker overlap between train/val_seen and val_unseen: {sorted(overlap)}")

    spk_to_local = {spk: idx for idx, spk in enumerate(seen_speakers)}
    for r in merged:
        r["local_sid"] = spk_to_local[r["speaker"]] if r["split"] in ("train", "val_seen") else -1

    # Structural integrity check over ALL referenced shards and prosody files.
    by_shard: dict[str, list[dict]] = defaultdict(list)
    for r in merged:
        sn = r["shard_name"]
        if Path(sn).name != sn or not sn.endswith(".bin"):
            raise ValueError(f"Invalid shard name {sn}")
        by_shard[sn].append(r)

    print(f"[assemble] Verifying {len(by_shard)} shards and prosody caches...", flush=True)
    for sn, srows in sorted(by_shard.items()):
        sp = shards_dir / sn
        if not sp.is_file():
            raise FileNotFoundError(f"Missing shard: {sp}")
        sz = sp.stat().st_size
        max_end = max(r["offset"] + r["nbytes"] for r in srows)
        min_off = min(r["offset"] for r in srows)
        min_nb = min(r["nbytes"] for r in srows)
        if min_off < 0 or min_nb <= 0 or max_end > sz:
            raise ValueError(f"Invalid byte range in {sn}: min_off={min_off} min_nb={min_nb} max_end={max_end} size={sz}")
        pp = pros_dir / Path(sn).with_suffix(".pt").name
        if not pp.is_file() or pp.stat().st_size == 0:
            raise FileNotFoundError(f"Missing or empty prosody: {pp}")
        pdata = torch.load(str(pp), map_location="cpu", weights_only=False)
        missing = [r["clip_idx"] for r in srows if r["clip_idx"] not in pdata]
        if missing:
            raise KeyError(f"Missing {len(missing)} prosody keys in {pp.name} (first={missing[0]})")

    audio_cfg = AudioConfig()
    # Stratified 30-clip smoke decode across Modal 44k, Modal v3, and Balalaika.
    b_44k = [r for r in merged if r["split"] == "train" and not r["shard_name"].startswith(("v3_", "balalaika_"))]
    b_v3 = [r for r in merged if r["split"] == "train" and r["shard_name"].startswith("v3_")]
    b_bal = [r for r in merged if r["split"] == "train" and r["shard_name"].startswith("balalaika_")]
    smoke_rows: list[dict] = []
    for bucket, take in ((b_44k, 10), (b_v3, 10), (b_bal, 10)):
        if bucket:
            smoke_rows.extend(rng.sample(bucket, min(take, len(bucket))))
    smoke_ds = PilotShardDataset(out_dir, split="train", cfg=audio_cfg, metadata={"num_speakers": len(seen_speakers), "clips": smoke_rows})
    for i in range(len(smoke_ds)):
        item = smoke_ds[i]
        assert item["wav_44"].ndim == 1 and len(item["wav_44"]) == audio_cfg.crop_samples
        assert torch.isfinite(item["wav_44"]).all() and torch.isfinite(item["f0_100"]).all()
        assert float(item["wav_44"].abs().max()) > 0.0

    # Verify TransferCheck clip selection succeeds on val_seen.
    val_seen_meta = {"num_speakers": len(seen_speakers), "clips": [r for r in merged if r["split"] == "val_seen"]}
    val_seen_ds = PilotShardDataset(out_dir, split="val_seen", cfg=audio_cfg, metadata=val_seen_meta)
    xfer_items = select_transfer_clips(val_seen_ds)
    assert len(xfer_items) == 24

    split_counts: Counter = Counter()
    group_counts: Counter = Counter()
    train_group_s: defaultdict[str, float] = defaultdict(float)
    train_group_spks: defaultdict[str, set[str]] = defaultdict(set)
    by_source: defaultdict[str, dict] = defaultdict(lambda: {"clips": 0, "train_s": 0.0, "total_s": 0.0, "spks": set(), "unseen": set()})
    train_rows: list[dict] = []
    for r in merged:
        split_counts[r["split"]] += 1
        group_counts[r["group"]] += 1
        bs = by_source[r["source"]]
        bs["clips"] += 1
        bs["total_s"] += r["duration_s"]
        if r["split"] == "train":
            train_rows.append(r)
            train_group_s[r["group"]] += r["duration_s"]
            train_group_spks[r["group"]].add(r["speaker"])
            bs["train_s"] += r["duration_s"]
            bs["spks"].add(r["speaker"])
        elif r["split"] == "val_unseen":
            bs["unseen"].add(r["speaker"])

    total_hours = round(sum(r["duration_s"] for r in merged) / 3600.0, 2)
    payload = {
        "full": True,
        "dataset": dataset_name,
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
        "dataset": dataset_name,
        "total_clips": len(merged),
        "total_hours": total_hours,
        "train_hours": round(sum(train_group_s.values()) / 3600.0, 2),
        "train_speakers": len(seen_speakers),
        "num_unseen_speakers": len(unseen_speakers),
        "unseen_speakers": unseen_speakers,
        "splits": dict(split_counts),
        "num_shards": len(by_shard),
        "dropped_by_cap": dropped_caps,
        "train_by_group": {
            g: {
                "hours": round(train_group_s[g] / 3600.0, 2),
                "speakers": len(train_group_spks[g]),
            }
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
        "sampler_effective_default": _sampler_group_mass(train_rows, DEFAULT_GROUP_WEIGHTS),
        "sampler_effective_target": _sampler_group_mass(train_rows, target_weights),
        "smoke_test_passed_clips": len(smoke_rows),
        "transfer_check_clips": len(xfer_items),
    }
    _atomic_write_json(out_dir / f"{dataset_name}_report.json", report)
    print(f"[assemble] DONE | {json.dumps(report, ensure_ascii=False, indent=2)}", flush=True)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    pi = sub.add_parser("ingest-balalaika")
    pi.add_argument("--out-dir", type=Path, required=True)
    pi.add_argument("--dl-dir", type=Path, default=None, help="Optional fast local scratch dir for tar downloads (e.g. /content/tmp_bal)")
    pi.add_argument("--repo-id", type=str, default="lab260/Balalaika-longform")
    pi.add_argument("--workers", type=int, default=8)
    pi.add_argument("--max-train-tars", type=int, default=23)
    pi.add_argument("--include-val", action=argparse.BooleanOptionalAction, default=True)
    pi.add_argument("--include-test", action=argparse.BooleanOptionalAction, default=False)
    pi.set_defaults(func=cmd_ingest_balalaika)

    pc = sub.add_parser("cluster-balalaika")
    pc.add_argument("--out-dir", type=Path, required=True)
    pc.add_argument("--assets-dir", type=Path, required=True)
    pc.add_argument("--same-ch-thr", type=float, default=0.76)
    pc.add_argument("--cross-ch-thr", type=float, default=0.82)
    pc.add_argument("--unseen-leak-thr", type=float, default=0.72)
    pc.add_argument("--min-spk-sec", type=float, default=120.0)
    pc.add_argument("--max-spk-sec", type=float, default=9000.0)
    pc.set_defaults(func=cmd_cluster_balalaika)

    pp = sub.add_parser("prosody-balalaika")
    pp.add_argument("--out-dir", type=Path, required=True)
    pp.add_argument("--assets-dir", type=Path, required=True)
    pp.set_defaults(func=cmd_prosody_balalaika)

    pa = sub.add_parser("assemble")
    pa.add_argument("--out-dir", type=Path, required=True)
    pa.add_argument("--dataset-name", type=str, default="dataset_balanced_v4")
    pa.add_argument("--ruslan-max-sec", type=float, default=36_000.0)
    pa.add_argument("--expresso-max-spk-sec", type=float, default=14_400.0)
    pa.add_argument("--hifitts-max-spk-sec", type=float, default=18_000.0)
    pa.add_argument("--group-weights", type=str, default="singing=0.36,singing_extreme=0.04,expressive=0.22,russian=0.22,speech_multi=0.16")
    pa.set_defaults(func=cmd_assemble)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
