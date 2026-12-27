"""Modal H100 entrypoint for NVC v3 full 789h pretraining on volume `rvc-cfm-pretrain`."""

from __future__ import annotations

import json
import os
import shutil
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal

app = modal.App("nvc3-pretrain-789h")
vol = modal.Volume.from_name("rvc-cfm-pretrain")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libsndfile1")
    .pip_install("torch==2.7.1", "torchaudio==2.7.1", extra_index_url="https://download.pytorch.org/whl/cu128")
    .pip_install(
        "transformers==4.49.0",
        "speechbrain==1.0.3",
        "librosa==0.10.2.post1",
        "soundfile==0.14.0",
        "soxr==1.1.0",
        "numpy==1.26.4",
        "scipy==1.17.1",
        "scikit-learn==1.9.1",
        "pyarrow==19.0.1",
        "huggingface_hub==0.36.2",
        "praat-parselmouth==0.4.7",
    )
    .run_commands("python -c 'import torch, torchaudio, transformers, speechbrain, librosa, soundfile, soxr, numpy, scipy, pyarrow.parquet, parselmouth'")
    .env({
        "HF_HUB_OFFLINE": "1",
        "PYTHONPATH": "/root",
        "PYTHONUNBUFFERED": "1",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "SOXR_NUM_THREADS": "1",
    })
    .add_local_dir(
        "/home/kanoyo/Проекты/gem-rvc-rs/nvc2",
        remote_path="/root/nvc2",
        ignore=["__pycache__", "*.pyc", ".pytest_cache"],
    )
)


def _copy_if_needed(src: Path, dst: Path) -> int:
    sz = src.stat().st_size
    if dst.is_file() and not dst.is_symlink() and dst.stat().st_size == sz:
        return 0
    if dst.is_symlink():
        dst.unlink()
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)
    return sz


def _stage_dataset(source_roots: list[Path], index_path: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage("/tmp").free / (1024 ** 3)
    collected: dict[str, list[tuple[Path, Path]]] = {"shards": [], "prosody": []}
    for sub in ("shards", "prosody"):
        dst_sub = out_dir / sub
        if dst_sub.is_symlink():
            dst_sub.unlink()
        dst_sub.mkdir(parents=True, exist_ok=True)
        seen_names: dict[str, Path] = {}
        for root in source_roots:
            src_sub = root / sub
            if not src_sub.is_dir():
                raise FileNotFoundError(f"Missing dataset subdir: {src_sub}")
            for p in sorted(src_sub.iterdir()):
                if not p.is_file():
                    continue
                if p.name in seen_names:
                    raise ValueError(f"Duplicate {sub} filename {p.name} across {seen_names[p.name]} and {p}")
                seen_names[p.name] = p
                collected[sub].append((p, dst_sub / p.name))

    total_files = sum(len(v) for v in collected.values())
    total_gb = sum(src.stat().st_size for pairs in collected.values() for src, _ in pairs) / (1024 ** 3)
    print(
        f"Staging dataset ({len(source_roots)} roots, {total_files} files, {total_gb:.2f} GiB) -> {out_dir} "
        f"(/tmp free: {free_gb:.1f} GiB)",
        flush=True,
    )
    if free_gb >= 140.0:
        t0 = time.time()
        jobs = collected["shards"] + collected["prosody"]
        _copy_if_needed(index_path, out_dir / "index.parquet")
        with ThreadPoolExecutor(max_workers=16) as pool:
            copied = sum(pool.map(lambda pair: _copy_if_needed(*pair), jobs))
        dt = max(time.time() - t0, 1e-6)
        print(f"Staged {len(jobs)} files ({copied / (1024 ** 3):.2f} GiB copied) in {dt:.1f}s ({copied / (1024 ** 2) / dt:.1f} MiB/s)", flush=True)
    else:
        print("Low /tmp disk space (<140 GiB); symlinking shard/prosody files individually from volume.", flush=True)
        for pairs in collected.values():
            for src, dst in pairs:
                target = src.resolve()
                if dst.is_symlink() and dst.resolve() == target:
                    continue
                if dst.is_symlink() or dst.exists():
                    dst.unlink()
                dst.symlink_to(target)
        _copy_if_needed(index_path, out_dir / "index.parquet")


def _build_full_index(dataset_root: Path, out_dir: Path) -> dict:
    import pyarrow.parquet as pq

    index_pq = out_dir / "index.parquet"
    if not index_pq.is_file():
        index_pq = dataset_root / "index.parquet"
    tbl = pq.read_table(index_pq)
    cols = tbl.to_pydict()

    train_spk_orig = {
        int(cols["sid"][i])
        for i in range(tbl.num_rows)
        if cols["split"][i] == "train"
    }
    orig_to_local = {orig: idx for idx, orig in enumerate(sorted(train_spk_orig))}
    speaker_ids = [""] * len(orig_to_local)
    split_counts: Counter[str] = Counter()
    group_counts: Counter[str] = Counter()
    seen_speakers: set[str] = set()
    unseen_speakers: set[str] = set()
    shard_ends: dict[str, int] = {}
    rows = []

    for i in range(tbl.num_rows):
        sn = cols["shard_name"][i]
        split = cols["split"][i]
        orig_sid = int(cols["sid"][i])
        if split not in ("train", "val_seen", "val_unseen"):
            raise ValueError(f"Unknown split {split}")
        if Path(sn).name != sn or not sn.endswith(".bin"):
            raise ValueError(f"Invalid shard name {sn}")
        offset = int(cols["offset"][i])
        nbytes = int(cols["nbytes"][i])
        if offset < 0 or nbytes <= 0:
            raise ValueError(f"Invalid FLAC range in {sn}")
        shard_ends[sn] = max(shard_ends.get(sn, 0), offset + nbytes)

        if split in ("train", "val_seen"):
            if orig_sid not in orig_to_local:
                raise ValueError(f"Unknown training speaker {orig_sid} in {split}")
            local_sid = orig_to_local[orig_sid]
            spk_name = cols["speaker"][i]
            if speaker_ids[local_sid] and speaker_ids[local_sid] != spk_name:
                raise ValueError(f"Conflicting names for speaker {orig_sid}")
            speaker_ids[local_sid] = spk_name
            seen_speakers.add(spk_name)
        else:
            local_sid = -1
            unseen_speakers.add(cols["speaker"][i])

        split_counts[split] += 1
        group_counts[cols["group"][i]] += 1
        rows.append(
            {
                "clip_idx": int(cols["clip_idx"][i]),
                "clip_id": cols["clip_id"][i],
                "speaker": cols["speaker"][i],
                "orig_sid": orig_sid,
                "local_sid": local_sid,
                "split": split,
                "group": cols["group"][i],
                "lang": cols["lang"][i],
                "source": cols["source"][i],
                "shard_name": sn,
                "offset": offset,
                "nbytes": nbytes,
                "n_samples": int(cols["n_samples"][i]),
                "duration_s": float(cols["duration_s"][i]),
            }
        )

    if seen_speakers & unseen_speakers or len(seen_speakers) != len(speaker_ids):
        raise ValueError("Speaker overlap or duplicate training speaker names")
    if not all(split_counts[s] for s in ("train", "val_seen", "val_unseen")):
        raise ValueError("Missing training or validation clips")

    for name, end in shard_ends.items():
        shard_path = out_dir / "shards" / name
        if not shard_path.is_file() or shard_path.stat().st_size < end:
            raise ValueError(f"Truncated or missing shard {shard_path}")
        prosody_path = out_dir / "prosody" / Path(name).with_suffix(".pt")
        if not prosody_path.is_file() or prosody_path.stat().st_size == 0:
            raise ValueError(f"Empty or missing prosody {prosody_path}")

    payload = {
        "full": True,
        "speaker_ids": speaker_ids,
        "num_speakers": len(orig_to_local),
        "orig_to_local_sid": {str(k): v for k, v in orig_to_local.items()},
        "train_speakers": sorted(seen_speakers),
        "unseen_speakers": sorted(unseen_speakers),
        "splits": dict(split_counts),
        "groups": dict(group_counts),
        "total_hours": round(sum(r["duration_s"] for r in rows) / 3600.0, 2),
        "clips": rows,
    }
    tmp = out_dir / "pilot_index.json.tmp"
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    tmp.replace(out_dir / "pilot_index.json")
    print(
        f"Indexed {len(rows)} clips | {payload['num_speakers']} train spk | splits={payload['splits']} | {payload['total_hours']}h",
        flush=True,
    )
    return payload


@app.function(
    image=image,
    gpu="H100",
    cpu=8,
    memory=32768,
    ephemeral_disk=524288,
    timeout=36000,
    volumes={"/vol": vol},
)
def run_pretrain(
    max_steps: int = 100_000,
    batch_size: int = 64,
    grad_accum: int = 1,
    lr: float = 3e-4,
    min_lr: float = 3e-5,
    warmup_steps: int = 1200,
    val_every: int = 5000,
    save_every: int = 10000,
    num_workers: int = 8,
    out_subdir: str = "runs/nvc3_v3b_789h",
    model_dim: int = 640,
    dit_layers: int = 10,
    num_heads: int = 10,
    ffn_hidden: int = 1536,
    cond_film: bool = True,
    v3: bool = True,
    auto_resume: bool = True,
    use_compile: bool = True,
    spectral_mode: str = "",
    sampler: str = "",
    dataset_only_44k: bool = False,
    init_from: str = "",
    freeze_bottleneck: bool = False,
    encoder: str = "contentvec",
    encoder_layer: int = 7,
    do_normalize: str = "auto",
    content_norm: str = "frame_ln",
    degrade_prob: float = -1.0,
    f0_drop_prob: float = 0.0,
    pitch_perturb: float = -1.0,
    pitch_perturb_prob: float = -1.0,
    stop_step: int = 0,
) -> None:
    import torch
    from nvc2.train import main as train_main

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3) if torch.cuda.is_available() else 0.0
    free_gb = shutil.disk_usage("/tmp").free / (1024 ** 3)
    print(f"Container GPU={gpu_name} ({vram_gb:.1f} GiB) | CPUs={os.cpu_count()} | /tmp free={free_gb:.1f} GiB", flush=True)

    if dataset_only_44k:
        source_roots = [Path("/vol/dataset_44k")]
        dataset_root = Path("/vol/dataset_44k")
        data_dir = Path("/tmp/v2_44k_data")
    else:
        source_roots = [Path("/vol/dataset_44k"), Path("/vol/dataset_v3")]
        dataset_root = Path("/vol/dataset_v3")
        data_dir = Path("/tmp/v3_data")
    _stage_dataset(source_roots, dataset_root / "index.parquet", data_dir)
    _build_full_index(dataset_root, data_dir)

    out_dir = Path("/vol") / out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)

    argv = [
        "--pilot-dir", str(data_dir),
        "--assets-dir", "/vol/assets",
        "--vocoder-dir", "/vol/vocoders/pc_nsf_hifigan_2025",
        "--out-dir", str(out_dir),
        "--max-steps", str(max_steps),
        "--batch-size", str(batch_size),
        "--grad-accum", str(grad_accum),
        "--lr", str(lr),
        "--min-lr", str(min_lr),
        "--warmup-steps", str(warmup_steps),
        "--val-every", str(val_every),
        "--save-every", str(save_every),
        "--num-workers", str(num_workers),
        "--model-dim", str(model_dim),
        "--dit-layers", str(dit_layers),
        "--num-heads", str(num_heads),
        "--ffn-hidden", str(ffn_hidden),
        "--encoder", encoder,
        "--encoder-layer", str(encoder_layer),
        "--do-normalize", do_normalize,
        "--content-norm", content_norm,
        "--monitor",
    ]
    if v3:
        argv.append("--v3")
    if cond_film:
        argv.append("--cond-film")
    if use_compile:
        argv.append("--compile")
    if spectral_mode:
        argv.extend(["--spectral-mode", spectral_mode])
    if sampler:
        argv.extend(["--sampler", sampler])
    if degrade_prob >= 0.0:
        argv.extend(["--degrade-prob", str(degrade_prob)])
    if f0_drop_prob > 0.0:
        argv.extend(["--f0-drop-prob", str(f0_drop_prob)])
    if pitch_perturb >= 0.0:
        argv.extend(["--pitch-perturb", str(pitch_perturb)])
    if pitch_perturb_prob >= 0.0:
        argv.extend(["--pitch-perturb-prob", str(pitch_perturb_prob)])
    if stop_step > 0:
        argv.extend(["--stop-step", str(stop_step)])
    if freeze_bottleneck:
        argv.append("--freeze-bottleneck")
    resume_ckpt = out_dir / "training.pt"
    if auto_resume and resume_ckpt.is_file():
        print(f"Auto-resuming from {resume_ckpt}", flush=True)
        argv.extend(["--resume", str(resume_ckpt)])
    elif init_from:
        init_path = Path("/vol") / init_from
        print(f"Initializing weights from {init_path}", flush=True)
        argv.extend(["--init-from", str(init_path)])

    train_main(argv, on_save=vol.commit)
    vol.commit()


@app.local_entrypoint()
def entrypoint(
    max_steps: int = 100_000,
    batch_size: int = 64,
    grad_accum: int = 1,
    lr: float = 3e-4,
    min_lr: float = 3e-5,
    warmup_steps: int = 1200,
    val_every: int = 5000,
    save_every: int = 10000,
    num_workers: int = 8,
    out_subdir: str = "runs/nvc3_v3b_789h",
    model_dim: int = 640,
    dit_layers: int = 10,
    num_heads: int = 10,
    ffn_hidden: int = 1536,
    no_cond_film: bool = False,
    no_v3: bool = False,
    no_resume: bool = False,
    no_compile: bool = False,
    spectral_mode: str = "",
    sampler: str = "",
    dataset_only_44k: bool = False,
    init_from: str = "",
    freeze_bottleneck: bool = False,
    encoder: str = "contentvec",
    encoder_layer: int = 7,
    do_normalize: str = "auto",
    content_norm: str = "frame_ln",
    degrade_prob: float = -1.0,
    f0_drop_prob: float = 0.0,
    pitch_perturb: float = -1.0,
    pitch_perturb_prob: float = -1.0,
    stop_step: int = 0,
) -> None:
    run_pretrain.remote(
        max_steps=max_steps,
        batch_size=batch_size,
        grad_accum=grad_accum,
        lr=lr,
        min_lr=min_lr,
        warmup_steps=warmup_steps,
        val_every=val_every,
        save_every=save_every,
        num_workers=num_workers,
        out_subdir=out_subdir,
        model_dim=model_dim,
        dit_layers=dit_layers,
        num_heads=num_heads,
        ffn_hidden=ffn_hidden,
        cond_film=not no_cond_film,
        v3=not no_v3,
        auto_resume=not no_resume,
        use_compile=not no_compile,
        spectral_mode=spectral_mode,
        sampler=sampler,
        dataset_only_44k=dataset_only_44k,
        init_from=init_from,
        freeze_bottleneck=freeze_bottleneck,
        encoder=encoder,
        encoder_layer=encoder_layer,
        do_normalize=do_normalize,
        content_norm=content_norm,
        degrade_prob=degrade_prob,
        f0_drop_prob=f0_drop_prob,
        pitch_perturb=pitch_perturb,
        pitch_perturb_prob=pitch_perturb_prob,
        stop_step=stop_step,
    )
