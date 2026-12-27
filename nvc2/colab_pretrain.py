"""Google Colab + Google Drive runner for NVC v3 pretraining with local NVMe staging and atomic Drive resume."""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .train import main as train_main


def _copy_if_needed(src: Path, dst: Path) -> int:
    dst.parent.mkdir(parents=True, exist_ok=True)
    sz = src.stat().st_size
    if dst.is_file() and not dst.is_symlink() and dst.stat().st_size == sz:
        return 0
    if dst.is_symlink():
        dst.unlink()
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)
    return sz


def _dir_size_bytes(root: Path) -> int:
    total = 0
    for dirpath, _, filenames in os.walk(root):
        for fn in filenames:
            p = Path(dirpath) / fn
            if p.is_file():
                total += p.stat().st_size
    return total


def _stage_tree(
    src_dir: Path,
    dst_dir: Path,
    *,
    workers: int = 12,
    label: str = "tree",
    only_subdirs: tuple[str, ...] | None = None,
) -> Path:
    dst_dir.mkdir(parents=True, exist_ok=True)
    jobs: list[tuple[Path, Path]] = []
    if only_subdirs is not None:
        for fn in ("pilot_index.json", "dataset_balanced_v6_report.json", "index.parquet"):
            src = src_dir / fn
            if src.is_file():
                jobs.append((src, dst_dir / fn))
        for sub in only_subdirs:
            sub_p = src_dir / sub
            if not sub_p.is_dir():
                continue
            for p in sorted(sub_p.iterdir()):
                if p.is_file() and not p.name.endswith(".tmp"):
                    jobs.append((p, dst_dir / sub / p.name))
    else:
        for dirpath, _, filenames in os.walk(src_dir):
            rel_dir = Path(dirpath).relative_to(src_dir)
            for fn in filenames:
                if fn.endswith(".tmp"):
                    continue
                src = Path(dirpath) / fn
                if src.is_file():
                    jobs.append((src, dst_dir / rel_dir / fn))
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        copied = sum(pool.map(lambda pair: _copy_if_needed(*pair), jobs))
    dt = max(time.time() - t0, 1e-6)
    print(
        f"[colab] Staged {label}: {len(jobs)} files ({copied / (1024 ** 3):.2f} GiB copied) "
        f"in {dt:.1f}s ({copied / (1024 ** 2) / dt:.1f} MiB/s)",
        flush=True,
    )
    return dst_dir


def _sync_run_to_drive(local_run: Path, drive_run: Path) -> None:
    drive_run.mkdir(parents=True, exist_ok=True)
    sync_names = ["train_log.jsonl", "latest.pt", "best_pretrain.pt", "training.pt"]
    for p in sorted(local_run.glob("ckpt_*.pt")):
        sync_names.append(p.name)
    copied_total = 0
    for name in sync_names:
        src = local_run / name
        if not src.is_file():
            continue
        dst = drive_run / name
        if name == "train_log.jsonl":
            tmp = dst.with_name(dst.name + ".tmp")
            shutil.copyfile(src, tmp)
            os.replace(tmp, dst)
        else:
            copied_total += _copy_if_needed(src, dst)
    print(
        f"[colab] Synced checkpoints to Drive {drive_run} (+{copied_total / (1024 ** 2):.1f} MiB)",
        flush=True,
    )


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--drive-dataset", type=Path, required=True, help="Dataset dir on Google Drive (e.g. /content/drive/MyDrive/nvc_v3/dataset_balanced_v6)")
    p.add_argument("--drive-assets", type=Path, required=True, help="Assets dir on Google Drive (contains contentvec, ecapa, rmvpe)")
    p.add_argument("--drive-vocoder", type=Path, required=True, help="Vocoder dir on Google Drive (e.g. pc_nsf_hifigan_2025)")
    p.add_argument("--drive-run-dir", type=Path, required=True, help="Persistent run dir on Google Drive for checkpoints/logs")
    p.add_argument("--local-stage-dir", type=Path, default=Path("/content/nvc_v3_stage"))
    p.add_argument("--skip-stage", action="store_true", help="Read dataset directly from Drive without staging to local NVMe")
    p.add_argument("--stage-workers", type=int, default=12)
    p.add_argument("--auto-resume", action=argparse.BooleanOptionalAction, default=True)
    args, train_extra = p.parse_known_args(argv)
    if train_extra and train_extra[0] == "--":
        train_extra = train_extra[1:]

    stage_root = args.local_stage_dir
    stage_root.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(stage_root).free / (1024 ** 3)
    ds_gb = _dir_size_bytes(args.drive_dataset) / (1024 ** 3)
    print(f"[colab] Drive dataset={ds_gb:.2f} GiB | Local free={free_gb:.1f} GiB", flush=True)

    assets_local = _stage_tree(args.drive_assets, stage_root / "assets", workers=args.stage_workers, label="assets")
    vocoder_local = _stage_tree(args.drive_vocoder, stage_root / "vocoder", workers=args.stage_workers, label="vocoder")

    if not args.skip_stage and free_gb >= ds_gb + 20.0:
        data_local = _stage_tree(
            args.drive_dataset,
            stage_root / "dataset",
            workers=args.stage_workers,
            label="dataset_balanced_v6",
            only_subdirs=("shards", "prosody"),
        )
    else:
        print("[colab] Staging skipped or tight local disk; reading dataset directly from Drive.", flush=True)
        data_local = args.drive_dataset

    # Scope local_run per drive_run_dir.name so running multiple arms in one Colab session never mixes checkpoints!
    local_run = stage_root / "runs" / args.drive_run_dir.name
    args.drive_run_dir.mkdir(parents=True, exist_ok=True)

    # Restore previous training state and log from Google Drive if auto-resume is active.
    resume_args: list[str] = []
    drive_training_pt = args.drive_run_dir / "training.pt"
    if args.auto_resume and drive_training_pt.is_file():
        local_run.mkdir(parents=True, exist_ok=True)
        print(f"[colab] Restoring training state from {drive_training_pt}...", flush=True)
        _copy_if_needed(drive_training_pt, local_run / "training.pt")
        if (args.drive_run_dir / "train_log.jsonl").is_file():
            _copy_if_needed(args.drive_run_dir / "train_log.jsonl", local_run / "train_log.jsonl")
        resume_args = ["--resume", str(local_run / "training.pt")]
        # Strip --init-from when resuming from an existing training.pt checkpoint.
        cleaned: list[str] = []
        skip_next = False
        for tok in train_extra:
            if skip_next:
                skip_next = False
                continue
            if tok == "--init-from":
                skip_next = True
                continue
            if tok.startswith("--init-from="):
                continue
            cleaned.append(tok)
        train_extra = cleaned
    else:
        if local_run.exists():
            shutil.rmtree(local_run)
        local_run.mkdir(parents=True, exist_ok=True)

    train_argv = [
        "--pilot-dir", str(data_local),
        "--assets-dir", str(assets_local),
        "--vocoder-dir", str(vocoder_local),
        "--out-dir", str(local_run),
        *resume_args,
        *train_extra,
    ]
    print(f"[colab] Launching nvc2.train with args: {' '.join(train_argv)}", flush=True)
    try:
        train_main(train_argv, on_save=lambda: _sync_run_to_drive(local_run, args.drive_run_dir))
    finally:
        _sync_run_to_drive(local_run, args.drive_run_dir)


if __name__ == "__main__":
    main()
