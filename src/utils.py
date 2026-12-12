"""Seeding and run bookkeeping (config, git commit, code snapshot). Same pattern as the Brain Tumor follow-up."""
from __future__ import annotations

import datetime
import hashlib
import json
import random
import shutil
import subprocess
from pathlib import Path

import numpy as np
import torch

OUTPUT_DIR = Path("outputs")          # run records: config, logs, generated captions, metrics (small)
CHECKPOINT_DIR = Path("checkpoints")  # symlink to ~/data/coco-checkpoints (Linux side)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id: int) -> None:
    """DataLoader worker_init_fn: a distinct, reproducible seed per worker, derived from the loader's base seed."""
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def git_info() -> dict:
    def run(*cmd):
        try:
            return subprocess.run(["git", *cmd], capture_output=True, text=True, check=True).stdout.strip()
        except (subprocess.CalledProcessError, FileNotFoundError):
            return None
    status = run("status", "--porcelain")
    return {
        "commit": run("rev-parse", "HEAD"),
        "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": bool(status) if status is not None else None,
    }


def file_sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def environment_info(device: torch.device) -> dict:
    return {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "time": datetime.datetime.now().isoformat(timespec="seconds"),
    }


def snapshot_code(run_dir: Path, name: str = "code") -> None:
    """Copy src/ into run_dir/<name>, so the exact code of a run is kept even if it was not committed."""
    dst = run_dir / name
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree("src", dst / "src", ignore=shutil.ignore_patterns("__pycache__"))


def write_json(path, obj) -> None:
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
        f.write("\n")


def read_json(path):
    with open(path) as f:
        return json.load(f)
