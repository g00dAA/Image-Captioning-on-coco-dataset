"""Extract frozen backbone features once for every Karpathy image (train, val, test) into a memory-mapped fp16 cache.

Optional: the main runs compute features on the fly (src.backbones), because this machine has no room for the
InceptionV3 cache (32.3 GB). With the room, a cache makes every epoch much faster (src.train --feature-cache).

    python -m src.extract_features --backbone inception_v3 --limit 1000      # timing: features/inception_v3_first1000
    python -m src.extract_features --backbone inception_v3                   # all 123,287 images, about 32 GB
    python -m src.extract_features --backbone inception_v3 --verify-only     # re-check a finished cache

inception_v3: the same torchvision InceptionV3 and preprocessing as Run A (JPEG -> 299x299 bilinear -> [-1, 1] ->
Mixed_7c, eval mode), without augmentation: 64 x 2048 per image. So Run A -> Run B changes only the pipeline.

Resumable: rows are written in order and progress.json records how many are on disk, so a stopped run continues where
it left off. At the end every row is read back and compared with the sum recorded when it was written; only then is
the 'done' marker written (src.features.FeatureStore refuses a cache without it).

Disk: the Linux disk is a file on D: (ext4.vhdx), so `df /` inside WSL overstates the room. The script checks D:'s
free space (--host-disk) and refuses to start unless the rest of the array plus --margin-gb fits.
"""
from __future__ import annotations

import argparse
import shutil
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.backbones import DESCRIPTIONS, get_backbone
from src.data import SPLITS, load_karpathy
from src.features import FEATURE_DIR
from src.utils import environment_info, read_json, write_json


def row_sums(x: np.ndarray) -> np.ndarray:
    return x.reshape(len(x), -1).astype(np.float64).sum(axis=1)


def verify(out_dir, chunk: int = 256) -> None:
    feats = np.load(out_dir / "feats.npy", mmap_mode="r")
    sums = np.load(out_dir / "row_sums.npy")
    t0 = time.time()
    for s in range(0, len(feats), chunk):
        block = np.asarray(feats[s:s + chunk])
        if not np.isfinite(block).all():
            raise RuntimeError(f"non-finite values in rows {s}..{s + len(block) - 1}")
        bad = np.flatnonzero(row_sums(block) != sums[s:s + chunk])
        if len(bad):
            raise RuntimeError(f"{len(bad)} rows differ from what was written, first: row {s + bad[0]}")
    print(f"verified {len(feats)} rows in {time.time() - t0:.0f} s", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backbone", required=True, choices=sorted(DESCRIPTIONS))
    ap.add_argument("--name", default=None, help="cache folder under features/ (default: the backbone name)")
    ap.add_argument("--limit", type=int, default=None, help="only the first N images of each split (timing and "
                    "smoke tests); default name <backbone>_first<N>")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=6)
    ap.add_argument("--host-disk", default="/mnt/d", help="the Windows drive that holds the Linux disk")
    ap.add_argument("--margin-gb", type=float, default=3.0, help="free space to leave on --host-disk")
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()

    name = args.name or (f"{args.backbone}_first{args.limit}" if args.limit else args.backbone)
    out_dir = FEATURE_DIR / name
    if args.verify_only:
        verify(out_dir)
        return
    if (out_dir / "done").exists():
        print(f"{out_dir} is already complete")
        return

    data = load_karpathy()
    images = [im for s in SPLITS for im in data[s][:args.limit]]
    del data
    device = torch.device("cuda")
    backbone = get_backbone(args.backbone, device)
    shape = (len(images), backbone.tokens, backbone.dim)
    meta = {"backbone": args.backbone, "description": backbone.description, "shape": list(shape), "dtype": "float16",
            "order": "Karpathy train (incl. restval), val, test, in dataset_coco.json order",
            "cocoids": [im.cocoid for im in images]}

    out_dir.mkdir(parents=True, exist_ok=True)
    progress_file = out_dir / "progress.json"
    if progress_file.exists():
        if read_json(out_dir / "index.json")["cocoids"] != meta["cocoids"]:
            raise RuntimeError(f"{out_dir} holds a different image list; remove it or pick another --name")
        done = read_json(progress_file)["rows_done"]
        feats = np.load(out_dir / "feats.npy", mmap_mode="r+")
        sums = np.load(out_dir / "row_sums.npy")
        print(f"resuming at row {done} of {len(images)}", flush=True)
    else:
        done = 0
        write_json(out_dir / "index.json", meta)
        feats = np.lib.format.open_memmap(out_dir / "feats.npy", mode="w+", dtype=np.float16, shape=shape)
        sums = np.zeros(len(images), dtype=np.float64)

    row_bytes = backbone.tokens * backbone.dim * 2
    need_gb = (len(images) - done) * row_bytes / 1e9
    free_gb = shutil.disk_usage(args.host_disk).free / 1e9
    print(f"{len(images) - done} images to go: {need_gb:.1f} GB to write; {args.host_disk} has {free_gb:.1f} GB "
          f"free (margin {args.margin_gb} GB)", flush=True)
    if free_gb < need_gb + args.margin_gb:
        raise SystemExit(f"not enough room on {args.host_disk}: free at least "
                         f"{need_gb + args.margin_gb - free_gb:.1f} GB more first")

    torch.backends.cudnn.benchmark = True
    rest = images[done:]
    loader = DataLoader(backbone.dataset([im.path for im in rest]), batch_size=args.batch_size,
                        num_workers=args.num_workers, pin_memory=True, shuffle=False)

    def save_progress(rows_done):
        feats.flush()
        np.save(out_dir / "row_sums.npy", sums)
        write_json(progress_file, {"rows_done": rows_done, "env": environment_info(device)})

    t0, row = time.time(), done
    with torch.no_grad():
        for b, (imgs, _) in enumerate(loader):
            x = backbone(imgs.to(device, non_blocking=True)).half().cpu().numpy()
            feats[row:row + len(x)] = x
            sums[row:row + len(x)] = row_sums(x)
            row += len(x)
            if (b + 1) % 100 == 0:
                save_progress(row)
                rate = (row - done) / (time.time() - t0)
                print(f"{row}/{len(images)} images, {rate:.0f} img/s, "
                      f"{(len(images) - row) / rate / 60:.0f} min left", flush=True)
    save_progress(row)
    seconds = time.time() - t0
    print(f"extracted {row - done} images in {seconds:.0f} s ({(row - done) / seconds:.0f} img/s)", flush=True)
    del feats
    verify(out_dir)
    write_json(out_dir / "done", {"rows": len(images), "extract_seconds_last_session": round(seconds)})


if __name__ == "__main__":
    main()
