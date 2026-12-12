"""Run A: the 2024 notebook's model and recipe, ported to PyTorch, with only three changes:
a fixed seed, the 70,000 captions are sampled from the Karpathy train split only (the Karpathy val/test images are
inside COCO train2017, which the notebook sampled from), and a single fit() (early stopping restores the best epoch;
the notebook called fit() three times).

Unchanged from 2024: 70,000 random captions; the vocabulary (10,000 words, length 40) fitted on the whole sample
before the split; an image-level 80/20 split of the sample for validation and early stopping on val loss; the
flip/rotation/contrast augmentation on every training step before the frozen InceptionV3; batch 32; Adam with
lr 1e-3; at most 20 epochs with patience 3.

    python -m src.train_2024 --run run_a
    python -m src.train_2024 --run timing_a --epochs 1 --max-batches 50   # timing only

Outputs: outputs/<run>/{config.json, log.csv, sample.json, train_summary.json, code/}, checkpoints/<run>/best.pt.
"""
from __future__ import annotations

import argparse
import collections
import csv
import gc
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data import DATA_DIR, Vocab, clean_caption, load_karpathy, with_start_end
from src.images import Augment2024, ImageDataset, InceptionV3Features, inception_preprocess
from src.models.keras2024 import CaptionModel2024
from src.utils import (CHECKPOINT_DIR, OUTPUT_DIR, environment_info, git_info, seed_worker, set_seed,
                       snapshot_code, write_json)

LOG_FIELDS = ["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "epoch_seconds", "peak_mem_mib"]


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="run name: outputs/<run>/, checkpoints/<run>/")
    ap.add_argument("--seed", type=int, default=42, help="seed for the caption sample, split, init and shuffling")
    ap.add_argument("--n-captions", type=int, default=70000)
    ap.add_argument("--vocab-size", type=int, default=10000)
    ap.add_argument("--max-len", type=int, default=40)
    ap.add_argument("--val-fraction", type=float, default=0.2)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--no-augment", action="store_true", help="ablation only; the 2024 recipe augments")
    ap.add_argument("--num-workers", type=int, default=6)
    ap.add_argument("--max-batches", type=int, default=None, help="stop each phase early (timing/debug only)")
    return ap.parse_args()


def sample_2024(data, n_captions: int, seed: int, val_fraction: float):
    """The notebook's cells 4, 15 and 16 with a seed: sample captions, group them by image, shuffle the images and
    split them 80/20. Returns (train pairs, val pairs, sample record); pairs are (path, raw caption)."""
    pool = [(im.cocoid, im.path, sid, cap) for im in data["train"] for sid, cap in zip(im.sentids, im.captions)]
    rng = np.random.default_rng(seed)
    picked = [pool[i] for i in rng.choice(len(pool), size=n_captions, replace=False)]
    by_image = collections.defaultdict(list)          # insertion order = order of first appearance, as in 2024
    for cocoid, path, sid, cap in picked:
        by_image[(cocoid, path)].append((sid, cap))
    keys = list(by_image)
    keys = [keys[i] for i in rng.permutation(len(keys))]
    cut = int(len(keys) * (1 - val_fraction))
    train_keys, val_keys = keys[:cut], keys[cut:]
    pairs = lambda ks: [(path, cap) for (cocoid, path) in ks for _, cap in by_image[(cocoid, path)]]
    record = {"train": {str(c): [s for s, _ in by_image[(c, p)]] for c, p in train_keys},
              "val": {str(c): [s for s, _ in by_image[(c, p)]] for c, p in val_keys}}
    return pairs(train_keys), pairs(val_keys), record


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    run_dir, ckpt_dir = OUTPUT_DIR / args.run, CHECKPOINT_DIR / args.run
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    data = load_karpathy()
    train_pairs, val_pairs, record = sample_2024(data, args.n_captions, args.seed, args.val_fraction)
    texts = [with_start_end(clean_caption(c)) for _, c in train_pairs + val_pairs]
    vocab = Vocab.build(texts, max_size=args.vocab_size)   # fitted on the whole sample, as in 2024
    encode = lambda pairs: torch.tensor([vocab.encode(with_start_end(clean_caption(c)), args.max_len)
                                         for _, c in pairs])
    train_caps, val_caps = encode(train_pairs), encode(val_pairs)
    # WSL has about 5 GB of RAM: drop the full split and freeze the remaining objects, so that the forked DataLoader
    # workers' garbage collector does not touch (and so copy) the parent's memory pages.
    del data
    gc.collect()
    gc.freeze()

    gen = torch.Generator().manual_seed(args.seed)
    loader_kw = dict(batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=True,
                     worker_init_fn=seed_worker, persistent_workers=args.num_workers > 0)
    train_loader = DataLoader(ImageDataset(DATA_DIR, [p for p, _ in train_pairs], train_caps), shuffle=True,
                              generator=gen, drop_last=False, **loader_kw)
    val_loader = DataLoader(ImageDataset(DATA_DIR, [p for p, _ in val_pairs], val_caps), shuffle=False, **loader_kw)

    backbone = InceptionV3Features().to(device)
    augment = None if args.no_augment else Augment2024().to(device)
    model_cfg = dict(vocab_size=len(vocab), feat_dim=2048, embed_dim=256, units=256, encoder_heads=1,
                     decoder_heads=8, max_len=args.max_len)
    model = CaptionModel2024(**model_cfg).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.999), eps=1e-7)  # Keras Adam defaults

    n_params = sum(p.numel() for p in model.parameters())
    distinct_words = len({w for t in texts for w in t.split()})
    config = {**vars(args), "model": {"name": "keras2024", **model_cfg}, "backbone": "inception_v3 (torchvision "
              "IMAGENET1K_V1, frozen, eval mode), JPEG -> 299x299 per step", "n_params": n_params,
              "n_train_images": len(record["train"]), "n_val_images": len(record["val"]),
              "n_train_captions": len(train_pairs), "n_val_captions": len(val_pairs),
              "vocab_len": len(vocab), "distinct_words_in_sample": distinct_words,
              "captions_truncated": int(sum(len(t.split()) > args.max_len for t in texts)),
              "git": git_info(), "env": environment_info(device)}
    write_json(run_dir / "config.json", config)
    write_json(run_dir / "sample.json", record)  # Karpathy sentence ids per image: the exact sample and split
    vocab.save(run_dir / "vocab.json")
    snapshot_code(run_dir)
    print(f"{len(train_pairs)} train / {len(val_pairs)} val captions on {len(record['train'])} / "
          f"{len(record['val'])} images; vocab {len(vocab)} of {distinct_words} words; {n_params:,} params", flush=True)

    def run_epoch(loader, train: bool):
        model.train(train)
        tot_loss = tot_acc = 0.0
        n = 0
        for b, (imgs, caps) in enumerate(loader):
            if args.max_batches and b >= args.max_batches:
                break
            imgs = inception_preprocess(imgs.to(device, non_blocking=True))
            caps = caps.to(device, non_blocking=True)
            if train and augment is not None:
                imgs = augment(imgs)
            feats = backbone(imgs)
            with torch.set_grad_enabled(train):
                loss, acc = model.loss_and_accuracy(feats, caps)
            if train:
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            # Keras reports the mean of the per-batch values over the epoch
            tot_loss += loss.item()
            tot_acc += acc.item()
            n += 1
        return tot_loss / n, tot_acc / n

    log_f = open(run_dir / "log.csv", "w", newline="")
    log = csv.DictWriter(log_f, fieldnames=LOG_FIELDS)
    log.writeheader()
    best, best_epoch, wait = float("inf"), None, 0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        torch.cuda.reset_peak_memory_stats(device)
        train_loss, train_acc = run_epoch(train_loader, True)
        with torch.no_grad():
            val_loss, val_acc = run_epoch(val_loader, False)
        row = {"epoch": epoch, "train_loss": round(train_loss, 5), "train_acc": round(train_acc, 5),
               "val_loss": round(val_loss, 5), "val_acc": round(val_acc, 5),
               "epoch_seconds": round(time.time() - t0, 1),
               "peak_mem_mib": round(torch.cuda.max_memory_allocated(device) / 2**20)}
        log.writerow(row)
        log_f.flush()
        print(row, flush=True)
        if val_loss < best:  # Keras EarlyStopping(patience=3, restore_best_weights=True) on val_loss
            best, best_epoch, wait = val_loss, epoch, 0
            torch.save({"model": model.state_dict(), "model_cfg": model_cfg, "model_name": "keras2024",
                        "vocab": vocab.words, "features": "inception_v3_jpeg", "epoch": epoch,
                        "val_loss": val_loss, "val_acc": val_acc, "run": args.run}, ckpt_dir / "best.pt")
        else:
            wait += 1
            if wait >= args.patience:
                print(f"early stop after epoch {epoch}; best epoch {best_epoch} (val loss {best:.4f})", flush=True)
                break
    log_f.close()
    write_json(run_dir / "train_summary.json", {"best_epoch": best_epoch, "best_val_loss": best,
                                                "epochs_run": epoch, "checkpoint": str(ckpt_dir / "best.pt")})


if __name__ == "__main__":
    main()
