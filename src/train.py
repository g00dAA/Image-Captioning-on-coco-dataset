"""Train a captioning model on frozen image features (Run B onward).

    python -m src.train --run run_b --backbone inception_v3 --log-val-cider

Image features are computed on the fly from the JPEGs by the frozen backbone (src.backbones), because this machine
has no disk space for a feature cache. Each batch of 32 images goes through the backbone once and is then used for
--captions-per-image optimizer steps, each on one caption per image (so 32 captions per step, as in Run A). This is
how the official Keras image-captioning example, which the 2024 notebook followed, trains; it also spreads the cost
of the backbone over 5 caption steps. (--feature-cache NAME reads a src.extract_features cache instead.)

Run B fixes the 2024 data pipeline and keeps the 2024 model, optimizer (Adam, lr 1e-3, 32 captions per step) and
early stopping (val loss, patience 3):
- no image augmentation;
- the full Karpathy train split (113,287 images): every epoch passes each image through the backbone once and trains
  on 5 of its captions (all of them for the 99.7% of images that have exactly 5, a random 5 otherwise), with a new
  image order and caption order every epoch;
- the vocabulary comes from Karpathy train only (words seen at least --min-count times);
- captions are cut to --max-words words, measured on Karpathy train (20 words covers 99.40% of the captions), and
  keep their [end] token;
- validation uses every caption of the 5,000 Karpathy val images;
- all seeds are fixed.

Step 4 options, one at a time (their defaults keep Run B's recipe):
- C1 --select-on cider: keep the checkpoint and early-stop on greedy CIDEr on Karpathy val instead of val loss.
  With --log-val-cider the run selects on val loss but also keeps best_cider.pt, the checkpoint with the best val
  CIDEr, so the two choices can be compared on one run;
- C2 --optimizer adamw --weight-decay W --warmup-steps N --schedule cosine: linear warmup, then cosine decay to 0
  over --epochs;
- C3 --label-smoothing E (the val loss stays the plain cross-entropy, so it remains comparable);
- C4 --model transformer (src.models.transformer) with --d-model, --heads, --enc-layers, --dec-layers, --ffn-dim,
  --dropout.

Interrupted runs: after every epoch the full training state (model, optimizer, learning-rate schedule, random number
generators, early-stopping counters) goes to checkpoints/<run>/last.pt. If the run is cut off (Run B lost its last
epochs to a Windows Update restart), run the same command again with --resume: it checks that the arguments match,
restores the state and continues with the next epoch. Each epoch's image order and caption draw depend only on
(--seed, epoch), so the resumed epochs see the same data as an uninterrupted run would. (In a smoke test on the
feature cache, a run stopped after epoch 1 and resumed ended with weights bit-identical to an uninterrupted run;
that is not guaranteed in general, because GPU kernels need not be deterministic.) log.csv keeps its rows; each
resume is recorded in train_summary.json, with a code snapshot in outputs/<run>/code_resume<N>/. A run that finishes
deletes last.pt (about 3x the size of best.pt; disk space is short) unless --keep-last is given. A new run refuses to
start where outputs/<run>/ already holds one, unless --overwrite is given (which also deletes that run's checkpoints).

Outputs: outputs/<run>/{config.json, log.csv, vocab.json, train_summary.json, code/}, checkpoints/<run>/best.pt
(+ best_cider.pt with --log-val-cider, last.pt while the run is unfinished). Then caption and score with src.generate.
"""
from __future__ import annotations

import argparse
import csv
import gc
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.backbones import DESCRIPTIONS, get_backbone
from src.data import Vocab, clean_caption, load_karpathy, references, with_start_end
from src.decode import greedy_decode
from src.evaluate import CiderEvaluator
from src.features import FeatureStore, ImageFeatureDataset
from src.models import MODELS
from src.utils import (CHECKPOINT_DIR, OUTPUT_DIR, environment_info, git_info, seed_worker, set_seed,
                       snapshot_code, write_json)

LOG_FIELDS = ["epoch", "lr", "train_loss", "train_acc", "val_loss", "val_acc", "val_cider", "epoch_seconds",
              "peak_mem_mib"]


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="run name: outputs/<run>/, checkpoints/<run>/")
    ap.add_argument("--backbone", default="inception_v3", choices=sorted(DESCRIPTIONS))
    ap.add_argument("--feature-cache", default=None, help="read features from features/<name> instead")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-count", type=int, default=5)
    ap.add_argument("--max-words", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=32, help="images per backbone pass = captions per step")
    ap.add_argument("--captions-per-image", type=int, default=5, help="optimizer steps per image batch")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--num-workers", type=int, default=6, help="train loader (kept alive between epochs)")
    ap.add_argument("--val-workers", type=int, default=3, help="val loader (restarted every epoch, to save RAM)")
    ap.add_argument("--max-batches", type=int, default=None, help="stop each phase early (timing/debug only)")
    ap.add_argument("--limit-images", type=int, default=None, help="only the first N train and val images "
                    "(smoke tests)")
    # Step 4 (Run C) options; the defaults are Run B's recipe
    ap.add_argument("--select-on", choices=["loss", "cider"], default="loss", help="C1: val loss or val CIDEr")
    ap.add_argument("--log-val-cider", action="store_true", help="compute val CIDEr every epoch without using it")
    ap.add_argument("--optimizer", choices=["adam", "adamw"], default="adam", help="C2")
    ap.add_argument("--weight-decay", type=float, default=0.0, help="C2, AdamW only")
    ap.add_argument("--warmup-steps", type=int, default=0, help="C2: linear warmup")
    ap.add_argument("--schedule", choices=["constant", "cosine"], default="constant", help="C2: after warmup")
    ap.add_argument("--label-smoothing", type=float, default=0.0, help="C3")
    ap.add_argument("--model", choices=sorted(MODELS), default="keras2024", help="C4: transformer")
    ap.add_argument("--d-model", type=int, default=512, help="transformer only")
    ap.add_argument("--heads", type=int, default=8, help="transformer only")
    ap.add_argument("--enc-layers", type=int, default=1, help="transformer only")
    ap.add_argument("--dec-layers", type=int, default=3, help="transformer only")
    ap.add_argument("--ffn-dim", type=int, default=2048, help="transformer only")
    ap.add_argument("--dropout", type=float, default=0.1, help="transformer only")
    # interruptions
    ap.add_argument("--resume", action="store_true", help="continue an interrupted run from checkpoints/<run>/last.pt")
    ap.add_argument("--overwrite", action="store_true", help="start over where outputs/<run>/ already holds a run")
    ap.add_argument("--keep-last", action="store_true", help="keep last.pt when the run finishes")
    ap.add_argument("--stop-after-epoch", type=int, default=None, help="stop after this epoch as if interrupted "
                    "(for testing --resume)")
    args = ap.parse_args()
    if args.weight_decay and args.optimizer != "adamw":
        ap.error("--weight-decay needs --optimizer adamw")
    if args.resume and args.overwrite:
        ap.error("--resume and --overwrite exclude each other")
    return args


# arguments that may differ on --resume, because they cannot change the training result
RESUME_FREE_ARGS = {"resume", "overwrite", "keep_last", "stop_after_epoch", "num_workers", "val_workers"}


def changed_args(saved: dict, current: dict) -> dict:
    """{name: (saved, current)} for the arguments that differ between an interrupted run and its resume."""
    keys = (saved.keys() | current.keys()) - RESUME_FREE_ARGS
    return {k: (saved.get(k), current.get(k)) for k in sorted(keys) if saved.get(k) != current.get(k)}


def atomic_save(obj, path: Path) -> None:
    """torch.save to a temporary file, flushed to disk, then renamed over `path`: if the machine stops mid-write,
    the previous file is still intact."""
    tmp = path.with_name(path.name + ".tmp")
    try:
        with open(tmp, "wb") as f:
            torch.save(obj, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def epoch_rng(seed: int, epoch: int, stream: int) -> np.random.Generator:
    """Random numbers that depend only on (seed, epoch, stream): 0 = image order, 1 = caption draw."""
    return np.random.default_rng([seed, epoch, stream])


class EpochSampler(torch.utils.data.Sampler):
    """A new random image order every epoch, set by set_epoch() and depending only on (seed, epoch), so a resumed
    run sees the same orders as an uninterrupted one (DataLoader's shuffle draws from one generator for the whole
    run instead)."""

    def __init__(self, n: int, seed: int):
        self.n, self.seed, self.epoch = n, seed, 1

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return self.n

    def __iter__(self):
        return iter(epoch_rng(self.seed, self.epoch, 0).permutation(self.n).tolist())


def rng_state() -> dict:
    """The global random number generators (dropout uses torch's)."""
    return {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all(), "numpy": np.random.get_state(),
            "python": random.getstate()}


def set_rng_state(state: dict) -> None:
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state_all(state["cuda"])
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])


def write_summary(run_dir: Path, ckpt_dir: Path, args, best_epoch, best_row, epochs_run, best_cider_epoch,
                  resumes) -> None:
    write_json(run_dir / "train_summary.json", {"select_on": args.select_on, "best_epoch": best_epoch,
                                                "best": best_row, "epochs_run": epochs_run,
                                                "checkpoint": str(ckpt_dir / "best.pt"),
                                                "best_val_cider_epoch": best_cider_epoch, "resumes": resumes})


def lr_factor(step: int, warmup: int, total: int, schedule: str) -> float:
    """Multiplier of the base learning rate at optimizer step `step` (0-based)."""
    if step < warmup:
        return (step + 1) / warmup
    if schedule == "cosine":
        progress = min(1.0, (step - warmup) / max(1, total - warmup))
        return 0.5 * (1 + math.cos(math.pi * progress))
    return 1.0


def encode_captions(images, vocab: Vocab, max_words: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(captions, counts): captions (n_images, max_captions, max_words + 2) token ids, rows past an image's own
    caption count are all padding; counts (n_images,) = number of captions per image."""
    length = max_words + 2
    n_max = max(len(im.captions) for im in images)
    caps = torch.zeros(len(images), n_max, length, dtype=torch.long)
    for i, im in enumerate(images):
        for j, c in enumerate(im.captions):
            words = clean_caption(c).split()[:max_words]
            caps[i, j] = torch.tensor(vocab.encode(with_start_end(" ".join(words)), length))
    return caps, torch.tensor([len(im.captions) for im in images])


def epoch_captions(caps: torch.Tensor, counts: torch.Tensor, k: int, rng: np.random.Generator) -> torch.Tensor:
    """(n_images, k, L): k different captions of each image, in random order (a new draw every epoch)."""
    n, n_max, _ = caps.shape
    if k > int(counts.min()):
        raise ValueError(f"some images have fewer than {k} captions")
    keys = rng.random((n, n_max))
    keys[np.arange(n_max)[None, :] >= counts.numpy()[:, None]] = np.inf   # never pick an empty slot
    order = torch.from_numpy(np.argsort(keys, axis=1)[:, :k])
    return caps[torch.arange(n)[:, None], order]


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    run_dir, ckpt_dir = OUTPUT_DIR / args.run, CHECKPOINT_DIR / args.run
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    last_path = ckpt_dir / "last.pt"
    state = None   # the interrupted run's state, with --resume
    if args.resume:
        if not last_path.exists():
            raise SystemExit(f"--resume: no {last_path}, so nothing to resume (a run that finishes deletes it)")
        state = torch.load(last_path, map_location="cpu", weights_only=False)
        if diff := changed_args(state["args"], vars(args)):
            raise SystemExit(f"--resume: arguments differ from the interrupted run's, as (then, now): {diff}")
        if state["finished"]:   # stopped between its last save and its summary
            write_summary(run_dir, ckpt_dir, args, state["best_epoch"], state["best_row"], state["epoch"],
                          state["best_cider_epoch"], state["resumes"])
            if not args.keep_last:
                last_path.unlink()
            print(f"--resume: {args.run} had already finished after epoch {state['epoch']}; wrote "
                  "train_summary.json", flush=True)
            return
        print(f"resuming {args.run} after epoch {state['epoch']}", flush=True)
    elif (run_dir / "log.csv").exists() or last_path.exists():
        if not args.overwrite:
            raise SystemExit(f"{run_dir} already holds a run: pass --resume to continue it, --overwrite to start "
                             "over, or choose another --run")
        for path in (last_path, ckpt_dir / "best.pt", ckpt_dir / "best_cider.pt", run_dir / "train_summary.json"):
            path.unlink(missing_ok=True)

    data = load_karpathy()
    train_imgs, val_imgs = data["train"][:args.limit_images], data["val"][:args.limit_images]
    train_texts = [clean_caption(c) for im in train_imgs for c in im.captions]
    vocab = Vocab.build((with_start_end(t) for t in train_texts), min_count=args.min_count)
    train_caps, train_counts = encode_captions(train_imgs, vocab, args.max_words)
    val_caps, _ = encode_captions(val_imgs, vocab, args.max_words)
    val_ids = [im.cocoid for im in val_imgs]
    use_cider = args.select_on == "cider" or args.log_val_cider
    val_cider = CiderEvaluator(references(val_imgs)) if use_cider else None

    if args.feature_cache:
        store = FeatureStore(args.feature_cache)
        make_dataset = lambda ims: ImageFeatureDataset(store, [im.cocoid for im in ims])
        to_feats = lambda x: x.to(device, non_blocking=True).float()
        backbone_name, (n_tokens, feat_dim) = store.backbone, store.shape[1:]
    else:
        backbone = get_backbone(args.backbone, device)
        make_dataset = lambda ims: backbone.dataset([im.path for im in ims])
        to_feats = lambda x: backbone(x.to(device, non_blocking=True))
        backbone_name, n_tokens, feat_dim = backbone.name, backbone.tokens, backbone.dim
    train_set, val_set = make_dataset(train_imgs), make_dataset(val_imgs)

    n_words = np.array([len(t.split()) for t in train_texts])
    stats = {"n_train_images": len(train_imgs), "n_train_captions": len(train_texts), "n_val_images": len(val_imgs),
             "n_val_captions": sum(len(im.captions) for im in val_imgs), "vocab_len": len(vocab),
             "distinct_train_words": len({w for t in train_texts for w in t.split()}),
             "train_captions_truncated": float((n_words > args.max_words).mean())}
    del data, train_imgs, val_imgs, train_texts
    gc.collect()
    gc.freeze()  # keep the forked DataLoader workers from copying the parent's memory (WSL has about 5 GB)

    sampler = EpochSampler(len(train_set), args.seed)
    gen = torch.Generator().manual_seed(args.seed)   # only seeds the loader workers
    train_loader = DataLoader(train_set, batch_size=args.batch_size, sampler=sampler, generator=gen,
                              num_workers=args.num_workers, pin_memory=True, worker_init_fn=seed_worker,
                              persistent_workers=args.num_workers > 0)
    val_loader = DataLoader(val_set, batch_size=64, shuffle=False, num_workers=args.val_workers, pin_memory=True)

    if args.model == "keras2024":
        model_cfg = dict(vocab_size=len(vocab), feat_dim=feat_dim, embed_dim=256, units=256, encoder_heads=1,
                         decoder_heads=8, max_len=args.max_words + 2)
    else:
        model_cfg = dict(vocab_size=len(vocab), feat_dim=feat_dim, feat_tokens=n_tokens, d_model=args.d_model,
                         num_heads=args.heads, enc_layers=args.enc_layers, dec_layers=args.dec_layers,
                         ffn_dim=args.ffn_dim, dropout=args.dropout, max_len=args.max_words + 2)
    model = MODELS[args.model](**model_cfg).to(device)
    if args.optimizer == "adam":
        opt = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.999), eps=1e-7)  # Keras Adam defaults
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.999), eps=1e-7,
                                weight_decay=args.weight_decay)
    k = args.captions_per_image
    steps_per_epoch = k * min(len(train_loader), args.max_batches or len(train_loader))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: lr_factor(
        step, args.warmup_steps, args.epochs * steps_per_epoch, args.schedule))
    n_params = sum(p.numel() for p in model.parameters())
    config = {**vars(args), "model": {"name": args.model, **model_cfg}, "features": {
                  "backbone": backbone_name, "description": DESCRIPTIONS[backbone_name], "tokens": n_tokens,
                  "dim": feat_dim, "cache": args.feature_cache}, "steps_per_epoch": steps_per_epoch,
              "n_params": n_params, **stats, "git": git_info(), "env": environment_info(device)}
    if state is None:
        write_json(run_dir / "config.json", config)
        vocab.save(run_dir / "vocab.json")
        snapshot_code(run_dir)
        resumes = []
    else:   # config.json and code/ stay as the run started; record what the resume ran with
        if state["vocab"] != vocab.words:
            raise SystemExit("--resume: the vocabulary built now differs from the interrupted run's")
        resumes = state["resumes"] + [{"after_epoch": state["epoch"], "git": config["git"], "env": config["env"]}]
        snapshot_code(run_dir, f"code_resume{len(resumes)}")
    print(f"{stats['n_train_images']} train images ({stats['n_train_captions']} captions), "
          f"{stats['n_val_images']} val images; vocab {len(vocab)}; {n_params:,} params; "
          f"{stats['train_captions_truncated']:.2%} of train captions cut to {args.max_words} words; "
          f"{steps_per_epoch} steps per epoch", flush=True)

    def train_epoch(epoch):
        model.train()
        sampler.set_epoch(epoch)
        epoch_caps = epoch_captions(train_caps, train_counts, k, epoch_rng(args.seed, epoch, 1))  # (n_images, k, L)
        tot_loss = torch.zeros((), device=device)
        tot_acc = torch.zeros((), device=device)
        n = 0
        for b, (x, idx) in enumerate(train_loader):
            if args.max_batches and b >= args.max_batches:
                break
            feats = to_feats(x)                                   # frozen: computed once per image batch
            caps = epoch_caps[idx].to(device, non_blocking=True)  # (B, k, L)
            for j in range(k):
                loss, acc = model.loss_and_accuracy(feats, caps[:, j], label_smoothing=args.label_smoothing)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
                tot_loss += loss.detach()
                tot_acc += acc.detach()
                n += 1
        return tot_loss.item() / n, tot_acc.item() / n

    @torch.no_grad()
    def val_epoch():
        """Token-weighted mean loss and accuracy over every caption of every val image, and greedy val CIDEr
        when it is needed (None otherwise)."""
        model.eval()
        loss_sum = acc_sum = tokens = 0.0
        preds = {}
        for b, (x, idx) in enumerate(val_loader):
            if args.max_batches and b >= args.max_batches:
                break
            feats = to_feats(x)
            caps = val_caps[idx]                                   # (B, max_captions, L)
            keep = (caps != 0).any(-1).flatten()                   # drop the all-padding caption slots
            if use_cider:
                for i, c in zip(idx.tolist(), greedy_decode(model, feats, vocab, model.max_len)):
                    preds[val_ids[i]] = c
            feats = feats.repeat_interleave(caps.shape[1], dim=0)[keep.to(device)]
            caps = caps.flatten(0, 1)[keep].to(device)
            loss, acc = model.loss_and_accuracy(feats, caps)
            n = (caps[:, 1:] != 0).sum().item()
            loss_sum += loss.item() * n
            acc_sum += acc.item() * n
            tokens += n
        cider = val_cider(preds) if use_cider and len(preds) == len(val_ids) else None
        return loss_sum / tokens, acc_sum / tokens, cider

    def save(path, epoch, val_loss, val_acc, cider):
        atomic_save({"model": model.state_dict(), "model_cfg": model_cfg, "model_name": args.model,
                     "vocab": vocab.words, "backbone": backbone_name, "feature_cache": args.feature_cache,
                     "epoch": epoch, "val_loss": val_loss, "val_acc": val_acc, "val_cider": cider,
                     "run": args.run}, path)

    # selection score: higher is better (minus the val loss, or the val CIDEr)
    best, best_epoch, best_row, wait = float("-inf"), None, None, 0
    best_cider, best_cider_epoch = float("-inf"), None
    start_epoch, old_rows = 1, []
    if state is not None:
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        set_rng_state(state["rng"])
        best, best_epoch, best_row, wait = state["best"], state["best_epoch"], state["best_row"], state["wait"]
        best_cider, best_cider_epoch = state["best_cider"], state["best_cider_epoch"]
        start_epoch = state["epoch"] + 1
        # last.pt is written before the best checkpoints: if the run stopped in between, write them again
        for name, ep in (("best.pt", best_epoch), ("best_cider.pt", best_cider_epoch)):
            if ep == state["epoch"]:
                save(ckpt_dir / name, ep, *state["val_metrics"])
        with open(run_dir / "log.csv", newline="") as f:   # drop a row logged after last.pt was written
            old_rows = [r for r in csv.DictReader(f) if int(r["epoch"]) <= state["epoch"]]
        del state   # free the copies of the weights before the loader workers start
        gc.collect()
    log_f = open(run_dir / "log.csv", "w", newline="")
    log = csv.DictWriter(log_f, fieldnames=LOG_FIELDS)
    log.writeheader()
    log.writerows(old_rows)
    log_f.flush()

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        torch.cuda.reset_peak_memory_stats(device)
        lr = opt.param_groups[0]["lr"]
        train_loss, train_acc = train_epoch(epoch)
        val_loss, val_acc, cider = val_epoch()
        row = {"epoch": epoch, "lr": f"{lr:.3g}", "train_loss": round(train_loss, 5), "train_acc": round(train_acc, 5),
               "val_loss": round(val_loss, 5), "val_acc": round(val_acc, 5),
               "val_cider": None if cider is None else round(cider, 5),
               "epoch_seconds": round(time.time() - t0, 1),
               "peak_mem_mib": round(torch.cuda.max_memory_allocated(device) / 2**20)}
        log.writerow(row)
        log_f.flush()
        print(row, flush=True)
        if args.select_on == "cider":
            score = cider if cider is not None else float("-inf")  # None only in --max-batches debug runs
        else:
            score = -val_loss
        new_best_cider = args.select_on == "loss" and cider is not None and cider > best_cider
        if new_best_cider:
            best_cider, best_cider_epoch = cider, epoch
        new_best = score > best
        if new_best:
            best, best_epoch, best_row, wait = score, epoch, row, 0
        else:
            wait += 1
        stop = wait >= args.patience
        finished = stop or epoch == args.epochs
        atomic_save({"model": model.state_dict(), "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                     "rng": rng_state(), "epoch": epoch, "val_metrics": (val_loss, val_acc, cider),
                     "best": best, "best_epoch": best_epoch, "best_row": best_row, "wait": wait,
                     "best_cider": best_cider, "best_cider_epoch": best_cider_epoch, "finished": finished,
                     "args": vars(args), "vocab": vocab.words, "resumes": resumes}, last_path)
        if new_best_cider:
            save(ckpt_dir / "best_cider.pt", epoch, val_loss, val_acc, cider)
        if new_best:
            save(ckpt_dir / "best.pt", epoch, val_loss, val_acc, cider)
        if stop:
            print(f"early stop after epoch {epoch}; best epoch {best_epoch} by val {args.select_on}", flush=True)
            break
        if args.stop_after_epoch == epoch and not finished:
            print(f"stopped after epoch {epoch} (--stop-after-epoch); continue with --resume", flush=True)
            log_f.close()
            return
    log_f.close()
    write_summary(run_dir, ckpt_dir, args, best_epoch, best_row, epoch, best_cider_epoch, resumes)
    if not args.keep_last:
        last_path.unlink()


if __name__ == "__main__":
    main()
