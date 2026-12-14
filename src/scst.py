"""Self-critical sequence training (SCST; Rennie et al., 2017): fine-tune a trained captioning model with
reinforcement learning, using the CIDEr-D of its own sampled captions as the reward.

    python -m src.scst --run run_e --init-from run_d
    python -m src.scst --run smoke_e --init-from run_d --limit-images 200 --epochs 1 --overwrite   # smoke test

Status: written and unit-tested (tests/test_scst.py: the reward equals pycocoevalcap's CIDEr-D, the log-probabilities
of sampled captions equal teacher forcing, the baselines, and a toy model that learns to raise its reward), but
never run on COCO. No result in this repository comes from SCST.

Each training step takes a batch of training images (features from the frozen backbone of the initial checkpoint)
and:
- samples --samples captions per image from the model, in eval mode (no dropout), so the samples and the gradient
  come from the same policy. Padding and [start] are never sampled (as in beam search); a caption ends at [end] or
  after max_len - 1 tokens;
- rewards each caption with its CIDEr-D against the image's training references, with document frequencies from all
  training references (src.cider_reward). Like the vocabulary, the references go through src.data.clean_caption;
- subtracts a baseline: the mean reward of the image's other samples (--baseline mean; Luo, 2020, "A Better Variant
  of Self-Critical Sequence Training"), or the reward of its greedy caption (--baseline greedy; Rennie et al.);
- minimizes -(reward - baseline) x log-probability of each sampled token, averaged over the tokens (REINFORCE with a
  baseline). The encoder and decoder are both trained; the backbone stays frozen.

The run starts from checkpoints/<init-from>/best.pt and scores it on Karpathy val first (epoch 0 in log.csv, which
should equal the initial run's greedy val CIDEr). After each epoch it computes greedy val CIDEr and keeps the best
epoch in checkpoints/<run>/best.pt, in src.train's checkpoint format, so src.generate and scripts/sweep_val.sh work on
it unchanged. If no epoch beats epoch 0, best.pt is the initial model. There is no --resume: an interrupted run starts
again (with --overwrite).

Cost on this machine (GTX 1660 Ti), estimated from Run D's decoding speed, not measured: about 45 min per epoch of
the 113,287 training images with 5 samples each.
"""
from __future__ import annotations

import argparse
import csv
import gc
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.backbones import get_backbone
from src.cider_reward import CiderD
from src.data import END, START, Vocab, clean_caption, load_karpathy, references
from src.decode import beam_search, greedy_decode
from src.evaluate import CiderEvaluator
from src.features import FeatureStore, ImageFeatureDataset
from src.generate import feature_source, load_checkpoint
from src.train import EpochSampler, atomic_save
from src.utils import (CHECKPOINT_DIR, OUTPUT_DIR, environment_info, git_info, seed_worker, set_seed,
                       snapshot_code, write_json)

LOG_FIELDS = ["epoch", "lr", "sample_reward", "greedy_reward", "val_cider", "epoch_seconds", "peak_mem_mib"]


def policy_logprobs(logits: torch.Tensor, vocab: Vocab) -> torch.Tensor:
    """Next-token log-probabilities with padding and [start] excluded: the policy that SCST samples and trains."""
    banned = torch.zeros(logits.shape[-1], dtype=torch.bool, device=logits.device)
    banned[[Vocab.PAD, vocab.index[START]]] = True
    return logits.float().masked_fill(banned, float("-inf")).log_softmax(-1)


@torch.no_grad()
def sample_captions(model, memory: torch.Tensor, vocab: Vocab, max_len: int,
                    generator: torch.Generator | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """One sampled caption per row of memory (the encoder output; repeat it for several samples per image).

    Returns tokens (N, T): [start], the sampled tokens up to and including [end], then padding; and the
    log-probability of each sampled token (N, T - 1), 0 at the padding."""
    N, dev = memory.shape[0], memory.device
    end = vocab.index[END]
    tokens = torch.full((N, 1), vocab.index[START], dtype=torch.long, device=dev)
    finished = torch.zeros(N, dtype=torch.bool, device=dev)
    logps = []
    for _ in range(max_len - 1):
        logp = policy_logprobs(model.decode_step_logits(tokens, memory)[:, -1], vocab)
        nxt = torch.multinomial(logp.exp(), 1, generator=generator).squeeze(1)
        lp = logp.gather(1, nxt[:, None]).squeeze(1)
        nxt = nxt.masked_fill(finished, Vocab.PAD)
        logps.append(lp.masked_fill(finished, 0.0))
        tokens = torch.cat([tokens, nxt[:, None]], dim=1)
        finished |= nxt == end
        if finished.all():
            break
    return tokens, torch.stack(logps, dim=1)


def sequence_logprobs(model, memory: torch.Tensor, tokens: torch.Tensor,
                      vocab: Vocab) -> tuple[torch.Tensor, torch.Tensor]:
    """Teacher-forced log-probabilities (N, T - 1) of tokens[:, 1:] under the policy (0 at padding), with gradients,
    and the mask of the real tokens (the words and [end])."""
    logits = model.decode_step_logits(tokens[:, :-1], memory)
    logp = policy_logprobs(logits, vocab).gather(2, tokens[:, 1:, None]).squeeze(2)
    mask = tokens[:, 1:] != Vocab.PAD
    return logp.masked_fill(~mask, 0.0), mask


def advantages(rewards: np.ndarray, baseline: str, greedy_rewards: np.ndarray | None = None) -> np.ndarray:
    """Reward minus baseline for rewards (B, k) of k samples of each of B images.
    "mean": the mean reward of the image's other k - 1 samples; "greedy": the reward of its greedy caption (B,)."""
    if baseline == "mean":
        k = rewards.shape[1]
        if k < 2:
            raise ValueError("the mean baseline needs at least 2 samples per image")
        return rewards - (rewards.sum(axis=1, keepdims=True) - rewards) / (k - 1)
    if baseline == "greedy":
        return rewards - np.asarray(greedy_rewards)[:, None]
    raise ValueError(f"unknown baseline {baseline!r}")


def scst_loss(model, feats: torch.Tensor, image_ids: list[int], vocab: Vocab, reward_fn, samples: int = 5,
              baseline: str = "mean", generator: torch.Generator | None = None) -> tuple[torch.Tensor, dict]:
    """The SCST loss of one batch of B images: feats (B, tokens, dim), image_ids their ids for
    reward_fn(image_ids, captions) -> rewards (e.g. a CiderD). The model must be in eval mode (no dropout).
    Returns (loss, stats) with the mean reward of the samples and, with the greedy baseline, of the greedy captions."""
    if model.training:
        raise ValueError("call scst_loss with the model in eval mode, so samples and gradients share one policy")
    B, k = feats.shape[0], samples
    memory = model.encode(feats).repeat_interleave(k, dim=0)          # the k samples of an image are together
    tokens, _ = sample_captions(model, memory.detach(), vocab, model.max_len, generator)
    captions = [vocab.decode(row) for row in tokens.tolist()]
    rewards = np.asarray(reward_fn([i for i in image_ids for _ in range(k)], captions), dtype=np.float64)
    rewards = rewards.reshape(B, k)
    greedy_rewards = None
    if baseline == "greedy":
        greedy = beam_search(model, feats, vocab, model.max_len, beam_size=1)   # greedy under the same policy
        greedy_rewards = np.asarray(reward_fn(list(image_ids), greedy), dtype=np.float64)
    adv = torch.as_tensor(advantages(rewards, baseline, greedy_rewards), dtype=torch.float32, device=feats.device)
    logp, mask = sequence_logprobs(model, memory, tokens, vocab)
    loss = -(adv.reshape(-1, 1) * logp).sum() / mask.sum()
    stats = {"sample_reward": float(rewards.mean()),
             "greedy_reward": None if greedy_rewards is None else float(greedy_rewards.mean())}
    return loss, stats


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="run name: outputs/<run>/, checkpoints/<run>/")
    ap.add_argument("--init-from", required=True, help="start from checkpoints/<init-from>/best.pt")
    ap.add_argument("--samples", type=int, default=5, help="sampled captions per image")
    ap.add_argument("--baseline", choices=["mean", "greedy"], default="mean")
    ap.add_argument("--lr", type=float, default=2e-5, help="constant learning rate (AdamW)")
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=32, help="images per step")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num-workers", type=int, default=6)
    ap.add_argument("--val-workers", type=int, default=3)
    ap.add_argument("--max-batches", type=int, default=None, help="stop each phase early (timing/debug only)")
    ap.add_argument("--limit-images", type=int, default=None, help="only the first N train and val images")
    ap.add_argument("--overwrite", action="store_true", help="start over where outputs/<run>/ already holds a run")
    args = ap.parse_args()
    if args.baseline == "mean" and args.samples < 2:
        ap.error("--baseline mean needs --samples 2 or more")
    if args.run == args.init_from:
        ap.error("--run must differ from --init-from (the new run would overwrite the checkpoint it starts from)")
    return args


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda")
    run_dir, ckpt_dir = OUTPUT_DIR / args.run, CHECKPOINT_DIR / args.run
    if (run_dir / "log.csv").exists() and not args.overwrite:
        raise SystemExit(f"{run_dir} already holds a run: pass --overwrite to start over, or choose another --run")
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    for path in (ckpt_dir / "best.pt", run_dir / "train_summary.json"):
        path.unlink(missing_ok=True)

    init_path = CHECKPOINT_DIR / args.init_from / "best.pt"
    model, vocab, init = load_checkpoint(init_path, device)
    model.eval()   # for the whole run: no dropout (see scst_loss)
    data = load_karpathy()
    train_imgs, val_imgs = data["train"][:args.limit_images], data["val"][:args.limit_images]
    train_ids, val_ids = [im.cocoid for im in train_imgs], [im.cocoid for im in val_imgs]
    t0 = time.time()
    reward_fn = CiderD({im.cocoid: [clean_caption(c) for c in im.captions] for im in train_imgs})
    print(f"CIDEr-D document frequencies of {len(train_imgs)} training images: {len(reward_fn.df_codes):,} n-grams "
          f"in {time.time() - t0:.0f} s", flush=True)
    val_cider = CiderEvaluator(references(val_imgs))

    backbone_name, cache = feature_source(init)
    if cache:
        store = FeatureStore(cache)
        make_dataset = lambda ims: ImageFeatureDataset(store, [im.cocoid for im in ims])
        to_feats = lambda x: x.to(device, non_blocking=True).float()
    else:
        backbone = get_backbone(backbone_name, device)
        make_dataset = lambda ims: backbone.dataset([im.path for im in ims])
        to_feats = lambda x: backbone(x.to(device, non_blocking=True))
    train_set, val_set = make_dataset(train_imgs), make_dataset(val_imgs)
    del data, train_imgs, val_imgs
    gc.collect()
    gc.freeze()   # keep the forked loader workers from copying the parent's memory

    sampler = EpochSampler(len(train_set), args.seed)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, sampler=sampler,
                              generator=torch.Generator().manual_seed(args.seed), num_workers=args.num_workers,
                              pin_memory=True, worker_init_fn=seed_worker, persistent_workers=args.num_workers > 0)
    val_loader = DataLoader(val_set, batch_size=64, shuffle=False, num_workers=args.val_workers, pin_memory=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.999), eps=1e-7,
                            weight_decay=args.weight_decay)
    sample_gen = torch.Generator(device=device).manual_seed(args.seed)
    n_params = sum(p.numel() for p in model.parameters())
    write_json(run_dir / "config.json", {
        **vars(args), "method": "scst", "init_checkpoint": str(init_path), "init_epoch": init.get("epoch"),
        "init_val_cider": init.get("val_cider"), "model": {"name": init["model_name"], **init["model_cfg"]},
        "backbone": backbone_name, "feature_cache": cache, "n_params": n_params, "git": git_info(),
        "env": environment_info(device)})
    vocab.save(run_dir / "vocab.json")
    snapshot_code(run_dir)

    @torch.no_grad()
    def val_epoch():
        preds = {}
        for b, (x, idx) in enumerate(val_loader):
            if args.max_batches and b >= args.max_batches:
                break
            for i, c in zip(idx.tolist(), greedy_decode(model, to_feats(x), vocab, model.max_len)):
                preds[val_ids[i]] = c
        return val_cider(preds) if len(preds) == len(val_ids) else None

    def save(epoch, cider):
        atomic_save({"model": model.state_dict(), "model_cfg": init["model_cfg"], "model_name": init["model_name"],
                     "vocab": vocab.words, "backbone": backbone_name, "feature_cache": cache, "epoch": epoch,
                     "val_loss": None, "val_acc": None, "val_cider": cider, "run": args.run,
                     "init_from": str(init_path)}, ckpt_dir / "best.pt")

    log_f = open(run_dir / "log.csv", "w", newline="")
    log = csv.DictWriter(log_f, fieldnames=LOG_FIELDS)
    log.writeheader()

    def log_row(row):
        log.writerow(row)
        log_f.flush()
        print(row, flush=True)

    t0 = time.time()
    cider = val_epoch()
    log_row({"epoch": 0, "val_cider": None if cider is None else round(cider, 5),
             "epoch_seconds": round(time.time() - t0, 1)})
    best, best_epoch, best_row = (cider if cider is not None else float("-inf")), 0, None
    save(0, cider)

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        torch.cuda.reset_peak_memory_stats(device)
        sampler.set_epoch(epoch)
        sums, n = {"sample_reward": 0.0, "greedy_reward": 0.0}, 0
        for b, (x, idx) in enumerate(train_loader):
            if args.max_batches and b >= args.max_batches:
                break
            loss, stats = scst_loss(model, to_feats(x), [train_ids[i] for i in idx.tolist()], vocab, reward_fn,
                                    args.samples, args.baseline, sample_gen)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sums["sample_reward"] += stats["sample_reward"]
            sums["greedy_reward"] += stats["greedy_reward"] or 0.0
            n += 1
        cider = val_epoch()
        row = {"epoch": epoch, "lr": f"{args.lr:.3g}", "sample_reward": round(sums["sample_reward"] / n, 5),
               "greedy_reward": round(sums["greedy_reward"] / n, 5) if args.baseline == "greedy" else None,
               "val_cider": None if cider is None else round(cider, 5),
               "epoch_seconds": round(time.time() - t0, 1),
               "peak_mem_mib": round(torch.cuda.max_memory_allocated(device) / 2**20)}
        log_row(row)
        if cider is not None and cider > best:
            best, best_epoch, best_row = cider, epoch, row
            save(epoch, cider)
    log_f.close()
    write_json(run_dir / "train_summary.json", {"select_on": "cider", "best_epoch": best_epoch, "best": best_row,
                                                "epochs_run": args.epochs, "checkpoint": str(ckpt_dir / "best.pt"),
                                                "init_from": str(init_path)})


if __name__ == "__main__":
    main()
