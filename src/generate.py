"""Caption the Karpathy val or test images with a trained checkpoint, then score the captions.

    python -m src.generate --run run_a --split val
    python -m src.generate --run run_a --split test      # test: once per final run
    python -m src.generate --run run_b --split val --beam-size 3 --length-penalty 0.5

Reads checkpoints/<run>/best.pt. Writes outputs/<run>/captions_<split>_<decoding>.json (a list of
{image_id, caption} in Karpathy order) and, through src.evaluate, metrics_<split>_<decoding>.json and
per_image_<split>_<decoding>.json next to it. <decoding> is "greedy" (the notebook's decoding, the default) or
"beam<K>" plus "_lp<alpha>" when a length penalty is used.

Image features come from the frozen backbone the checkpoint was trained with, computed on the fly from the JPEGs
(src.backbones), or from its feature cache if it was trained on one. Run A's checkpoint ("inception_v3_jpeg") gets
InceptionV3 features as in the notebook's generate_caption (cell 35): JPEG -> 299x299 -> InceptionV3, no augmentation.
"""
from __future__ import annotations

import argparse
import time

import torch
from torch.utils.data import DataLoader

from src.data import Vocab, load_karpathy
from src.decode import beam_search, greedy_decode
from src.evaluate import evaluate_file, format_metrics
from src.features import FeatureStore, ImageFeatureDataset
from src.backbones import get_backbone
from src.models import MODELS
from src.utils import CHECKPOINT_DIR, OUTPUT_DIR, write_json

def load_checkpoint(path, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = MODELS[ckpt["model_name"]](**ckpt["model_cfg"]).to(device).eval()
    model.load_state_dict(ckpt["model"])
    return model, Vocab(ckpt["vocab"]), ckpt


def feature_source(ckpt: dict) -> tuple[str, str | None]:
    """(backbone name, feature cache name or None) of a checkpoint."""
    backbone = ckpt.get("backbone") or {"inception_v3_jpeg": "inception_v3"}[ckpt["features"]]  # Run A
    return backbone, ckpt.get("feature_cache")


@torch.no_grad()
def caption_images(model, vocab: Vocab, images, device, backbone: str = "inception_v3", feature_cache=None,
                   batch_size: int = 64, num_workers: int = 6, beam_size: int = 1,
                   length_penalty: float = 0.0) -> list[dict]:
    """Captions for a list of CocoImage, in the same order: greedy decoding with beam_size 1, else beam search."""
    if feature_cache:
        dataset = ImageFeatureDataset(FeatureStore(feature_cache), [im.cocoid for im in images])
        to_feats = lambda x: x.float()
    else:
        bb = get_backbone(backbone, device)
        dataset = bb.dataset([im.path for im in images])
        to_feats = bb
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=num_workers, pin_memory=True, shuffle=False)
    out = []
    for x, idx in loader:
        feats = to_feats(x.to(device, non_blocking=True))
        if beam_size == 1:
            caps = greedy_decode(model, feats, vocab, model.max_len)
        else:
            caps = beam_search(model, feats, vocab, model.max_len, beam_size, length_penalty)
        out += [{"image_id": images[i].cocoid, "caption": c} for i, c in zip(idx.tolist(), caps)]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", required=True, choices=["val", "test"])
    ap.add_argument("--checkpoint", default=None, help="default: checkpoints/<run>/best.pt")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=6)
    ap.add_argument("--beam-size", type=int, default=1, help="1 = greedy decoding")
    ap.add_argument("--length-penalty", type=float, default=0.0, help="beam search only; 0 = none")
    args = ap.parse_args()
    if args.beam_size == 1 and args.length_penalty:
        ap.error("--length-penalty needs --beam-size > 1")
    decoding = "greedy" if args.beam_size == 1 else f"beam{args.beam_size}" + (
        f"_lp{args.length_penalty:g}" if args.length_penalty else "")

    device = torch.device("cuda")
    ckpt_path = args.checkpoint or CHECKPOINT_DIR / args.run / "best.pt"
    model, vocab, ckpt = load_checkpoint(ckpt_path, device)
    images = load_karpathy()[args.split]
    t0 = time.time()
    backbone, cache = feature_source(ckpt)
    captions = caption_images(model, vocab, images, device, backbone, cache, args.batch_size, args.num_workers,
                              args.beam_size, args.length_penalty)
    seconds = time.time() - t0

    run_dir = OUTPUT_DIR / args.run
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / f"captions_{args.split}_{decoding}.json"
    write_json(path, captions)
    print(f"{len(captions)} {args.split} captions in {seconds:.0f} s from {ckpt_path} "
          f"(epoch {ckpt.get('epoch')}) -> {path}", flush=True)
    m = evaluate_file(path, args.split)
    print(format_metrics(m))
    print(f"mean length {m['mean_length']:.2f}  vocab used {m['vocab_used']}  "
          f"distinct {m['distinct_captions']:.3f}  copied from train {m['copied_from_train']:.3f}")


if __name__ == "__main__":
    main()
