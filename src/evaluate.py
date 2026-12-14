"""Score generated captions with the standard COCO caption metrics (pycocoevalcap).

    python -m src.evaluate outputs/run_a/captions_test_greedy.json --split test

Input: a JSON list of {"image_id": cocoid, "caption": str}, one per image of the split. Output, next to the input
unless --out-dir is given: metrics_<tag>.json (BLEU-1..4, METEOR, ROUGE-L, CIDEr, optional SPICE, plus extras)
and per_image_<tag>.json (per-image CIDEr, BLEU-4, METEOR and ROUGE-L, for the paired bootstrap and for picking
qualitative examples). <tag> is the captions file name without its "captions_" prefix, e.g. captions_test_greedy.json
gives metrics_test_greedy.json; for other file names it is the split.

Both the generated and the reference captions go through the PTB tokenizer of the COCO caption toolkit, which
lowercases and strips punctuation. References are all captions of each image in the Karpathy split (5-7 per image).
"CIDEr" is pycocoevalcap's Cider scorer, which implements CIDEr-D (Vedantam et al., 2015): it is reported x1, as in
the toolkit (papers often quote it x100). The tokenizer and METEOR need Java.
"""
from __future__ import annotations

import argparse
import contextlib
import io
from pathlib import Path

from src.data import clean_caption, load_karpathy, references
from src.utils import read_json, write_json

METRIC_NAMES = ["BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "METEOR", "ROUGE-L", "CIDEr"]


def _quiet(fn, *args):
    """pycocoevalcap prints progress to stdout; keep it out of the run logs."""
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args)


def score_captions(preds: dict[int, str], refs: dict[int, list[str]], spice: bool = False) -> tuple[dict, dict]:
    """Corpus metrics and per-image scores for preds {image_id: caption} against refs {image_id: [captions]}.

    Returns (metrics, per_image) with per_image = {metric: {image_id: score}}. CIDEr's document frequencies come
    from the references of exactly these images, so compare systems only on the same image set.
    """
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.cider.cider import Cider
    from pycocoevalcap.meteor.meteor import Meteor
    from pycocoevalcap.rouge.rouge import Rouge
    from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer

    if set(preds) != set(refs):
        missing, extra = set(refs) - set(preds), set(preds) - set(refs)
        raise ValueError(f"predictions and references cover different images: "
                         f"{len(missing)} missing, {len(extra)} extra")
    ids = sorted(refs)
    tokenizer = PTBTokenizer()
    gts = _quiet(tokenizer.tokenize, {i: [{"caption": c} for c in refs[i]] for i in ids})
    res = _quiet(tokenizer.tokenize, {i: [{"caption": preds[i]}] for i in ids})
    # Every scorer iterates over gts.keys() and returns per-image scores in that order.
    order = list(gts.keys())

    metrics, per_image = {}, {}
    bleu, bleu_per = _quiet(Bleu(4).compute_score, gts, res)
    for n in range(4):
        metrics[f"BLEU-{n + 1}"] = float(bleu[n])
    per_image["BLEU-4"] = dict(zip(order, map(float, bleu_per[3])))
    scorers = [("METEOR", Meteor()), ("ROUGE-L", Rouge()), ("CIDEr", Cider())]
    if spice:
        from pycocoevalcap.spice.spice import Spice
        scorers.append(("SPICE", Spice()))
    for name, scorer in scorers:
        score, scores = _quiet(scorer.compute_score, gts, res)
        metrics[name] = float(score)
        if name == "SPICE":  # per-image SPICE is a dict of sub-scores
            scores = [s["All"]["f"] for s in scores]
        per_image[name] = dict(zip(order, map(float, scores)))

    # Extras that are cheap and say something about the captions themselves.
    tokenized = [res[i][0].split() for i in ids]
    metrics["n_images"] = len(ids)
    metrics["mean_length"] = sum(map(len, tokenized)) / len(ids)
    metrics["vocab_used"] = len({w for t in tokenized for w in t})
    metrics["distinct_captions"] = len({preds[i] for i in ids}) / len(ids)
    return metrics, per_image


class CiderEvaluator:
    """CIDEr-D on a fixed image set, with the references tokenized once: for scoring val after every epoch.
    Gives the same value as score_captions(...)["CIDEr"] on the same images."""

    def __init__(self, refs: dict[int, list[str]]):
        from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer
        self.ids = sorted(refs)
        self.gts = _quiet(PTBTokenizer().tokenize, {i: [{"caption": c} for c in refs[i]] for i in self.ids})

    def __call__(self, preds: dict[int, str]) -> float:
        from pycocoevalcap.cider.cider import Cider
        from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer
        if set(preds) != set(self.ids):
            raise ValueError("predictions and references cover different images")
        res = _quiet(PTBTokenizer().tokenize, {i: [{"caption": preds[i]}] for i in self.ids})
        score, _ = _quiet(Cider().compute_score, self.gts, res)
        return float(score)


def copied_share(preds: dict[int, str], train_captions) -> float:
    """Share of generated captions that appear word for word (after clean_caption) among the training captions."""
    train = {clean_caption(c) for c in train_captions}
    return sum(clean_caption(c) in train for c in preds.values()) / len(preds)


def load_predictions(path) -> dict[int, str]:
    items = read_json(path)
    preds = {int(it["image_id"]): it["caption"] for it in items}
    if len(preds) != len(items):
        raise ValueError(f"{path}: duplicate image_id entries")
    return preds


def evaluate_file(captions_path, split: str, out_dir=None, spice: bool = False, data_dir=None) -> dict:
    data = load_karpathy(data_dir) if data_dir else load_karpathy()
    preds = load_predictions(captions_path)
    metrics, per_image = score_captions(preds, references(data[split]), spice=spice)
    metrics["copied_from_train"] = copied_share(preds, (c for im in data["train"] for c in im.captions))
    out_dir = Path(out_dir or Path(captions_path).parent)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(captions_path).stem
    tag = stem.removeprefix("captions_") if stem.startswith("captions_") else split
    write_json(out_dir / f"metrics_{tag}.json", {"captions": str(captions_path), "split": split, **metrics})
    write_json(out_dir / f"per_image_{tag}.json",
               {m: {str(k): v for k, v in s.items()} for m, s in per_image.items()})
    return metrics


def format_metrics(m: dict) -> str:
    keys = METRIC_NAMES + (["SPICE"] if "SPICE" in m else [])
    return "  ".join(f"{k} {m[k]:.4f}" for k in keys)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("captions", help="JSON list of {image_id, caption}")
    ap.add_argument("--split", required=True, choices=["val", "test"])
    ap.add_argument("--out-dir", default=None, help="default: the folder of the captions file")
    ap.add_argument("--spice", action="store_true", help="also compute SPICE (slow; downloads Stanford CoreNLP)")
    args = ap.parse_args()
    m = evaluate_file(args.captions, args.split, args.out_dir, args.spice)
    print(format_metrics(m))
    print(f"mean length {m['mean_length']:.2f}  vocab used {m['vocab_used']}  "
          f"distinct {m['distinct_captions']:.3f}  copied from train {m['copied_from_train']:.3f}")


if __name__ == "__main__":
    main()
