"""Figure of test images with their reference captions and the generated caption(s), including failure cases.

    python -m src.qualitative --runs run_a --out outputs/run_a/qualitative_test.png
    python -m src.qualitative --runs run_a run_d --out results/qualitative.png   # compare two runs
    python -m src.qualitative --runs run_a run_d --decoding greedy beam5_lp0.5 --out results/qualitative.png

Images are picked by the per-image CIDEr of the *last* run listed (the best run, when comparing): some from the top
tenth, some from the middle and some from the bottom tenth (failure cases), with a fixed seed. Only Karpathy test
images are shown, never training images. `--decoding` takes one name for all runs or one per run (each run's
captions_test_<decoding>.json and per_image_test_<decoding>.json).
"""
from __future__ import annotations

import argparse
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from src.data import DATA_DIR, load_karpathy  # noqa: E402
from src.utils import OUTPUT_DIR, read_json  # noqa: E402


def pick_images(cider: dict[int, float], per_group: int, seed: int) -> list[tuple[str, int]]:
    """(group, image_id) pairs: per_group random images from the top 10%, middle 10% and bottom 10% by CIDEr."""
    ids = sorted(cider, key=lambda i: (cider[i], i), reverse=True)
    n, tenth = len(ids), max(1, len(ids) // 10)
    groups = {"high CIDEr": ids[:tenth], "median CIDEr": ids[n // 2 - tenth // 2: n // 2 + tenth // 2 + 1],
              "low CIDEr (failure)": ids[-tenth:]}
    rng = np.random.default_rng(seed)
    out = []
    for name, pool in groups.items():
        for i in rng.choice(len(pool), size=min(per_group, len(pool)), replace=False):
            out.append((name, pool[int(i)]))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--decoding", nargs="+", default=["greedy"],
                    help="captions_test_<decoding>.json: one name for all runs, or one per run")
    ap.add_argument("--labels", nargs="+", default=None, help="one label per run (default: the run names)")
    ap.add_argument("--per-group", type=int, default=3)
    ap.add_argument("--n-refs", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    labels = args.labels or args.runs
    if len(labels) != len(args.runs):
        ap.error("--labels needs one label per run")
    decodings = args.decoding * len(args.runs) if len(args.decoding) == 1 else args.decoding
    if len(decodings) != len(args.runs):
        ap.error("--decoding needs one name, or one per run")

    test = {im.cocoid: im for im in load_karpathy()["test"]}
    caps, cider = [], []
    for run, decoding in zip(args.runs, decodings):
        d = OUTPUT_DIR / run
        caps.append({it["image_id"]: it["caption"] for it in read_json(d / f"captions_test_{decoding}.json")})
        cider.append({int(k): v for k, v in read_json(d / f"per_image_test_{decoding}.json")["CIDEr"].items()})
    picks = pick_images(cider[-1], args.per_group, args.seed)

    cols = args.per_group
    fig, axes = plt.subplots(3, cols, figsize=(5.2 * cols, 3 * 5.4))
    for ax, (group, image_id) in zip(axes.flat, picks):
        im = test[image_id]
        ax.imshow(Image.open(DATA_DIR / im.path).convert("RGB"))
        ax.set_axis_off()
        lines = [f"{group}, image {image_id}"]
        for label, c, s in zip(labels, caps, cider):
            lines.append(f"{label} (CIDEr {s[image_id]:.2f}): {c[image_id]}")
        for r in im.captions[:args.n_refs]:
            lines.append(f"ref: {r.strip()}")
        text = "\n".join(textwrap.fill(line, 58) for line in lines)
        ax.set_title(text, fontsize=8.5, loc="left")
    fig.tight_layout()
    fig.savefig(args.out, dpi=110)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
