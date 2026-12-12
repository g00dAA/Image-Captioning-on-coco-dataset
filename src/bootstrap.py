"""Paired bootstrap over test images on a per-image metric (default: CIDEr).

    python -m src.bootstrap outputs/run_a/per_image_test_greedy.json outputs/run_b/per_image_test_greedy.json

Prints both means with 95% percentile CIs and the mean difference (second minus first) with its paired CI: the same
resampled images are used for both runs. CIDEr's document frequencies come from the test references, which are the
same for every run, so per-image CIDEr is comparable across runs and its mean equals the corpus CIDEr.
Same procedure as the Brain Tumor follow-up (10,000 resamples, percentile intervals).
"""
from __future__ import annotations

import argparse

import numpy as np

from src.utils import read_json


def bootstrap_ci(values, n_boot: int = 10000, seed: int = 0, level: float = 0.95) -> tuple[float, float]:
    """Percentile bootstrap interval of the mean."""
    v = np.asarray(values, dtype=float)
    idx = np.random.default_rng(seed).integers(0, len(v), size=(n_boot, len(v)))
    means = v[idx].mean(axis=1)
    a = (1 - level) / 2 * 100
    return float(np.percentile(means, a)), float(np.percentile(means, 100 - a))


def paired_bootstrap(a: dict, b: dict, n_boot: int = 10000, seed: int = 0) -> dict:
    """Compare per-image scores a and b ({image_id: score}, same images). The difference is b minus a."""
    if set(a) != set(b):
        raise ValueError("the two runs were scored on different images")
    keys = sorted(a)
    va = np.array([a[k] for k in keys], dtype=float)
    vb = np.array([b[k] for k in keys], dtype=float)
    d = vb - va
    idx = np.random.default_rng(seed).integers(0, len(d), size=(n_boot, len(d)))
    boot = d[idx].mean(axis=1)
    return {
        "n_images": len(keys),
        "mean_a": float(va.mean()), "ci_a": bootstrap_ci(va, n_boot, seed),
        "mean_b": float(vb.mean()), "ci_b": bootstrap_ci(vb, n_boot, seed),
        "diff": float(d.mean()), "ci_diff": (float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))),
        "share_b_not_better": float((boot <= 0).mean()),  # one-sided bootstrap p-value for "b > a"
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("per_image_a")
    ap.add_argument("per_image_b")
    ap.add_argument("--metric", default="CIDEr")
    ap.add_argument("--n-boot", type=int, default=10000)
    args = ap.parse_args()
    a = read_json(args.per_image_a)[args.metric]
    b = read_json(args.per_image_b)[args.metric]
    r = paired_bootstrap(a, b, args.n_boot)
    print(f"{args.metric} on {r['n_images']} images, 95% percentile bootstrap ({args.n_boot} resamples)")
    print(f"  A {r['mean_a']:.4f} [{r['ci_a'][0]:.4f}, {r['ci_a'][1]:.4f}]  {args.per_image_a}")
    print(f"  B {r['mean_b']:.4f} [{r['ci_b'][0]:.4f}, {r['ci_b'][1]:.4f}]  {args.per_image_b}")
    print(f"  B - A {r['diff']:+.4f} [{r['ci_diff'][0]:+.4f}, {r['ci_diff'][1]:+.4f}]  "
          f"(share of resamples with B <= A: {r['share_b_not_better']:.4f})")


if __name__ == "__main__":
    main()
