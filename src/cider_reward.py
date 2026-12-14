"""CIDEr-D rewards for self-critical sequence training (src.scst).

The formula is pycocoevalcap's Cider scorer (the CIDEr that src.evaluate reports): tf-idf vectors of 1- to 4-grams,
clipped cosine similarity with each reference, a Gaussian length penalty (sigma 6), averaged over the n-gram orders
and the references, times 10. Two things differ, both for SCST:

- the document frequencies come from a fixed corpus, the training references (as in Rennie et al., 2017), instead of
  the images being scored;
- it is fast and small enough to score every sampled caption of every training step. pycocoevalcap keeps each n-gram
  as a tuple of strings; for the 566,747 training captions that table would take a large part of this machine's
  RAM. Here an n-gram is one integer (15 bits per word id, word ids from 1, so n-grams of different orders never
  collide), and the document frequencies are a sorted numpy array.

On the same corpus the scores equal pycocoevalcap's to floating-point precision (tests/test_scst.py). Like
pycocoevalcap, the length penalty measures a caption's length in bigrams, which differs from words only for
captions shorter than 2 words.
"""
from __future__ import annotations

import collections
import math

import numpy as np

BITS = 15                    # bits per word id in an n-gram code
MAX_WORD_ID = 2 ** BITS - 1


class CiderD:
    """CIDEr-D of captions against the references of their images, with document frequencies over all references.

    refs: {image_id: [reference captions]}, already tokenized (lowercase words separated by spaces, e.g. by
    src.data.clean_caption). Call with parallel lists of image ids and captions; an image id may repeat (several
    samples of one image).
    """

    def __init__(self, refs: dict[int, list[str]], n: int = 4, sigma: float = 6.0):
        if n * BITS > 63:
            raise ValueError(f"n-grams of {n} words do not fit in 63 bits")
        self.n, self.sigma = n, sigma
        self.word_ids: dict[str, int] = {}
        self.refs = {i: tuple(caps) for i, caps in refs.items()}
        per_image = []
        for caps in self.refs.values():
            codes = set()
            for c in caps:
                for order in self._ngrams(c):
                    codes.update(order)
            per_image.append(np.fromiter(codes, dtype=np.int64, count=len(codes)))
        self.df_codes, self.df_counts = np.unique(np.concatenate(per_image), return_counts=True)
        self.ref_len = math.log(len(self.refs))   # log of the number of images (documents)

    def _word_id(self, word: str) -> int:
        i = self.word_ids.get(word)
        if i is None:   # words first seen in a candidate (e.g. [UNK]) get new ids; they have no document frequency
            i = len(self.word_ids) + 1
            if i > MAX_WORD_ID:
                raise ValueError(f"more than {MAX_WORD_ID} distinct words")
            self.word_ids[word] = i
        return i

    def _ngrams(self, caption: str) -> list[list[int]]:
        """The caption's n-gram codes by order: [[1-grams], [2-grams], ...], with repeats."""
        ids = [self._word_id(w) for w in caption.split()]
        out = [[] for _ in range(self.n)]
        for i in range(len(ids)):
            code = 0
            for k in range(min(self.n, len(ids) - i)):
                code |= ids[i + k] << (BITS * k)
                out[k].append(code)
        return out

    def _idf(self, codes) -> dict[int, float]:
        """log(number of images) - log(max(1, document frequency)) for each code."""
        codes = np.fromiter(codes, dtype=np.int64)
        pos = np.searchsorted(self.df_codes, codes).clip(max=len(self.df_codes) - 1)
        df = np.where(self.df_codes[pos] == codes, self.df_counts[pos], 0)
        idf = self.ref_len - np.log(np.maximum(1.0, df))
        return dict(zip(codes.tolist(), idf.tolist()))

    def _vector(self, grams: list[list[int]], idf: dict[int, float]):
        vec, norm = [], []
        for order in grams:
            v = {g: tf * idf[g] for g, tf in collections.Counter(order).items()}
            vec.append(v)
            norm.append(math.sqrt(sum(x * x for x in v.values())))
        length = len(grams[1]) if self.n > 1 else 0   # pycocoevalcap's "n == 1" is the bigram order
        return vec, norm, length

    def __call__(self, image_ids: list[int], captions: list[str]) -> np.ndarray:
        if len(image_ids) != len(captions):
            raise ValueError("image_ids and captions differ in length")
        hyp = [self._ngrams(c) for c in captions]
        ref = {i: [self._ngrams(c) for c in self.refs[i]] for i in set(image_ids)}
        codes = {g for grams in hyp for order in grams for g in order}
        codes.update(g for gs in ref.values() for grams in gs for order in grams for g in order)
        idf = self._idf(codes)
        ref_vecs = {i: [self._vector(g, idf) for g in gs] for i, gs in ref.items()}
        scores = np.zeros(len(captions))
        for j, (image, grams) in enumerate(zip(image_ids, hyp)):
            vh, nh, lh = self._vector(grams, idf)
            total = 0.0
            for vr, nr, lr in ref_vecs[image]:
                penalty = math.exp(-((lh - lr) ** 2) / (2 * self.sigma ** 2))
                for k in range(self.n):
                    val = 0.0
                    for g, x in vh[k].items():
                        y = vr[k].get(g, 0.0)
                        val += min(x, y) * y
                    if nh[k] != 0 and nr[k] != 0:
                        val /= nh[k] * nr[k]
                    total += val * penalty
            scores[j] = total / self.n / len(ref_vecs[image]) * 10.0
        return scores
