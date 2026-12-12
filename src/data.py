"""COCO captions with the Karpathy split: loading, caption cleaning and the word vocabulary.

The Karpathy split (dataset_coco.json, from Karpathy's caption_datasets.zip) is the standard COCO captioning split:
113,287 train images (82,783 from train2014 + 30,504 "restval" from val2014), 5,000 val and 5,000 test images
(both from val2014), with 5-7 reference captions per image.
"""
from __future__ import annotations

import collections
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

DATA_DIR = Path(os.environ.get("COCO_DIR", "data"))  # the repo's data/ symlink points to ~/data/coco
KARPATHY_FILE = "dataset_coco.json"
SPLITS = ("train", "val", "test")
START, END = "[start]", "[end]"


@dataclass(frozen=True)
class CocoImage:
    cocoid: int
    path: str                   # relative to the data dir, e.g. "val2014/COCO_val2014_000000391895.jpg"
    captions: tuple[str, ...]   # raw reference captions, as written by the annotators
    sentids: tuple[int, ...]    # Karpathy sentence ids of the captions, in the same order


def load_karpathy(data_dir: str | Path = DATA_DIR) -> dict[str, list[CocoImage]]:
    """The Karpathy split as {"train", "val", "test"} lists, in file order; "restval" images go to train."""
    with open(Path(data_dir) / KARPATHY_FILE) as f:
        images = json.load(f)["images"]
    out: dict[str, list[CocoImage]] = {s: [] for s in SPLITS}
    for im in images:
        split = "train" if im["split"] == "restval" else im["split"]
        out[split].append(CocoImage(cocoid=im["cocoid"], path=f"{im['filepath']}/{im['filename']}",
                                    captions=tuple(s["raw"] for s in im["sentences"]),
                                    sentids=tuple(s["sentid"] for s in im["sentences"])))
    return out


def references(images: list[CocoImage]) -> dict[int, list[str]]:
    """{cocoid: raw reference captions}, the input to src.evaluate.score_captions."""
    return {im.cocoid: list(im.captions) for im in images}


def clean_caption(text: str) -> str:
    """The 2024 notebook's preprocess() (cell 6) without the start/end tokens: lowercase, remove punctuation,
    collapse whitespace."""
    text = text.lower()
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def with_start_end(text: str) -> str:
    return f"{START} {text} {END}"


class Vocab:
    """Word vocabulary with the conventions of Keras TextVectorization(standardize=None): words are split on
    whitespace, index 0 is padding (""), index 1 is "[UNK]", the other words follow by descending count."""

    PAD, UNK = 0, 1

    def __init__(self, words: list[str]):
        assert words[:2] == ["", "[UNK]"], "index 0 must be padding and index 1 [UNK]"
        self.words = list(words)
        self.index = {w: i for i, w in enumerate(self.words)}

    @classmethod
    def build(cls, texts, max_size: int | None = None, min_count: int = 1) -> "Vocab":
        """max_size counts the padding and [UNK] entries, like TextVectorization's max_tokens.
        Ties in count are broken alphabetically (TextVectorization's tie order is an implementation detail)."""
        counts = collections.Counter(w for t in texts for w in t.split())
        ranked = sorted((w for w, c in counts.items() if c >= min_count), key=lambda w: (-counts[w], w))
        if max_size is not None:
            ranked = ranked[:max_size - 2]
        return cls(["", "[UNK]"] + ranked)

    def __len__(self) -> int:
        return len(self.words)

    def encode(self, text: str, length: int | None = None) -> list[int]:
        """Word ids; with length, truncate or pad with 0 to exactly that length (TextVectorization's
        output_sequence_length)."""
        ids = [self.index.get(w, self.UNK) for w in text.split()]
        if length is not None:
            ids = ids[:length] + [self.PAD] * max(0, length - len(ids))
        return ids

    def decode(self, ids) -> str:
        """Words up to (not including) the first [end] or padding; [start] tokens are dropped."""
        words = []
        for i in ids:
            w = self.words[int(i)]
            if w in (END, ""):
                break
            if w != START:
                words.append(w)
        return " ".join(words)

    def save(self, path) -> None:
        with open(path, "w") as f:
            json.dump(self.words, f)

    @classmethod
    def load(cls, path) -> "Vocab":
        with open(path) as f:
            return cls(json.load(f))
