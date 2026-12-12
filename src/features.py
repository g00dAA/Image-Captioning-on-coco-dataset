"""Cached image features: one memory-mapped fp16 array per backbone, with rows for every Karpathy image.

Layout of features/<name>/ (features/ is a symlink to ~/data/coco-features on the Linux side):
    feats.npy      (N, tokens, dim) float16, written with np.lib.format.open_memmap
    index.json     {"cocoids": [...], "backbone": ..., "shape": [...]}: row i holds image cocoids[i]
    row_sums.npy   (N,) float64 sum of each row as written, to detect rows lost or corrupted on disk
    done           written last, once every row is in place and verified

WSL has about 5 GB of RAM, so the array is never loaded whole: rows are read from the memory map on demand.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from src.utils import read_json

FEATURE_DIR = Path(os.environ.get("FEATURE_DIR", "features"))


class FeatureStore:
    def __init__(self, name: str, root: str | Path = FEATURE_DIR):
        self.dir = Path(root) / name
        if not (self.dir / "done").exists():
            raise FileNotFoundError(f"{self.dir} is missing or incomplete (no 'done' marker): run src.extract_features")
        meta = read_json(self.dir / "index.json")
        self.backbone = meta["backbone"]
        self.row = {int(c): i for i, c in enumerate(meta["cocoids"])}
        self._feats = None  # opened lazily, so that each DataLoader worker maps the file itself

    @property
    def feats(self) -> np.ndarray:
        if self._feats is None:
            self._feats = np.load(self.dir / "feats.npy", mmap_mode="r")
        return self._feats

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self.feats.shape)

    def get(self, cocoids) -> torch.Tensor:
        """float16 tensor (len(cocoids), tokens, dim). Rows are read in file order, then put back in input order."""
        rows = np.array([self.row[int(c)] for c in cocoids])
        order = np.argsort(rows)
        out = np.empty((len(rows),) + self.feats.shape[1:], dtype=np.float16)
        out[order] = self.feats[rows[order]]
        return torch.from_numpy(out)

    def __getstate__(self):  # do not pickle an open memory map into DataLoader workers
        state = dict(self.__dict__)
        state["_feats"] = None
        return state


class ImageFeatureDataset(Dataset):
    """Item i: the cached features of image cocoids[i] and payload[i] (a caption row or an image index)."""

    def __init__(self, store: FeatureStore, cocoids: list[int], payload=None):
        self.store, self.cocoids = store, list(cocoids)
        self.payload = payload if payload is not None else torch.arange(len(self.cocoids))

    def __len__(self):
        return len(self.cocoids)

    def __getitem__(self, i):
        return torch.from_numpy(np.array(self.store.feats[self.store.row[self.cocoids[i]]])), self.payload[i]
