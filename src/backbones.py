"""Frozen image backbones, computed on the fly from the JPEGs (there is no disk space for a feature cache).

A backbone is the image loading done in the DataLoader workers, the preprocessing done on the GPU and the frozen
network, which maps a batch of images to grid features (B, tokens, dim).

inception_v3: the 2024 notebook's encoder, ported (src.images): JPEG -> 299x299 bilinear (no antialias) -> [-1, 1] ->
torchvision InceptionV3 (IMAGENET1K_V1) Mixed_7c, eval mode -> 64 x 2048. Run A computed exactly this at test time
(training added the 2024 augmentation before the network).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn as nn

from src.data import DATA_DIR
from src.images import ImageDataset, InceptionV3Features, inception_preprocess


@dataclass
class Backbone:
    name: str
    description: str
    tokens: int
    dim: int
    module: nn.Module                                   # frozen, eval mode; (B, 3, H, W) -> (B, tokens, dim)
    preprocess: Callable[[torch.Tensor], torch.Tensor]  # on the GPU, applied to what the dataset returns
    dataset: Callable[..., torch.utils.data.Dataset]    # dataset(paths, payload=None) -> items (image, payload)

    @torch.no_grad()
    def __call__(self, images: torch.Tensor) -> torch.Tensor:
        return self.module(self.preprocess(images))


DESCRIPTIONS = {
    "inception_v3": "torchvision inception_v3 IMAGENET1K_V1, frozen, eval mode, Mixed_7c 8x8 grid; "
                    "JPEG -> 299x299 bilinear (no antialias) -> [-1, 1]",
}


def get_backbone(name: str, device=None, data_dir=DATA_DIR) -> Backbone:
    if name == "inception_v3":
        module = InceptionV3Features()
        return Backbone(name, DESCRIPTIONS[name], 64, 2048, module.to(device) if device else module,
                        inception_preprocess, lambda paths, payload=None: ImageDataset(data_dir, paths, payload))
    raise ValueError(f"unknown backbone {name!r}; known: {sorted(DESCRIPTIONS)}")
