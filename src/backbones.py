"""Frozen image backbones, computed on the fly from the JPEGs (there is no disk space for a feature cache).

A backbone is the image loading done in the DataLoader workers, the preprocessing done on the GPU and the frozen
network, which maps a batch of images to grid features (B, tokens, dim).

inception_v3: the 2024 notebook's encoder, ported (src.images): JPEG -> 299x299 bilinear (no antialias) -> [-1, 1] ->
torchvision InceptionV3 (IMAGENET1K_V1) Mixed_7c, eval mode -> 64 x 2048. Run A computed exactly this at test time
(training added the 2024 augmentation before the network).

clip_vit_b32 (Step 5, Run D): JPEG -> shorter side 224 (bicubic, antialiased) -> center crop 224x224 -> CLIP mean/std ->
CLIP ViT-B/32 vision tower (openai/clip-vit-base-patch32 at a pinned revision), frozen -> last hidden state, 50 x 768
(class token + 7x7 patches).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn as nn

from src.data import DATA_DIR
from src.images import (CLIP_REVISION, CLIPVisionFeatures, ImageDataset, InceptionV3Features, clip_preprocess,
                        inception_preprocess, load_image_clip)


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
    "clip_vit_b32": f"transformers CLIPVisionModel openai/clip-vit-base-patch32 @ {CLIP_REVISION[:12]}, frozen, last "
                    "hidden state (class token + 7x7 patches, before the final LayerNorm); JPEG -> shorter side 224 "
                    "bicubic antialiased -> center crop 224 -> CLIP mean/std",
}


def get_backbone(name: str, device=None, data_dir=DATA_DIR) -> Backbone:
    if name == "inception_v3":
        module = InceptionV3Features()
        return Backbone(name, DESCRIPTIONS[name], 64, 2048, module.to(device) if device else module,
                        inception_preprocess, lambda paths, payload=None: ImageDataset(data_dir, paths, payload))
    if name == "clip_vit_b32":
        module = CLIPVisionFeatures()
        return Backbone(name, DESCRIPTIONS[name], 50, 768, module.to(device) if device else module, clip_preprocess,
                        lambda paths, payload=None: ImageDataset(data_dir, paths, payload, loader=load_image_clip))
    raise ValueError(f"unknown backbone {name!r}; known: {sorted(DESCRIPTIONS)}")
