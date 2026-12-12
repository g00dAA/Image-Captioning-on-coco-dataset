"""Image loading, the 2024 augmentation and the frozen InceptionV3 backbone (notebook cells 18, 21, 23).

The backbone is torchvision's ImageNet InceptionV3 (IMAGENET1K_V1, ported from TensorFlow). The notebook used the
Keras InceptionV3 ImageNet weights: same architecture, same 299x299 input in [-1, 1], same 8x8x2048 "mixed10"
output, but a separately distributed checkpoint, so the features are not bit-identical.
"""
from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from torchvision.io import ImageReadMode, decode_image, read_file
from torchvision.models import Inception_V3_Weights, inception_v3

IMAGE_SIZE = 299


def load_image(path, size: int = IMAGE_SIZE) -> torch.Tensor:
    """Cell 18: decode as RGB and resize to size x size (bilinear, no antialiasing, aspect ratio not kept), as
    tf.keras.layers.Resizing does. Returns float32 (3, size, size) with values in [0, 255]."""
    img = decode_image(read_file(str(path)), mode=ImageReadMode.RGB)
    return F.interpolate(img[None].float(), size=(size, size), mode="bilinear", align_corners=False,
                         antialias=False)[0]


def inception_preprocess(x: torch.Tensor) -> torch.Tensor:
    """keras.applications.inception_v3.preprocess_input: [0, 255] -> [-1, 1]."""
    return x / 127.5 - 1.0


class ImageDataset(Dataset):
    """Images by path (relative to root), each returned with an integer payload: a caption row or an image index."""

    def __init__(self, root, paths: list[str], payload=None):
        self.root, self.paths = Path(root), paths
        self.payload = payload if payload is not None else torch.arange(len(paths))

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return load_image(self.root / self.paths[i]), self.payload[i]


class Augment2024(nn.Module):
    """Cell 21, applied to the preprocessed [-1, 1] batch on the GPU, per image:
    RandomFlip("horizontal") (p = 0.5), RandomRotation(0.2) (angle uniform in +-0.2 * 360 = +-72 degrees, bilinear,
    reflect fill) and RandomContrast(0.3) (factor uniform in [0.7, 1.3] around each channel's mean, no clipping)."""

    def __init__(self, rotation: float = 0.2, contrast: float = 0.3):
        super().__init__()
        self.rotation, self.contrast = rotation, contrast

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        flip = torch.rand(B, device=x.device) < 0.5
        x = torch.where(flip[:, None, None, None], x.flip(-1), x)
        angle = (torch.rand(B, device=x.device) * 2 - 1) * self.rotation * 2 * math.pi
        cos, sin = angle.cos(), angle.sin()
        zero = torch.zeros_like(cos)
        theta = torch.stack([torch.stack([cos, -sin, zero], 1), torch.stack([sin, cos, zero], 1)], 1)
        grid = F.affine_grid(theta, list(x.shape), align_corners=False)
        x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
        factor = 1 + (torch.rand(B, 1, 1, 1, device=x.device) * 2 - 1) * self.contrast
        mean = x.mean(dim=(2, 3), keepdim=True)
        return (x - mean) * factor + mean


class InceptionV3Features(nn.Module):
    """Frozen InceptionV3 up to Mixed_7c ("mixed10" in Keras), in inference mode (BatchNorm uses its running
    statistics). Input (B, 3, 299, 299) in [-1, 1]; output (B, 64, 2048), the 8x8 grid in row-major order."""

    def __init__(self):
        super().__init__()
        net = inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1, aux_logits=True, transform_input=False)
        self.layers = nn.Sequential(
            net.Conv2d_1a_3x3, net.Conv2d_2a_3x3, net.Conv2d_2b_3x3, net.maxpool1,
            net.Conv2d_3b_1x1, net.Conv2d_4a_3x3, net.maxpool2,
            net.Mixed_5b, net.Mixed_5c, net.Mixed_5d, net.Mixed_6a, net.Mixed_6b, net.Mixed_6c, net.Mixed_6d,
            net.Mixed_6e, net.Mixed_7a, net.Mixed_7b, net.Mixed_7c,
        )
        self.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True):
        return super().train(False)  # always inference mode

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x).flatten(2).transpose(1, 2)
