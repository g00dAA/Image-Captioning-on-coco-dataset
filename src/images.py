"""Image loading, the 2024 augmentation and the frozen image backbones: InceptionV3 (notebook cells 18, 21, 23) and,
from Step 5, CLIP ViT-B/32.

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
from torchvision.transforms.v2 import InterpolationMode
from torchvision.transforms.v2 import functional as TF

IMAGE_SIZE = 299
CLIP_MODEL = "openai/clip-vit-base-patch32"
CLIP_REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"   # pinned Hugging Face commit (pytorch_model.bin, 605 MB)
CLIP_SIZE = 224
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def load_image(path, size: int = IMAGE_SIZE) -> torch.Tensor:
    """Cell 18: decode as RGB and resize to size x size (bilinear, no antialiasing, aspect ratio not kept), as
    tf.keras.layers.Resizing does. Returns float32 (3, size, size) with values in [0, 255]."""
    img = decode_image(read_file(str(path)), mode=ImageReadMode.RGB)
    return F.interpolate(img[None].float(), size=(size, size), mode="bilinear", align_corners=False,
                         antialias=False)[0]


def inception_preprocess(x: torch.Tensor) -> torch.Tensor:
    """keras.applications.inception_v3.preprocess_input: [0, 255] -> [-1, 1]."""
    return x / 127.5 - 1.0


def load_image_clip(path, size: int = CLIP_SIZE) -> torch.Tensor:
    """CLIP's preprocessing up to normalization, as transformers' CLIPImageProcessor does it: decode as RGB, resize the
    shorter side to size (bicubic, antialiased, aspect ratio kept), center-crop size x size. Returns uint8
    (3, size, size); clip_preprocess finishes on the GPU."""
    img = decode_image(read_file(str(path)), mode=ImageReadMode.RGB)
    img = TF.resize(img, size, interpolation=InterpolationMode.BICUBIC, antialias=True)
    top, left = (img.shape[1] - size) // 2, (img.shape[2] - size) // 2   # rounded down, as transformers does
    return img[:, top:top + size, left:left + size].contiguous()             # (torchvision's center_crop rounds)


def clip_preprocess(x: torch.Tensor) -> torch.Tensor:
    """uint8 [0, 255] -> [0, 1] -> normalized with CLIP's per-channel mean and std."""
    mean = torch.tensor(CLIP_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(CLIP_STD, device=x.device).view(1, 3, 1, 1)
    return (x.float() / 255.0 - mean) / std


class ImageDataset(Dataset):
    """Images by path (relative to root), each returned with an integer payload: a caption row or an image index.
    loader(path) decodes one image (load_image for InceptionV3, load_image_clip for CLIP)."""

    def __init__(self, root, paths: list[str], payload=None, loader=load_image):
        self.root, self.paths, self.loader = Path(root), paths, loader
        self.payload = payload if payload is not None else torch.arange(len(paths))

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.loader(self.root / self.paths[i]), self.payload[i]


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


class CLIPVisionFeatures(nn.Module):
    """Frozen CLIP ViT-B/32 vision tower (transformers' CLIPVisionModel, the pinned CLIP_REVISION). Input
    (B, 3, 224, 224) normalized by clip_preprocess; output (B, 50, 768): the last encoder layer's hidden states, the
    class token followed by the 7x7 patch grid in row-major order, before CLIP's final LayerNorm and projection (which
    only the pooled class token goes through)."""

    def __init__(self):
        super().__init__()
        from transformers import CLIPVisionModel
        from transformers.utils import logging as hf_logging
        verbosity = hf_logging.get_verbosity()
        hf_logging.set_verbosity_error()   # silence the load report listing the unused text-model weights
        try:
            self.model, info = CLIPVisionModel.from_pretrained(CLIP_MODEL, revision=CLIP_REVISION,
                                                               output_loading_info=True)
        finally:
            hf_logging.set_verbosity(verbosity)
        if info["missing_keys"]:
            raise RuntimeError(f"CLIP vision weights missing from the checkpoint: {info['missing_keys']}")
        self.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True):
        return super().train(False)  # always inference mode

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(pixel_values=x).last_hidden_state
