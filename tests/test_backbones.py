"""The CLIP backbone (Step 5) against transformers' own CLIP pipeline, on real COCO images.

Skipped when the COCO images or the pinned CLIP checkpoint are not on this machine."""
import glob

import pytest
import torch

import src  # noqa: F401  (switches off torch's JIT-compiled kernels; see src/__init__.py)
from src.backbones import get_backbone
from src.data import DATA_DIR
from src.images import CLIP_MODEL, CLIP_REVISION, ImageDataset, clip_preprocess, load_image_clip

IMAGES = sorted(glob.glob(str(DATA_DIR / "val2014" / "*.jpg")))[:8]


def clip_cached() -> bool:
    from huggingface_hub import try_to_load_from_cache
    return isinstance(try_to_load_from_cache(CLIP_MODEL, "pytorch_model.bin", revision=CLIP_REVISION), str)


needs_clip = pytest.mark.skipif(not IMAGES or not clip_cached(), reason="needs COCO val2014 images and the CLIP checkpoint")


def reference_pixels(paths):
    """transformers' CLIPImageProcessor on the same decoded images."""
    from torchvision.io import ImageReadMode, decode_image, read_file
    from transformers import CLIPImageProcessor
    proc = CLIPImageProcessor.from_pretrained(CLIP_MODEL, revision=CLIP_REVISION)
    return torch.cat([proc(images=decode_image(read_file(p), mode=ImageReadMode.RGB), return_tensors="pt").pixel_values
                      for p in paths])


@needs_clip
def test_clip_preprocessing_matches_transformers():
    # The images include odd leftover widths (e.g. 478x640 -> 224x299), where the crop offset's rounding matters.
    ds = ImageDataset(DATA_DIR, [p[len(str(DATA_DIR)) + 1:] for p in IMAGES], loader=load_image_clip)
    raw = torch.stack([ds[i][0] for i in range(len(ds))])
    assert raw.dtype == torch.uint8 and raw.shape == (len(IMAGES), 3, 224, 224)
    torch.testing.assert_close(clip_preprocess(raw), reference_pixels(IMAGES), atol=1e-5, rtol=0)


@needs_clip
def test_clip_backbone_matches_transformers_and_stays_frozen():
    from transformers import CLIPVisionModel
    bb = get_backbone("clip_vit_b32")
    bb.module.train()                                     # must stay in inference mode
    assert not bb.module.training and not bb.module.model.training
    assert not any(p.requires_grad for p in bb.module.parameters())
    paths = IMAGES[:4]
    feats = bb(torch.stack([load_image_clip(p) for p in paths]))
    assert feats.shape == (len(paths), bb.tokens, bb.dim) == (4, 50, 768)
    ref_model = CLIPVisionModel.from_pretrained(CLIP_MODEL, revision=CLIP_REVISION).eval()
    with torch.no_grad():
        ref = ref_model(pixel_values=reference_pixels(paths)).last_hidden_state
    torch.testing.assert_close(feats, ref, atol=1e-4, rtol=1e-4)
