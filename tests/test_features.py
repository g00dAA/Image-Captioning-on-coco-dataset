"""Feature cache round trip, Run B caption encoding and the qualitative-figure picker (no GPU needed)."""
import numpy as np
import pytest
import torch

from src.data import CocoImage, Vocab, with_start_end
from src.extract_features import row_sums, verify
from src.features import FeatureStore, ImageFeatureDataset
from src.qualitative import pick_images
from src.train import encode_captions
from src.utils import write_json


def make_cache(root, cocoids, tokens=4, dim=3, done=True):
    d = root / "toy"
    d.mkdir(parents=True)
    feats = np.lib.format.open_memmap(d / "feats.npy", mode="w+", dtype=np.float16, shape=(len(cocoids), tokens, dim))
    feats[:] = np.arange(feats.size, dtype=np.float16).reshape(feats.shape) / 7
    feats.flush()
    np.save(d / "row_sums.npy", row_sums(np.asarray(feats)))
    write_json(d / "index.json", {"backbone": "toy", "cocoids": cocoids, "shape": list(feats.shape)})
    if done:
        write_json(d / "done", {})
    return d, np.asarray(feats).copy()


def test_feature_store_returns_rows_by_cocoid(tmp_path):
    _, feats = make_cache(tmp_path, [30, 10, 20])
    store = FeatureStore("toy", root=tmp_path)
    assert store.shape == (3, 4, 3)
    got = store.get([20, 30, 20])                    # unsorted, repeated
    assert got.dtype == torch.float16
    assert np.array_equal(got.numpy(), feats[[2, 0, 2]])
    ds = ImageFeatureDataset(store, [10, 30])
    x, i = ds[0]
    assert np.array_equal(x.numpy(), feats[1]) and int(i) == 0


def test_feature_store_refuses_incomplete_cache(tmp_path):
    make_cache(tmp_path, [1, 2], done=False)
    with pytest.raises(FileNotFoundError):
        FeatureStore("toy", root=tmp_path)


def test_verify_catches_a_changed_row(tmp_path):
    d, _ = make_cache(tmp_path, [1, 2, 3])
    verify(d)
    feats = np.load(d / "feats.npy", mmap_mode="r+")
    feats[1, 0, 0] += 1
    feats.flush()
    with pytest.raises(RuntimeError, match="row 1"):
        verify(d)


def test_encode_captions_truncates_but_keeps_end():
    images = [CocoImage(1, "a.jpg", ("A dog runs on the beach.", "A dog."), (0, 1)),
              CocoImage(2, "b.jpg", ("A cat.",), (2,))]
    vocab = Vocab.build([with_start_end("a dog runs on the beach"), with_start_end("a cat")])
    caps, counts = encode_captions(images, vocab, max_words=3)
    assert caps.shape == (2, 2, 5) and counts.tolist() == [2, 1]
    assert vocab.decode(caps[0, 0].tolist()) == "a dog runs"
    assert caps[0, 0, -1].item() == vocab.index["[end]"]      # cut to 3 words, [end] kept
    assert caps[1, 1].eq(0).all()                              # missing caption slot is all padding


def test_pick_images_groups():
    cider = {i: float(i) for i in range(100)}
    picks = pick_images(cider, per_group=3, seed=0)
    groups = {}
    for g, i in picks:
        groups.setdefault(g, []).append(i)
    assert all(i >= 90 for i in groups["high CIDEr"])
    assert all(i < 10 for i in groups["low CIDEr (failure)"])
    assert all(40 <= i <= 60 for i in groups["median CIDEr"])
    assert pick_images(cider, 3, 0) == picks
