import math

import pytest

from src.train import lr_factor


def test_lr_factor_constant_is_run_b():
    assert all(lr_factor(s, 0, 1000, "constant") == 1.0 for s in (0, 10, 999, 5000))


def test_lr_factor_warmup_then_cosine():
    warm, total = 100, 1100
    assert lr_factor(0, warm, total, "cosine") == pytest.approx(0.01)
    assert lr_factor(99, warm, total, "cosine") == pytest.approx(1.0)
    assert lr_factor(100, warm, total, "cosine") == pytest.approx(1.0)
    assert lr_factor(600, warm, total, "cosine") == pytest.approx(0.5)
    assert lr_factor(1100, warm, total, "cosine") == pytest.approx(0.0, abs=1e-12)
    assert lr_factor(5000, warm, total, "cosine") == pytest.approx(0.0, abs=1e-12)   # stays at 0 past the end
    assert lr_factor(50, warm, total, "constant") == pytest.approx(0.51)
    assert not math.isnan(lr_factor(0, 0, 0, "cosine"))


def test_epoch_captions_draws_k_different_own_captions():
    import numpy as np
    import torch

    from src.train import epoch_captions
    # image i, caption j is encoded as the row [10 * i + j + 1, 0]; image 1 has 7 captions, the others 5
    counts = torch.tensor([5, 7, 5])
    caps = torch.zeros(3, 7, 2, dtype=torch.long)
    for i, n in enumerate(counts.tolist()):
        for j in range(n):
            caps[i, j, 0] = 10 * i + j + 1
    rng = np.random.default_rng(0)
    draws = [epoch_captions(caps, counts, 5, rng) for _ in range(3)]
    for d in draws:
        assert d.shape == (3, 5, 2)
        for i in range(3):
            got = d[i, :, 0].tolist()
            assert len(set(got)) == 5 and all(10 * i < c <= 10 * i + counts[i] for c in got)
        assert sorted(d[0, :, 0].tolist()) == [1, 2, 3, 4, 5]          # all 5 captions of a 5-caption image
    assert not all(torch.equal(draws[0], d) for d in draws[1:])          # a new order every epoch
    with pytest.raises(ValueError):
        epoch_captions(caps, counts, 6, rng)


def test_epoch_sampler_depends_only_on_seed_and_epoch():
    from src.train import EpochSampler
    a, b = EpochSampler(50, seed=42), EpochSampler(50, seed=42)
    orders = []
    for epoch in (1, 2, 3):
        a.set_epoch(epoch)
        orders.append(list(a))
        assert sorted(orders[-1]) == list(range(50)) and len(a) == 50
    assert len({tuple(o) for o in orders}) == 3                  # a new order every epoch
    b.set_epoch(2)                                               # a fresh sampler (a resumed run) jumping to epoch 2
    assert list(b) == orders[1] and list(b) == orders[1]         # same order, and iterating again repeats it
    c = EpochSampler(50, seed=7)
    c.set_epoch(2)
    assert list(c) != orders[1]


def test_changed_args_ignores_only_harmless_arguments():
    from src.train import changed_args
    saved = {"lr": 1e-3, "epochs": 20, "num_workers": 6, "resume": False, "stop_after_epoch": 1}
    assert changed_args(saved, {**saved, "num_workers": 2, "resume": True, "stop_after_epoch": None}) == {}
    assert changed_args(saved, {**saved, "lr": 5e-4}) == {"lr": (1e-3, 5e-4)}
    assert changed_args(saved, {**saved, "label_smoothing": 0.1}) == {"label_smoothing": (None, 0.1)}


def test_atomic_save_replaces_whole_or_not_at_all(tmp_path):
    import torch

    from src.train import atomic_save
    path = tmp_path / "last.pt"
    atomic_save({"epoch": 1, "w": torch.ones(3)}, path)
    atomic_save({"epoch": 2, "w": torch.zeros(3)}, path)
    assert torch.load(path)["epoch"] == 2
    with pytest.raises(Exception):
        atomic_save({"epoch": 3, "f": lambda: None}, path)       # cannot be pickled: fails mid-save
    assert torch.load(path)["epoch"] == 2                        # the previous file is intact
    assert sorted(p.name for p in tmp_path.iterdir()) == ["last.pt"]   # no temporary file left behind
