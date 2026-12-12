"""The PyTorch port must match the Keras model of the 2024 notebook in structure and size."""
import torch

from src.data import Vocab
from src.decode import greedy_decode
from src.models.keras2024 import CaptionModel2024, KerasMHA


def keras_mha_params(query_dim, heads, key_dim, kv_dim=None):
    kv_dim = kv_dim or query_dim
    inner = heads * key_dim
    return (query_dim * inner + inner) + 2 * (kv_dim * inner + inner) + (inner * query_dim + query_dim)


def test_parameter_count_matches_keras():
    m = CaptionModel2024(vocab_size=10000)
    enc = sum(p.numel() for p in m.encoder.parameters())
    dec = sum(p.numel() for p in m.decoder.parameters())
    # Keras: LayerNorm(2048) + Dense(2048->256) + MHA(1 head, key_dim 256) + LayerNorm(256)
    assert enc == 2 * 2048 + (2048 * 256 + 256) + keras_mha_params(256, 1, 256) + 2 * 256 == 792_320
    # Keras: Embedding(10000, 256) + Embedding(40, 256) + 2 x MHA(8 heads, key_dim 256) + 3 x LayerNorm(256)
    #        + Dense(256->256) x 2 + Dense(256->10000)
    assert dec == (10000 * 256 + 40 * 256 + 2 * keras_mha_params(256, 8, 256) + 3 * 2 * 256
                   + 2 * (256 * 256 + 256) + (256 * 10000 + 10000)) == 9_480_464


def test_keras_mha_heads_have_full_key_dim():
    mha = KerasMHA(256, num_heads=8, key_dim=256)
    assert mha.q.out_features == 2048 and mha.o.in_features == 2048


def test_decoder_is_causal_and_ignores_padding():
    torch.manual_seed(0)
    m = CaptionModel2024(vocab_size=50, max_len=12).eval()
    feats = torch.randn(2, 64, 2048)
    ids = torch.randint(2, 50, (2, 11))
    mem = m.encode(feats)
    full = m.decode_step_logits(ids, mem)
    changed = ids.clone()
    changed[:, 6:] = torch.randint(2, 50, (2, 5))
    out = m.decode_step_logits(changed, mem)
    assert torch.allclose(full[:, :6], out[:, :6], atol=1e-5)
    assert not torch.allclose(full[:, 6:], out[:, 6:], atol=1e-5)
    # Padding after the prefix does not change the prefix's predictions (the notebook fed padded inputs).
    padded = torch.cat([ids[:, :4], torch.zeros(2, 7, dtype=torch.long)], 1)
    assert torch.allclose(m.decode_step_logits(ids[:, :4], mem), m.decode_step_logits(padded, mem)[:, :4], atol=1e-5)


def test_loss_masks_padding_and_greedy_runs():
    torch.manual_seed(0)
    vocab = Vocab.build(["[start] a dog runs [end]", "[start] a cat sits [end]"])
    m = CaptionModel2024(vocab_size=len(vocab), max_len=8)
    caps = torch.tensor([vocab.encode("[start] a dog runs [end]", 8), vocab.encode("[start] a cat [end]", 8)])
    loss, acc = m.loss_and_accuracy(torch.randn(2, 64, 2048), caps)
    assert loss.item() > 0 and 0 <= acc.item() <= 1
    loss.backward()
    out = greedy_decode(m.eval(), torch.randn(3, 64, 2048), vocab, max_len=8)
    assert len(out) == 3 and all(len(c.split()) <= 7 for c in out)
