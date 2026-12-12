"""The C4 model has the same interface and masking behaviour as the 2024 port."""
import torch

from src.data import Vocab
from src.decode import beam_search, greedy_decode
from src.models.transformer import CaptionTransformer


def small(vocab_size=50, max_len=12, **kw):
    torch.manual_seed(0)
    return CaptionTransformer(vocab_size, feat_dim=16, feat_tokens=5, d_model=32, num_heads=4, enc_layers=2,
                              dec_layers=2, ffn_dim=64, max_len=max_len, **kw).eval()


def test_decoder_is_causal_and_ignores_padding():
    m = small()
    mem = m.encode(torch.randn(2, 5, 16))
    ids = torch.randint(2, 50, (2, 11))
    full = m.decode_step_logits(ids, mem)
    changed = ids.clone()
    changed[:, 6:] = torch.randint(2, 50, (2, 5))
    out = m.decode_step_logits(changed, mem)
    assert torch.allclose(full[:, :6], out[:, :6], atol=1e-5)
    assert not torch.allclose(full[:, 6:], out[:, 6:], atol=1e-5)
    padded = torch.cat([ids[:, :4], torch.zeros(2, 7, dtype=torch.long)], 1)
    assert torch.allclose(m.decode_step_logits(ids[:, :4], mem), m.decode_step_logits(padded, mem)[:, :4], atol=1e-5)


def test_loss_backward_tied_weights_and_decoding():
    vocab = Vocab.build(["[start] a dog runs [end]", "[start] a cat sits [end]"])
    m = small(len(vocab), max_len=8).train()
    assert m.out.weight is m.token_embeddings.weight
    caps = torch.tensor([vocab.encode("[start] a dog runs [end]", 8), vocab.encode("[start] a cat [end]", 8)])
    loss, acc = m.loss_and_accuracy(torch.randn(2, 5, 16), caps, label_smoothing=0.1)
    loss.backward()
    assert loss.item() > 0 and 0 <= acc.item() <= 1 and m.feat_proj.weight.grad is not None
    m.eval()
    feats = torch.randn(3, 5, 16)
    g = greedy_decode(m, feats, vocab, 8)
    assert len(g) == 3 and all(len(c.split()) <= 7 for c in g)
    assert len(beam_search(m, feats, vocab, 8, beam_size=3, length_penalty=0.5)) == 3
    assert small(len(vocab), tie_embeddings=False).out.weight is not small(len(vocab)).token_embeddings.weight
