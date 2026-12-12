"""Beam search: size 1 is greedy decoding, and a beam wide enough to keep every caption finds the exact best one."""
import itertools

import torch

from src.data import END, START, Vocab
from src.decode import beam_search, greedy_decode
from src.models.keras2024 import CaptionModel2024


def toy_model(vocab, max_len, seed=0):
    torch.manual_seed(seed)
    m = CaptionModel2024(vocab_size=len(vocab), feat_dim=16, embed_dim=32, units=32, decoder_heads=2,
                         max_len=max_len).eval()
    with torch.no_grad():  # greedy decoding (2024) may pick padding or [start]; beam search never does
        m.decoder.out.bias[Vocab.PAD] = -1e4
        m.decoder.out.bias[vocab.index[START]] = -1e4
        m.decoder.out.weight.mul_(8)  # sharper, more varied predictions than at init
    return m


def test_beam_size_one_is_greedy():
    vocab = Vocab.build(["[start] a b c d e f g [end]"])
    m = toy_model(vocab, max_len=8)
    feats = torch.randn(6, 5, 16)
    assert beam_search(m, feats, vocab, 8, beam_size=1) == greedy_decode(m, feats, vocab, 8)


def caption_logprob(m, memory, vocab, words):
    ids = [vocab.index[START]] + [vocab.index[w] for w in words]
    logits = m.decode_step_logits(torch.tensor([ids]), memory)[0].log_softmax(-1)
    return sum(logits[i, t].item() for i, t in enumerate(ids[1:]))


def test_wide_beam_finds_the_exact_best_caption():
    vocab = Vocab.build(["[start] a b [end]"])          # pad, unk, [end], [start], a, b
    max_len = 4                                          # up to 3 generated tokens
    m = toy_model(vocab, max_len, seed=1)
    allowed = [w for w in vocab.words if w not in ("", START)]
    for k in range(4):
        feats = torch.randn(1, 5, 16, generator=torch.Generator().manual_seed(k))
        memory = m.encode(feats)
        best, best_lp = None, float("-inf")
        for n in range(1, max_len):                      # every caption: ends at [end] or after 3 tokens
            for seq in itertools.product(allowed, repeat=n):
                if END in seq[:-1] or (n < max_len - 1 and seq[-1] != END):
                    continue
                lp = caption_logprob(m, memory, vocab, seq)
                if lp > best_lp:
                    best, best_lp = seq, lp
        expected = " ".join(w for w in best if w != END)
        assert beam_search(m, feats, vocab, max_len, beam_size=len(allowed) ** 3) == [expected]


def test_beam_is_batched_independently():
    vocab = Vocab.build(["[start] a b c d e f g [end]"])
    m = toy_model(vocab, max_len=8, seed=2)
    feats = torch.randn(5, 5, 16)
    together = beam_search(m, feats, vocab, 8, beam_size=3, length_penalty=0.7)
    alone = [beam_search(m, feats[i:i + 1], vocab, 8, beam_size=3, length_penalty=0.7)[0] for i in range(5)]
    assert together == alone
