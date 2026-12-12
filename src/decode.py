"""Caption decoding. Greedy decoding reproduces the notebook's generate_caption (cell 35), batched."""
from __future__ import annotations

import torch

from src.data import END, START, Vocab


@torch.no_grad()
def greedy_decode(model, feats: torch.Tensor, vocab: Vocab, max_len: int) -> list[str]:
    """Up to max_len - 1 words per image, stopping at [end] (or padding). With a causal decoder the prediction
    at step i depends only on tokens 0..i, so feeding the prefix is the same as the notebook's padded input."""
    memory = model.encode(feats)
    B, steps = feats.shape[0], max_len - 1
    tokens = torch.full((B, 1), vocab.index[START], dtype=torch.long, device=feats.device)
    finished = torch.zeros(B, dtype=torch.bool, device=feats.device)
    end_id = vocab.index[END]
    for _ in range(steps):
        nxt = model.decode_step_logits(tokens, memory)[:, -1].argmax(-1)
        nxt = torch.where(finished, torch.zeros_like(nxt), nxt)
        tokens = torch.cat([tokens, nxt[:, None]], dim=1)
        finished |= (nxt == end_id) | (nxt == Vocab.PAD)
        if finished.all():
            break
    return [vocab.decode(row) for row in tokens.tolist()]


@torch.no_grad()
def beam_search(model, feats: torch.Tensor, vocab: Vocab, max_len: int, beam_size: int = 3,
                length_penalty: float = 0.0) -> list[str]:
    """Batched beam search. Each image keeps beam_size partial captions, ranked by the sum of their token
    log-probabilities; padding and [start] are never generated. A caption is finished at [end] or after max_len - 1
    tokens. The best finished caption is chosen by score / length ** length_penalty, where length counts the
    generated tokens including [end] (0 = no normalization). beam_size 1 is greedy decoding."""
    memory = model.encode(feats)
    B, K, V, steps = feats.shape[0], beam_size, len(vocab), max_len - 1
    start, end, pad = vocab.index[START], vocab.index[END], Vocab.PAD
    dev = feats.device
    memory = memory.repeat_interleave(K, dim=0)                       # (B*K, N, D), beams of an image together
    tokens = torch.full((B * K, 1), start, dtype=torch.long, device=dev)
    scores = torch.full((B, K), float("-inf"), device=dev)
    scores[:, 0] = 0.0                                                # all beams start as the same empty caption
    finished = torch.zeros(B, K, dtype=torch.bool, device=dev)
    lengths = torch.zeros(B, K, device=dev)
    for _ in range(steps):
        logp = model.decode_step_logits(tokens, memory)[:, -1].float().log_softmax(-1).view(B, K, V)
        logp[..., pad] = float("-inf")
        logp[..., start] = float("-inf")
        # a finished caption can only be extended with padding, at no cost, so it keeps its score
        done_row = torch.full((V,), float("-inf"), device=dev)
        done_row[pad] = 0.0
        logp = torch.where(finished[..., None], done_row, logp)
        cand = (scores[..., None] + logp).view(B, K * V)
        scores, flat = cand.topk(K, dim=-1)                           # (B, K)
        beam, tok = flat // V, flat % V
        rows = (torch.arange(B, device=dev)[:, None] * K + beam).flatten()
        tokens = torch.cat([tokens[rows], tok.flatten()[:, None]], dim=1)
        was_finished = finished.gather(1, beam)
        lengths = lengths.gather(1, beam) + (~was_finished).float()
        finished = was_finished | (tok == end)
        if finished.all():
            break
    ranked = scores / lengths.clamp(min=1) ** length_penalty if length_penalty else scores
    best = ranked.argmax(dim=1)
    rows = torch.arange(B, device=dev) * K + best
    return [vocab.decode(row) for row in tokens[rows].tolist()]
