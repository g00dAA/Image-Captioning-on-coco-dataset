"""A standard pre-norm Transformer captioner (Step 4, C4), with the same interface as CaptionModel2024.

Differences from the 2024 model (src.models.keras2024):
- the grid features are projected to d_model, get learned position embeddings and go through enc_layers standard
  encoder layers with multi-head self-attention (2024: one layer, 1 head, LayerNorm -> Dense -> attention);
- dec_layers decoder layers instead of 1; every block is pre-norm (LayerNorm -> sublayer -> residual), with a final
  LayerNorm, as in most current Transformers (2024: post-norm, plus dropout 0.5 before the output layer);
- torch's MultiheadAttention splits d_model across the heads (2024: each head had its own 256-wide projection);
- GELU feed-forward of width ffn_dim; dropout everywhere set by one `dropout` value;
- the output layer can share its weights with the token embeddings (tie_embeddings).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class CaptionTransformer(nn.Module):
    def __init__(self, vocab_size: int, feat_dim: int = 2048, feat_tokens: int = 64, d_model: int = 512,
                 num_heads: int = 8, enc_layers: int = 1, dec_layers: int = 3, ffn_dim: int = 2048,
                 dropout: float = 0.1, max_len: int = 22, tie_embeddings: bool = True):
        super().__init__()
        self.max_len = max_len
        self.feat_proj = nn.Linear(feat_dim, d_model)
        self.feat_pos = nn.Parameter(torch.zeros(1, feat_tokens, d_model))
        self.feat_drop = nn.Dropout(dropout)
        layer = dict(d_model=d_model, nhead=num_heads, dim_feedforward=ffn_dim, dropout=dropout, activation="gelu",
                     batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(nn.TransformerEncoderLayer(**layer), enc_layers,
                                             norm=nn.LayerNorm(d_model), enable_nested_tensor=False)
        self.token_embeddings = nn.Embedding(vocab_size, d_model)
        self.position_embeddings = nn.Embedding(max_len, d_model)
        self.emb_drop = nn.Dropout(dropout)
        self.decoder = nn.TransformerDecoder(nn.TransformerDecoderLayer(**layer), dec_layers,
                                             norm=nn.LayerNorm(d_model))
        self.out = nn.Linear(d_model, vocab_size)
        nn.init.normal_(self.feat_pos, std=0.02)
        nn.init.normal_(self.token_embeddings.weight, std=0.02)
        nn.init.normal_(self.position_embeddings.weight, std=0.02)
        if tie_embeddings:
            self.out.weight = self.token_embeddings.weight
        self.scale = d_model ** 0.5 if tie_embeddings else 1.0

    def encode(self, feats):
        return self.encoder(self.feat_drop(self.feat_proj(feats) + self.feat_pos))

    def decode_step_logits(self, input_ids, memory):
        """Logits (B, T, vocab) for every position of input_ids (B, T); padding (id 0) keys are masked."""
        T = input_ids.shape[1]
        positions = torch.arange(T, device=input_ids.device)
        x = self.emb_drop(self.token_embeddings(input_ids) * self.scale + self.position_embeddings(positions)[None])
        causal = torch.ones(T, T, dtype=torch.bool, device=x.device).triu(1)   # True = do not attend
        h = self.decoder(x, memory, tgt_mask=causal, tgt_key_padding_mask=input_ids == 0, tgt_is_causal=True)
        return self.out(h)

    def loss_and_accuracy(self, feats, captions, label_smoothing: float = 0.0):
        """Teacher-forced masked mean cross-entropy and next-token accuracy, as CaptionModel2024."""
        y_input, y_true = captions[:, :-1], captions[:, 1:]
        mask = y_true != 0
        logits = self.decode_step_logits(y_input, self.encode(feats))
        loss = F.cross_entropy(logits.transpose(1, 2), y_true, reduction="none", label_smoothing=label_smoothing)
        n = mask.sum()
        loss = (loss * mask).sum() / n
        acc = ((logits.argmax(-1) == y_true) & mask).sum() / n
        return loss, acc
