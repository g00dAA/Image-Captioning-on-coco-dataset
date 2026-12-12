"""PyTorch port of the 2024 notebook's captioning model (image_captioning_on_coco_dataset.ipynb, cells 24-27).

The notebook follows the official Keras "Image Captioning" example (A_K_Nain). This port keeps its exact structure,
sizes and Keras defaults, so that Run A measures the 2024 model:

- tf.keras.layers.MultiHeadAttention gives *each* head its own key_dim-wide projection (8 heads x 256 = 2048 inner
  width), unlike torch.nn.MultiheadAttention, which splits embed_dim across the heads. KerasMHA below does the same.
- Keras initializers: Dense kernels glorot-uniform, biases zero, Embedding uniform(-0.05, 0.05), and MHA kernels
  glorot-uniform with Keras's fan computation for their 3-D einsum kernel shapes. LayerNormalization epsilon 1e-3.
- The decoder returns logits; the notebook applied a softmax and used SparseCategoricalCrossentropy(from_logits=False),
  which is the same loss (up to Keras's 1e-7 probability clipping).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

KERAS_LN_EPS = 1e-3


def _glorot_(weight: torch.Tensor, fan_in: int, fan_out: int) -> None:
    limit = math.sqrt(6.0 / (fan_in + fan_out))
    nn.init.uniform_(weight, -limit, limit)


def keras_dense(in_dim: int, out_dim: int) -> nn.Linear:
    layer = nn.Linear(in_dim, out_dim)
    _glorot_(layer.weight, in_dim, out_dim)
    nn.init.zeros_(layer.bias)
    return layer


def keras_embedding(num: int, dim: int) -> nn.Embedding:
    layer = nn.Embedding(num, dim)
    nn.init.uniform_(layer.weight, -0.05, 0.05)
    return layer


class KerasMHA(nn.Module):
    """tf.keras.layers.MultiHeadAttention(num_heads, key_dim, dropout) with value_dim = key_dim and an output
    projection back to the query width. attention_mask (bool, True = attend) broadcasts to (B, Tq, Tk); masked
    scores get -1e9 before the softmax, as in Keras's masked softmax."""

    def __init__(self, query_dim: int, num_heads: int, key_dim: int, dropout: float = 0.0, kv_dim: int | None = None):
        super().__init__()
        kv_dim = kv_dim or query_dim
        self.h, self.d = num_heads, key_dim
        inner = num_heads * key_dim
        self.q, self.k, self.v = nn.Linear(query_dim, inner), nn.Linear(kv_dim, inner), nn.Linear(kv_dim, inner)
        self.o = nn.Linear(inner, query_dim)
        self.dropout = nn.Dropout(dropout)
        # Keras kernel shapes: q/k/v (in_dim, heads, key_dim) and output (heads, key_dim, out_dim). For kernels with
        # more than 2 dims, Keras's glorot uses receptive = prod(shape[:-2]), fan_in = shape[-2] * receptive,
        # fan_out = shape[-1] * receptive.
        for lin, in_dim in ((self.q, query_dim), (self.k, kv_dim), (self.v, kv_dim)):
            _glorot_(lin.weight, fan_in=num_heads * in_dim, fan_out=key_dim * in_dim)
            nn.init.zeros_(lin.bias)
        _glorot_(self.o.weight, fan_in=key_dim * num_heads, fan_out=query_dim * num_heads)
        nn.init.zeros_(self.o.bias)

    def forward(self, query, key, value, attention_mask=None):
        B, Tq, _ = query.shape
        Tk = key.shape[1]
        q = self.q(query).view(B, Tq, self.h, self.d).transpose(1, 2) * self.d ** -0.5
        k = self.k(key).view(B, Tk, self.h, self.d).transpose(1, 2)
        v = self.v(value).view(B, Tk, self.h, self.d).transpose(1, 2)
        scores = q @ k.transpose(-1, -2)                                   # (B, H, Tq, Tk)
        if attention_mask is not None:
            scores = scores.masked_fill(~attention_mask[:, None], -1e9)
        attn = self.dropout(scores.softmax(dim=-1))
        out = (attn @ v).transpose(1, 2).reshape(B, Tq, self.h * self.d)
        return self.o(out)


class TransformerEncoderLayer2024(nn.Module):
    """Cell 24: LayerNorm -> Dense(relu) -> self-attention (1 head in the notebook) -> residual + LayerNorm."""

    def __init__(self, in_dim: int = 2048, embed_dim: int = 256, num_heads: int = 1):
        super().__init__()
        self.layer_norm_1 = nn.LayerNorm(in_dim, eps=KERAS_LN_EPS)
        self.dense = keras_dense(in_dim, embed_dim)
        self.attention = KerasMHA(embed_dim, num_heads, key_dim=embed_dim)
        self.layer_norm_2 = nn.LayerNorm(embed_dim, eps=KERAS_LN_EPS)

    def forward(self, x):
        x = F.relu(self.dense(self.layer_norm_1(x)))
        return self.layer_norm_2(x + self.attention(x, x, x))


class TransformerDecoderLayer2024(nn.Module):
    """Cells 25-26: token + learned position embeddings, masked self-attention, cross-attention, FFN, each followed
    by residual + LayerNorm (post-norm), then dropout 0.5 and the output layer."""

    def __init__(self, vocab_size: int, embed_dim: int = 256, units: int = 256, num_heads: int = 8,
                 max_len: int = 40):
        super().__init__()
        self.token_embeddings = keras_embedding(vocab_size, embed_dim)
        self.position_embeddings = keras_embedding(max_len, embed_dim)
        self.attention_1 = KerasMHA(embed_dim, num_heads, key_dim=embed_dim, dropout=0.1)
        self.attention_2 = KerasMHA(embed_dim, num_heads, key_dim=embed_dim, dropout=0.1)
        self.layernorm_1 = nn.LayerNorm(embed_dim, eps=KERAS_LN_EPS)
        self.layernorm_2 = nn.LayerNorm(embed_dim, eps=KERAS_LN_EPS)
        self.layernorm_3 = nn.LayerNorm(embed_dim, eps=KERAS_LN_EPS)
        self.ffn_layer_1 = keras_dense(embed_dim, units)
        self.ffn_layer_2 = keras_dense(units, embed_dim)
        self.out = keras_dense(embed_dim, vocab_size)
        self.dropout_1 = nn.Dropout(0.3)
        self.dropout_2 = nn.Dropout(0.5)

    def forward(self, input_ids, encoder_output, mask):
        """input_ids (B, T); mask (B, T) bool. In training the notebook passes the mask of the *targets*
        (y_true != 0), which marks the same positions as the real input tokens before [end]."""
        T = input_ids.shape[1]
        positions = torch.arange(T, device=input_ids.device)
        x = self.token_embeddings(input_ids) + self.position_embeddings(positions)[None]
        causal = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
        combined_mask = mask[:, None, :] & causal[None]       # (B, T, T): causal and key padding
        padding_mask = mask[:, :, None]                        # (B, T, 1): masks padded query rows only
        out_1 = self.layernorm_1(x + self.attention_1(x, x, x, combined_mask))
        out_2 = self.layernorm_2(out_1 + self.attention_2(out_1, encoder_output, encoder_output, padding_mask))
        ffn = self.ffn_layer_2(self.dropout_1(F.relu(self.ffn_layer_1(out_2))))
        ffn = self.dropout_2(self.layernorm_3(ffn + out_2))
        return self.out(ffn)


class CaptionModel2024(nn.Module):
    """Transformer encoder + decoder on top of precomputed CNN grid features (B, 64, 2048)."""

    def __init__(self, vocab_size: int, feat_dim: int = 2048, embed_dim: int = 256, units: int = 256,
                 encoder_heads: int = 1, decoder_heads: int = 8, max_len: int = 40):
        super().__init__()
        self.max_len = max_len
        self.encoder = TransformerEncoderLayer2024(feat_dim, embed_dim, encoder_heads)
        self.decoder = TransformerDecoderLayer2024(vocab_size, embed_dim, units, decoder_heads, max_len)

    def encode(self, feats):
        return self.encoder(feats)

    def decode_step_logits(self, input_ids, memory):
        """Logits for every position of input_ids (used by greedy/beam decoding)."""
        return self.decoder(input_ids, memory, input_ids != 0)

    def loss_and_accuracy(self, feats, captions, label_smoothing: float = 0.0):
        """Teacher forcing as in the notebook's compute_loss_and_acc: masked mean cross-entropy and masked
        next-token accuracy over the non-padding targets. label_smoothing 0 is the notebook's loss."""
        y_input, y_true = captions[:, :-1], captions[:, 1:]
        mask = y_true != 0
        logits = self.decoder(y_input, self.encoder(feats), mask)
        loss = F.cross_entropy(logits.transpose(1, 2), y_true, reduction="none", label_smoothing=label_smoothing)
        n = mask.sum()
        loss = (loss * mask).sum() / n
        acc = ((logits.argmax(-1) == y_true) & mask).sum() / n
        return loss, acc
