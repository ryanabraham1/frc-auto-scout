"""Reuse PARSeq's image key and value projections across the digits of one OCR batch."""
from __future__ import annotations

import math
from contextlib import contextmanager
from contextvars import ContextVar

import torch
from torch import nn
from torch.nn import functional

_cache = ContextVar("image_projections", default=None)


@contextmanager
def image_projections():
    """Limit cached tensors to one recognizer call, even with concurrent camera readers."""
    token = _cache.set({})
    try:
        yield
    finally:
        _cache.reset(token)


class ImageAttention(nn.Module):
    """Unmasked batch-first cross attention, using the same operators and layout as PyTorch."""

    def __init__(self, attention):
        super().__init__()
        self.attention = attention
        self.eval()

    def forward(self, query, key, value, *args, **kwargs):
        layer = self.attention
        projections = _cache.get()
        if (projections is None or args or kwargs or layer.training or torch.is_grad_enabled()
                or key is not value or query is key or not hasattr(functional, "_in_projection_packed")
                or not layer.batch_first or not layer._qkv_same_embed_dim or layer.bias_k is not None
                or layer.add_zero_attn or query.ndim != 3 or layer.in_proj_bias is None):
            return layer(query, key, value, *args, **kwargs)
        batch, steps, width = query.shape
        head_width = width // layer.num_heads
        heads = batch * layer.num_heads
        query = query.transpose(0, 1)
        cache = projections.get(self)
        if cache is None or cache[0] is not key:
            source = key.transpose(0, 1)
            projected, keys, values = functional._in_projection_packed(
                query, source, source, layer.in_proj_weight, layer.in_proj_bias)
            keys = keys.view(-1, heads, head_width).transpose(0, 1)
            values = values.view(-1, heads, head_width).transpose(0, 1)
            projections[self] = key, keys, values
        else:
            _, keys, values = cache
            projected = functional.linear(query, layer.in_proj_weight[:width], layer.in_proj_bias[:width])
        queries = projected.view(steps, heads, head_width).transpose(0, 1)
        logits = torch.bmm(queries * math.sqrt(1.0 / head_width), keys.transpose(-2, -1))
        weights = functional.softmax(logits, dim=-1)
        output = torch.bmm(weights, values).transpose(0, 1).contiguous().view(steps * batch, width)
        output = functional.linear(output, layer.out_proj.weight, layer.out_proj.bias)
        return output.view(steps, batch, width).transpose(0, 1), weights.view(batch, layer.num_heads, steps, -1).mean(1)
