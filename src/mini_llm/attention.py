import torch
from torch import nn


class QKVProjections(nn.Module):
    def __init__(self, embedding_dim):
        super().__init__()
        self.query = nn.Linear(embedding_dim, embedding_dim)
        self.key = nn.Linear(embedding_dim, embedding_dim)
        self.value = nn.Linear(embedding_dim, embedding_dim)

    def forward(self, x):
        q = self.query(x)
        k = self.key(x)
        v = self.value(x)
        return q, k, v


def split_heads(tensor, num_heads):
    batch_size, seq_len, embedding_dim = tensor.shape
    if num_heads <= 0 or embedding_dim % num_heads != 0:
        raise ValueError("Размерность должна делиться на число голов без остатка, а число голов должно быть положительным")
    head_dim = embedding_dim // num_heads
    by_token = tensor.reshape(batch_size, seq_len, num_heads, head_dim)
    return by_token.transpose(1, 2)


def merge_heads(context):
    batch_size, num_heads, seq_len, head_dim = context.shape
    by_token = context.transpose(1, 2)
    return by_token.reshape(batch_size, seq_len, num_heads * head_dim)


def apply_rope(tensor, position_offset=0):
    seq_len, head_dim = tensor.shape[-2:]
    if head_dim % 2:
        raise ValueError("Для RoPE размерность головы должна быть чётной")

    angle_dtype = torch.promote_types(tensor.dtype, torch.float32)
    positions = torch.arange(position_offset, position_offset + seq_len, device=tensor.device, dtype=angle_dtype)
    pair_indices = torch.arange(head_dim // 2, device=tensor.device, dtype=angle_dtype)
    frequencies = 10000 ** (-2 * pair_indices / head_dim)
    angles = positions[:, None] * frequencies
    rotation_dtype = tensor.dtype if tensor.is_floating_point() else angle_dtype
    cos = torch.cos(angles).to(rotation_dtype)
    sin = torch.sin(angles).to(rotation_dtype)

    x = tensor[..., 0::2]
    y = tensor[..., 1::2]
    return torch.stack((x * cos - y * sin, x * sin + y * cos), dim=-1).flatten(-2)


class CausalSelfAttention(nn.Module):
    def __init__(self, embedding_dim, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.projections = QKVProjections(embedding_dim)
        self.output_projection = nn.Linear(embedding_dim, embedding_dim)

    def forward(self, x, *, past_key_value=None, use_cache=False):
        q, k, v = self.projections(x)
        q = split_heads(q, self.num_heads)
        k = split_heads(k, self.num_heads)
        v = split_heads(v, self.num_heads)

        past_len = 0 if past_key_value is None else past_key_value[0].size(-2)
        q = apply_rope(q, past_len)
        k = apply_rope(k, past_len)
        if past_key_value is not None:
            past_k, past_v = past_key_value
            k = torch.cat((past_k, k), dim=-2)
            v = torch.cat((past_v, v), dim=-2)
        head_dim = q.shape[-1]
        raw_scores = q @ k.transpose(-2, -1)
        scores = raw_scores / head_dim**0.5
        if q.size(-2) > 1:
            # Query i may attend to keys up to and including past_len + i.
            mask = torch.ones(scores.shape[-2:], dtype=torch.bool, device=scores.device)
            scores = scores.masked_fill(mask.triu(diagonal=past_len + 1), float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        context = weights @ v

        output = self.output_projection(merge_heads(context))
        return (output, (k, v)) if use_cache else output
