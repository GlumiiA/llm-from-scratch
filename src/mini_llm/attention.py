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


class CausalSelfAttention(nn.Module):
    def __init__(self, embedding_dim, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.projections = QKVProjections(embedding_dim)
        self.output_projection = nn.Linear(embedding_dim, embedding_dim)

    def forward(self, x):
        q, k, v = self.projections(x)
        q = split_heads(q, self.num_heads)
        k = split_heads(k, self.num_heads)
        v = split_heads(v, self.num_heads)

        head_dim = q.shape[-1]
        raw_scores = q @ k.transpose(-2, -1)
        scores = raw_scores / head_dim**0.5
        seq_len = scores.shape[-1]
        mask = torch.ones((seq_len, seq_len), dtype=torch.bool, device=scores.device).triu(diagonal=1)
        masked_scores = scores.masked_fill(mask, float("-inf"))
        weights = torch.softmax(masked_scores, dim=-1)
        context = weights @ v

        return self.output_projection(merge_heads(context))
