from pathlib import Path

import torch
from torch import nn
from mini_llm.attention import CausalSelfAttention, QKVProjections, merge_heads, split_heads
from mini_llm.tokenizer import BPETokenizer

bpe = BPETokenizer.load(Path("runs/tinystories/tokenizer.json"))
ids = bpe.encode("Once upon a time")

input_ids = torch.tensor([ids], dtype=torch.long)   
embedding = nn.Embedding(bpe.vocab_size, 8)   # слой nn.Embedding с 8 координатами на токен
x = embedding( input_ids)          # примени слой к input_ids

print(input_ids.shape, x.shape)
print(x[0, 0])
print(embedding.weight[ids[0]])

projections = QKVProjections(embedding.embedding_dim)
q, k, v = projections(x)
print("Q, K, V до разделения:", q.shape, k.shape, v.shape)

q = split_heads(q, num_heads=2)
k = split_heads(k, num_heads=2)
v = split_heads(v, num_heads=2)
print("Q, K, V после разделения:", q.shape, k.shape, v.shape)

head_dim = q.shape[-1]
raw_scores = q @ k.transpose(-2, -1)
scores = raw_scores / head_dim**0.5
seq_len = scores.shape[-1]
mask = torch.ones((seq_len, seq_len), dtype=torch.bool, device=scores.device).triu(diagonal=1)
masked_scores = scores.masked_fill(mask, float("-inf"))
weights = torch.softmax(masked_scores, dim=-1)
context = weights @ v
merged_context = merge_heads(context)
output_projection = nn.Linear(embedding.embedding_dim, embedding.embedding_dim)
attn_output = output_projection(merged_context)
print("Форма attn_output:", attn_output.shape)
print("Форма attn_output совпадает с формой x:", attn_output.shape == x.shape)
print(masked_scores[0, 0])
print("Веса второго запроса первой головы:", weights[0, 0, 1, :])
print("Суммы весов по ключам:", weights.sum(dim=-1))
print("Контекст первого запроса совпадает с v:", torch.allclose(context[0, 0, 0], v[0, 0, 0]))
print("Форма контекста после объединения голов:", merged_context.shape)
print("Разделение и объединение восстанавливают x:", torch.equal(merge_heads(split_heads(x, 2)), x))

print("Форма scores:", scores.shape)
print("Первая голова, запрос второго токена и ключ первого:", scores[0, 0, 1, 0].item())

attention = CausalSelfAttention(embedding.embedding_dim, num_heads=2)
y = attention(x)
print(y.shape)
