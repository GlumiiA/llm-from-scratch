from pathlib import Path

import torch
from torch import nn
from mini_llm.attention import QKVProjections, split_heads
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
