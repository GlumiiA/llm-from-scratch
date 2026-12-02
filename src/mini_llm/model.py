from dataclasses import dataclass

from torch import nn

from mini_llm.attention import CausalSelfAttention


@dataclass(frozen=True)
class ModelConfig:
    num_blocks: int
    embedding_dim: int
    num_heads: int
    mlp_dim: int
    context_length: int


QUICK_CONFIG = ModelConfig(num_blocks=1, embedding_dim=8, num_heads=2, mlp_dim=32, context_length=256)
TRAIN_CONFIG = ModelConfig(num_blocks=6, embedding_dim=384, num_heads=6, mlp_dim=1536, context_length=256)


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        dim = config.embedding_dim
        self.attention_norm = nn.LayerNorm(dim)
        self.attention = CausalSelfAttention(dim, config.num_heads)
        self.mlp_norm = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, config.mlp_dim),
            nn.GELU(),
            nn.Linear(config.mlp_dim, dim),
        )

    def forward(self, x, *, past_key_value=None, use_cache=False):
        output = self.attention(self.attention_norm(x), past_key_value=past_key_value, use_cache=use_cache)
        if use_cache:
            output, key_value = output
        x = x + output
        x = x + self.mlp(self.mlp_norm(x))
        return (x, key_value) if use_cache else x


class DecoderOnlyLM(nn.Module):
    def __init__(self, vocab_size: int, config: ModelConfig):
        super().__init__()
        self.context_length = config.context_length
        self.embedding = nn.Embedding(vocab_size, config.embedding_dim)
        self.blocks = nn.Sequential(*(TransformerBlock(config) for _ in range(config.num_blocks)))
        self.final_norm = nn.LayerNorm(config.embedding_dim)
        self.lm_head = nn.Linear(config.embedding_dim, vocab_size, bias=False)
        self.lm_head.weight = self.embedding.weight

    def forward(self, input_ids, *, past_key_values=None, use_cache=False):
        """With use_cache, return the new logits and one (rotated K, V) pair per layer."""
        past_len = 0
        if past_key_values is not None:
            if not use_cache or len(past_key_values) != len(self.blocks):
                raise ValueError("Для кеширования нужна одна пара K/V на каждый блок")
            past_len = past_key_values[0][0].size(-2)
            for k, v in past_key_values:
                if k.shape != v.shape or k.size(0) != input_ids.size(0) or k.size(-2) != past_len:
                    raise ValueError("Несовместимые размеры KV-cache")
        if past_len + input_ids.size(1) > self.context_length:
            raise ValueError(f"Длина последовательности превышает контекст {self.context_length}")
        x = self.embedding(input_ids)
        if use_cache:
            cache = []
            for index, block in enumerate(self.blocks):
                past = None if past_key_values is None else past_key_values[index]
                x, key_value = block(x, past_key_value=past, use_cache=True)
                cache.append(key_value)
        else:
            x = self.blocks(x)
        logits = self.lm_head(self.final_norm(x))
        return (logits, tuple(cache)) if use_cache else logits
