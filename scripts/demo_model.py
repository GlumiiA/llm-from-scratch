from pathlib import Path

import torch

from mini_llm.model import DecoderOnlyLM, QUICK_CONFIG, TRAIN_CONFIG
from mini_llm.tokenizer import BPETokenizer


@torch.inference_mode()
def main():
    tokenizer = BPETokenizer.load(Path("runs/tinystories/tokenizer.json"))
    text = "Once upon a time"
    ids = tokenizer.encode(text)
    input_ids = torch.tensor([ids], dtype=torch.long)
    changed_ids = input_ids.clone()
    changed_ids[:, -1] = tokenizer.eos_id
    print(f"{text!r} → {ids}")
    print(f"Размер словаря: {tokenizer.vocab_size}")

    for name, config in (("Быстрая", QUICK_CONFIG), ("Для обучения", TRAIN_CONFIG)):
        model = DecoderOnlyLM(tokenizer.vocab_size, config).eval()
        logits = model(input_ids)
        assert logits.shape == (*input_ids.shape, tokenizer.vocab_size)
        changed_logits = model(changed_ids)
        torch.testing.assert_close(changed_logits[:, :-1], logits[:, :-1])
        count = sum(parameter.numel() for parameter in model.parameters())
        print(f"{name}: {count} уникальных параметров, форма логитов {list(logits.shape)}")
    print(f"Последний ID заменён с {ids[-1]} на {tokenizer.eos_id}. Логиты префикса совпали в обеих моделях.")


if __name__ == "__main__":
    main()
