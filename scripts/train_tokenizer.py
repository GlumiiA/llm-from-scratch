"""Обучить BPE на первых документах из текстового файла TinyStories."""

import argparse
from itertools import islice
from pathlib import Path
from typing import Iterator

from mini_llm.tokenizer import BPETokenizer


def stories(path: Path) -> Iterator[str]:
    with path.open(encoding="utf-8") as source:
        lines = []
        for line in source:
            if line.strip() == "<|endoftext|>":
                if lines:
                    yield "".join(lines).removesuffix("\n")
                    lines.clear()
            else:
                lines.append(line)
        if lines:
            yield "".join(lines).removesuffix("\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="TinyStories-train.txt")
    parser.add_argument("output", type=Path, help="выходной JSON со слияниями")
    parser.add_argument("--max-documents", type=int, default=64)
    parser.add_argument("--vocab-size", type=int, default=512)
    args = parser.parse_args()
    if args.max_documents < 1 or args.vocab_size < 257:
        parser.error("Нужен хотя бы один документ и словарь от 257 токенов")
    sample = list(islice(stories(args.input), args.max_documents))
    if not any(sample):
        parser.error("В файле нет текстов для обучения")
    tokenizer = BPETokenizer.train(sample, args.vocab_size)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(args.output)
    print(f"Документов: {len(sample)}, токенов в словаре: {tokenizer.vocab_size}")


if __name__ == "__main__":
    main()
