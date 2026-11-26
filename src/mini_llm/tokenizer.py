import json
import re
from collections import Counter
from pathlib import Path
from typing import Iterable, Sequence



PIECES = re.compile(r" ?\w+| ?[^\w\s]+|\s")
BYTE_COUNT = 256
EOS_ID = BYTE_COUNT
FIRST_MERGE_ID = EOS_ID + 1


def _merge(ids: Sequence[int], pair: tuple[int, int], new_id: int) -> tuple[int, ...]:
    result = []
    pos = 0
    while pos < len(ids):
        if pos + 1 < len(ids) and (ids[pos], ids[pos + 1]) == pair:
            result.append(new_id)
            pos += 2
        else:
            result.append(ids[pos])
            pos += 1
    return tuple(result)


class BPETokenizer:
    eos_id = EOS_ID

    def __init__(self, merges: Iterable[tuple[int, int]] = ()):
        self._merge_ids = {}
        self._token_bytes = {i: bytes([i]) for i in range(BYTE_COUNT)}
        for new_id, pair in enumerate(merges, start=FIRST_MERGE_ID):
            left, right = pair
            if pair in self._merge_ids or any(
                type(i) is not int or i not in self._token_bytes for i in pair
            ):
                raise ValueError(f"Некорректное правило BPE: {pair}")
            self._merge_ids[pair] = new_id
            self._token_bytes[new_id] = self._token_bytes[left] + self._token_bytes[right]

    @property
    def vocab_size(self) -> int:
        return FIRST_MERGE_ID + len(self._merge_ids)

    @classmethod
    def train(cls, documents: Iterable[str], vocab_size: int) -> "BPETokenizer":
        if vocab_size < FIRST_MERGE_ID:
            raise ValueError("Для байтов и EOS нужно минимум 257 токенов")
        pieces = Counter(
            tuple(match.group().encode("utf-8"))
            for document in documents
            for match in PIECES.finditer(document)
        )
        merges = []
        for new_id in range(FIRST_MERGE_ID, vocab_size):
            counts = Counter()
            for ids, frequency in pieces.items():
                for pair in zip(ids, ids[1:]):
                    counts[pair] += frequency
            if not counts:
                break
            # При равной частоте выбираем пару с меньшими ID.
            best = min(counts, key=lambda pair: (-counts[pair], pair))
            merges.append(best)
            updated = Counter()
            for ids, frequency in pieces.items():
                updated[_merge(ids, best, new_id)] += frequency
            pieces = updated
        return cls(merges)

    def encode(self, text: str, *, add_eos: bool = False) -> list[int]:
        result = []
        for match in PIECES.finditer(text):
            ids = tuple(match.group().encode("utf-8"))
            while len(ids) > 1:
                known = (pair for pair in zip(ids, ids[1:]) if pair in self._merge_ids)
                # Меньший ID означает более раннее правило обучения.
                best = min(known, key=self._merge_ids.__getitem__, default=None)
                if best is None:
                    break
                ids = _merge(ids, best, self._merge_ids[best])
            result.extend(ids)
        if add_eos:
            result.append(self.eos_id)
        return result

    def decode(self, ids: Iterable[int]) -> str:
        """Декодировать текст, пропуская служебный EOS."""
        data = bytearray()
        for token_id in ids:
            if token_id == self.eos_id:
                continue
            if token_id not in self._token_bytes:
                raise ValueError(f"Неизвестный ID токена: {token_id}")
            data.extend(self._token_bytes[token_id])
        return data.decode("utf-8", errors="replace")

    def save(self, path: Path) -> None:
        payload = {"version": 1, "merges": list(self._merge_ids)}
        Path(path).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "BPETokenizer":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload["version"] != 1:
            raise ValueError("Неизвестная версия формата токенизатора")
        return cls(tuple(pair) for pair in payload["merges"])
