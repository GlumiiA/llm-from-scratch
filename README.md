# Своя мини-LLM

## Этап 2. Byte-level BPE

Токенизатор работает на Python 3.9+ со стандартной библиотекой. ID от 0 до 255
соответствуют байтам UTF-8, 256 обозначает конец документа (EOS), а каждое
выученное слияние получает следующий свободный ID. Предварительное разбиение
сохраняет пробелы и пунктуацию, позволяя объединить ведущий пробел со словом.

### Первые два слияния

Возьмем два документа `abab` и `ab`. Соседняя пара `a b` встречается трижды,
а `b a` один раз. Первое правило объединяет `a b` в токен 257. Документы
превращаются в `[257, 257]` и `[257]`. Второе правило объединяет пару
`257 257` в 258. Для новой строки применяются сохранённые правила в порядке
их приоритета. Например, `ababa` превращается в `[258, 97]`.

Из корня репозитория можно проверить пример, обратимость и сохранение словаря.

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

### Обучение на TinyStories

Скрипт читает истории до строки-разделителя `<|endoftext|>`. Для пробного
запуска достаточно первых 128 КиБ тренировочного файла. Следующие команды
обучают словарь на первых 64 полных историях этого фрагмента.

```bash
mkdir -p data/raw
curl -fL --range 0-131071 --max-filesize 1048576 \
  https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-train.txt \
  -o data/raw/tinystories-prefix.txt
PYTHONPATH=src python3 scripts/train_tokenizer.py \
  data/raw/tinystories-prefix.txt runs/tinystories/tokenizer.json \
  --max-documents 64 --vocab-size 512
```

### Использование


```python
from pathlib import Path
from mini_llm.tokenizer import BPETokenizer

bpe = BPETokenizer.load(Path("runs/tinystories/tokenizer.json"))
ids = bpe.encode("Once upon a time", add_eos=True)
print(ids)
print(bpe.decode(ids))
```