# Своя мини-LLM

Цель проекта — разобраться и практически пройти полный цикл создания небольшой
языковой модели: реализовать токенизатор и Transformer, обучить модель на
текстовом корпусе, а затем применить её к русскоязычной суммаризации.

Сейчас реализованы byte-level BPE, decoder-only Transformer и обучение с
генерацией на TinyStories. Дальше планируется русская базовая модель и её
адаптация для суммаризации новостей.

## Как это работает

1. **Byte-level BPE** превращает текст в ID токенов. Словарь начинается с
   256 байтов и EOS, частые пары токенов объединяются в новые токены.
2. **Decoder-only Transformer** преобразует ID в эмбеддинги и предсказывает
   следующий токен. Модель использует causal multi-head attention, RoPE и MLP.
3. **Обучение и генерация** выполняются на TinyStories. Генерация поддерживает
   KV-cache, чтобы не пересчитывать весь префикс на каждом шаге.

Основная конфигурация модели: 6 блоков, 384 координаты, 6 голов, контекст
256 токенов (около 10,8 млн параметров).

## Запуск

Нужны Python 3.12 и PyTorch. Из корня проекта:

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

Для обучения скачайте [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories)
и поместите файлы в `data/raw/train.prefix` и `data/raw/valid.prefix`.
Обучите токенизатор и подготовьте данные:

```bash
mkdir -p runs/tinystories
PYTHONPATH=src python scripts/train_tokenizer.py \
  data/raw/train.prefix runs/tinystories/tokenizer.json \
  --max-documents 64 --vocab-size 512
PYTHONPATH=src python scripts/pretrain.py prepare
```

Короткая проверка модели на одном батче:

```bash
PYTHONPATH=src python scripts/pretrain.py debug
```

Обучение и генерация:

```bash
PYTHONPATH=src python scripts/pretrain.py train \
  --tokens 262144 --checkpoint runs/tinystories/model.pt
PYTHONPATH=src python scripts/pretrain.py generate \
  --checkpoint runs/tinystories/model.pt \
  --prompt "Once upon a time" --kv-cache
```

По умолчанию используется CPU. На Apple Silicon укажите `--device mps`
перед подкомандой, например: `scripts/pretrain.py --device mps train ...`.

## Код

- [`tokenizer.py`](src/mini_llm/tokenizer.py) — обучение, кодирование и сохранение BPE.
- [`attention.py`](src/mini_llm/attention.py) — RoPE и causal self-attention с KV-cache.
- [`model.py`](src/mini_llm/model.py) — блок Transformer и языковая модель.
- [`pretraining.py`](src/mini_llm/pretraining.py) — обучение, оценка и генерация.
- [`scripts/`](scripts) — команды для токенизатора, демо, обучения и бенчмарка.

## TODO

### 6. Обучить русскоязычную базовую модель

Зафиксировать источник и объём подкорпуса Taiga, очистить и разделить данные
до BPE, исключив пересечения с тестовыми статьями Gazeta. Обучить русский BPE
только на train, сравнить токенизацию с английской; проверить малый и основной
прогоны, генерацию и загрузку пары «токенизатор + чекпойнт».

### 7. Дообучить модель для суммаризации Gazeta с LoRA

На авторских разбиениях обучить rank-8 адаптеры query/value с loss только по
резюме и EOS. Проверить сдвиг labels, заморозку базы и загрузку адаптера;
сравнить baseline из первых трёх предложений, базовую модель и LoRA по ROUGE-L,
разобрать ошибки в именах, числах и главном событии.

### 8. Сравнить QLoRA с обычной LoRA

Проверить поддержку 4-битного обучения; если устройство не подходит, указать
воспроизводимую команду для GPU. Сравнить с LoRA на одинаковых данных и
настройках, записать память, время шага, ROUGE-L и примеры; в таблицу включать
только измеренные результаты.
