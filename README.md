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

## Этап 3. Decoder-only Transformer

Модель принимает ID токенов формы `[батч, токены]` и возвращает логиты
`[батч, токены, размер словаря]`. Размер словаря задаёт `tokenizer.vocab_size`.
Каждый блок применяет LayerNorm перед causal self-attention и перед MLP с GELU.
Результат каждой из двух операций прибавляется к её входу до нормализации.
После последнего блока идут финальная LayerNorm и проекция на словарь с общей
для неё и эмбеддингов матрицей весов. [Реализация модели](src/mini_llm/model.py).

| Конфигурация | Блоки | Размерность | Головы | Размер MLP | Контекст |
|---|---:|---:|---:|---:|---:|
| Быстрая | 1 | 8 | 2 | 32 | 256 |
| Для обучения | 6 | 384 | 6 | 1536 | 256 |

Запуск из корня проекта с PyTorch в `.venv` и словарём этапа 2 в
`runs/tinystories/tokenizer.json`:

```bash
PYTHONPATH=src .venv/bin/python scripts/demo_model.py
```

Вывод для текущего словаря из 512 токенов:

```text
'Once upon a time' → [386, 405, 259, 364]
Размер словаря: 512
Быстрая: 4984 уникальных параметров, форма логитов [1, 4, 512]
Для обучения: 10844160 уникальных параметров, форма логитов [1, 4, 512]
Последний ID заменён с 364 на 256. Логиты префикса совпали в обеих моделях.
```

В режиме `eval()` демо заменяет последний токен на EOS и сравнивает логиты
всех предыдущих позиций через `torch.testing.assert_close`.

### Эмбеддинги и causal self-attention

Слой `CausalSelfAttention(embedding_dim, num_heads)` принимает эмбеддинги
формы `[батч, токены, embedding_dim]` и возвращает по одному вектору той же
размерности для каждого токена. Выход на позиции зависит только от текущего
токена и предыдущих. Размерность эмбеддинга должна делиться на число голов.
Реализация находится в [attention.py](src/mini_llm/attention.py).

В [демо](scripts/demo_embeddings_and_qkv.py) фраза `Once upon a time`
с текущим словарём даёт четыре токена. У каждого восемь координат эмбеддинга,
которые после QKV-проекций делятся между двумя головами.

| Тензор | Форма в демо | Смысл последней оси |
|---|---|---|
| Эмбеддинги `x` | `[1, 4, 8]` | Координаты токена |
| `q`, `k`, `v` после `split_heads` | `[1, 2, 4, 4]` | Координаты внутри головы |
| Оценки `scores` и веса `weights` | `[1, 2, 4, 4]` | Позиции ключей для данного запроса |
| `context = weights @ v` | `[1, 2, 4, 4]` | Координаты взвешенной суммы внутри головы |
| Выход после `merge_heads` и линейной проекции | `[1, 4, 8]` | Координаты выходного вектора токена |

Перед вычислением оценок RoPE поворачивает пары координат в `q` и `k`
в соответствии с позицией токена. Размерность головы должна быть чётной.
Каждая голова вычисляет `q @ k.transpose(-2, -1)` и делит оценки на
`√head_dim` (в демо это 2). Маска подставляет `-inf` строго выше диагонали.
После softmax по последней оси веса будущих токенов равны нулю, а сумма весов
в каждой строке равна единице. У первого токена единственный доступный ключ,
поэтому его контекст в каждой голове совпадает с его вектором `v`.

### Пошаговое демо внимания

Из корня репозитория, в окружении с PyTorch и со словарём
`runs/tinystories/tokenizer.json` из этапа 2, выполните команду

```bash
PYTHONPATH=src .venv/bin/python scripts/demo_embeddings_and_qkv.py
```

Демо выводит маску в составе матрицы оценок, веса второго запроса и суммы
весов по ключам. В конце скрипт вызывает слой целиком через `y = attention(x)`
и сравнивает выход с ручным расчётом на тех же весах через
`torch.testing.assert_close`. Форма результата — `torch.Size([1, 4, 8])`.
Численные значения весов внимания зависят
от случайной инициализации параметров.

## Этап 4. Предобучение на TinyStories

Для этого прогона использованы английские TinyStories-train.txt и TinyStories-valid.txt
из [репозитория авторов](https://huggingface.co/datasets/roneneldan/TinyStories/tree/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64).
Команды запускаются из корня проекта в Python 3.12 с PyTorch 2.15.0.
Словарь этапа 2 содержит 512 токенов. SHA-256 его JSON равен
`4b07ea8a22c812e2d4b9de1a7947947c09343e639529d59cfc0f725fa9379c51`.

### Подготовка данных

```bash
export PYTHONPATH=src
base=https://huggingface.co/datasets/roneneldan/TinyStories/resolve/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64
mkdir -p data/raw
curl -fLsS --range 0-4194303 --max-filesize 4194304 "$base/TinyStories-train.txt" -o data/raw/train.prefix
curl -fLsS --range 0-131071 --max-filesize 131072 "$base/TinyStories-valid.txt" -o data/raw/valid.prefix
.venv/bin/python scripts/pretrain.py prepare
```

Команда сохраняет отдельные потоки ID для train и validation. Каждая полная история
заканчивается одним EOS (256). Оборванный хвост диапазона байтов отбрасывается.
Получилось 4 948 историй и 1 816 059 токенов в train, 182 истории и 52 948 токенов
в validation. Батчи идут последовательно. После последнего полного батча курсор
возвращается в начало потока. Номер шага определяет следующий батч при возобновлении.

Если словарь этапа 2 отсутствует, его точную копию для команды `prepare`
можно извлечь из загруженного чекпойнта:

```bash
.venv/bin/python -c 'from pathlib import Path; import torch; p = Path("runs/tinystories/english.pt"); p.with_name("tokenizer.json").write_bytes(torch.load(p, map_location="cpu", weights_only=True)["tokenizer_json"])'
```

### Отладка на одном батче

```bash
PYTHONPATH=src .venv/bin/python scripts/pretrain.py debug
```

Быстрая конфигурация, один батч из 16 токенов, 300 шагов AdamW, seed 42.
Cross-entropy на том же батче снизилась с 6.23253 до 0.00369.
Первый токен `One` вышел из окна, а последний токен `oom` дополнил слово `room`.
В коде также проверяется точное равенство ID `x[:, 1:]` и `y[:, :-1]`.

```text
x = 'One day, a little girl named Lily found a needle in her r'
y = ' day, a little girl named Lily found a needle in her room'
```

### Обучение на корпусе

Целевая конфигурация содержит 10 844 160 уникальных параметров. На Apple MPS
скорость составила 14 116 токенов/с на четырёх шагах после двух шагов прогрева.
Батч содержит четыре последовательности по 256 токенов. AdamW использует
learning rate 0.0007, weight decay 0.01 и отсечение нормы градиента на 1.0.
Начальное стандартное отклонение общей матрицы эмбеддингов и выходной проекции равно 0.02.

Для повторного прогона команды ниже используют отдельный файл. На машине с CPU
можно подставить `cpu` вместо `mps`. Аргумент `--tokens` задаёт суммарный бюджет
обновлений в токенах, включая уже выполненные шаги.

```bash
export PYTHONPATH=src
ckpt=runs/tinystories/reproduction.pt
.venv/bin/python scripts/pretrain.py --device mps benchmark
.venv/bin/python scripts/pretrain.py --device mps train --tokens 262144 --save-every 256 --checkpoint "$ckpt"
.venv/bin/python scripts/pretrain.py --device mps train --resume --tokens 1572864 --save-every 256 --checkpoint "$ckpt"
.venv/bin/python -m unittest discover -s tests -v
```

Чекпойнт содержит веса, состояние AdamW, номер шага, счётчик токенов и бюджет,
конфигурацию, размер батча, результаты оценки, точные байты JSON токенизатора
и SHA-256 словаря и исходных фрагментов корпуса. Запись атомарная.
При возобновлении проверяются отпечатки данных и размер батча.
Train и validation loss — средняя cross-entropy на первых восьми батчах
соответствующего потока (8 192 целевых токена на split) в режиме eval.

| Точка измерения | Шаг | Обработано токенов | Train loss | Validation loss |
|---|---:|---:|---:|---:|
| Перед загрузкой в новом процессе | 256 | 262 144 | 3.84533 | 3.76262 |
| Чекпойнт исходного прогона | 1 536 | 1 572 864 | 2.57586 | 2.42383 |
| После всех полных батчей первого прохода | 1 773 | 1 815 552 | 2.50415 | 2.37778 |

Бюджет 1 572 864 токена выполнен за один неполный проход по подготовленному
train. Файл результата — `runs/tinystories/english.pt` (130 256 559 байт),
SHA-256 `03225c7aa64b64a2ec2a34e9a3f9afc293ef6891711c5cf8b0737a94ef77d8e0`.

Продолжение с шага 1 536 использовало ещё 237 полных батчей (242 688 целевых
токенов). В конце подготовленного train осталось 506 целей для неполного батча.
Результат сохранён в `runs/tinystories/english-step1773.pt`, SHA-256
`beac42290aa4236bd9f365bc114d81688b5df6efeb88708f6132cd160900a9ee`.
Для воспроизведения продолжения на копии исходного чекпойнта:

```bash
export PYTHONPATH=src
ckpt=runs/tinystories/reproduction-step1773.pt
cp -n runs/tinystories/english.pt "$ckpt"
.venv/bin/python scripts/pretrain.py --device mps train --checkpoint "$ckpt" --resume --tokens 1815552 --save-every 256
.venv/bin/python scripts/pretrain.py generate --checkpoint "$ckpt"
```

### Генерация из сохранённого чекпойнта

```bash
PYTHONPATH=src .venv/bin/python scripts/pretrain.py generate --checkpoint runs/tinystories/english.pt
```

Команда запускает на CPU три фиксированных начала с seed 42, температурой 0.7
и лимитом 48 новых токенов. Параметр `--prompt` можно повторять. При температуре
0 выбирается наиболее вероятный токен. Каждый шаг заново обрабатывает весь
префикс, включая сгенерированные токены. Остановка происходит по EOS или лимиту.
Префикс для каждого вызова должен помещаться в контекст модели. Словарь
загружается из чекпойнта, поэтому для генерации достаточно кода проекта и файла весов.

Фрагменты фактических продолжений (до первого перевода строки):

| Начало | Продолжение |
|---|---|
| Once upon a time | , Mammy and Pandy. The childre were so yarge and carefully. |
| One day, Lily | and his mom said, "Yes, Mommy. It was a beautiful," her mom said Mabby. |
| The little dog | was delvoious, sounding a long time, and said yes. |

### Продолжение на новых историях

После шага 1 773 train расширен до первых 12 МиБ той же ревизии TinyStories.
Получилось 13 917 полных историй и 5 440 823 токена. При первом возобновлении
с расширенным train аргумент `--previous-data` указывает на прежние подготовленные
данные. Скрипт проверяет отпечатки из чекпойнта, все 1 816 059 ID прежнего
префикса, словарь и validation. Следующий батч обрабатывает сначала 506
оставшихся целей прежнего фрагмента, затем цели из добавленной части.
Суммарный бюджет выбран равным 4 194 304 целевым токенам.

```bash
export PYTHONPATH=src
base=https://huggingface.co/datasets/roneneldan/TinyStories/resolve/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64
curl -fLsS --range 4194304-12582911 --max-filesize 8388608 "$base/TinyStories-train.txt?part=4to12" -o data/raw/train-4to12.part
cat data/raw/train.prefix data/raw/train-4to12.part > data/raw/train-12m.prefix
packed=runs/tinystories/packed-12m.pt
ckpt=runs/tinystories/reproduction-step4096.pt
.venv/bin/python scripts/pretrain.py --data "$packed" prepare --train data/raw/train-12m.prefix
cp -n runs/tinystories/english-step1773.pt "$ckpt"
.venv/bin/python scripts/pretrain.py --device mps --data "$packed" train --resume --previous-data runs/tinystories/packed.pt --tokens 4194304 --save-every 512 --checkpoint "$ckpt"
.venv/bin/python scripts/pretrain.py generate --checkpoint "$ckpt"
```

| Шаг | Обработано целей | Train (8 192) | Validation (8 192) | Validation (все 52 947) |
|---:|---:|---:|---:|---:|
| 1 773 | 1 815 552 | 2.50415 | 2.37778 | 2.30070 |
| 4 096 | 4 194 304 | 2.08430 | 1.99797 | 1.94136 |

Для оценки по всему подготовленному validation команда `validate` использует
каждую цель один раз и взвешивает loss по числу токенов, включая хвост потока.

```bash
PYTHONPATH=src .venv/bin/python scripts/pretrain.py --data runs/tinystories/packed-12m.pt validate --checkpoint runs/tinystories/english-step4096.pt
```

Чекпойнт `runs/tinystories/english-step4096.pt` имеет SHA-256
`7ca1ba80b7db9e2b9e8970e4bb6e80579ec4cf591ac5269ee281f5020d2c157e`.

## Генерация с KV-cache

```bash
export PYTHONPATH=src
ckpt=runs/tinystories/english-step4096.pt
.venv/bin/python scripts/pretrain.py generate --checkpoint "$ckpt" --kv-cache
.venv/bin/python scripts/pretrain.py generate --checkpoint "$ckpt"
.venv/bin/python scripts/benchmark_kv_cache.py --checkpoint "$ckpt" --device cpu
.venv/bin/python -m unittest discover -s tests -v
```

Первая команда генерации обрабатывает промпт целиком, затем подаёт по одному
новому ID. Вторая пересчитывает весь префикс на каждом шаге. В кеше каждого
слоя лежат K после RoPE и исходные V. Если кеш уже содержит P позиций,
новые Q и K получают позиции начиная с P. Для блока из Q новых токенов маска
имеет форму `[Q, P + Q]`: строка i видит ключи с индексами от 0 до P + i
включительно. При Q = 1 все доступные ключи уже допустимы.
Кеш принадлежит одному вызову генерации. Общий предел контекста — 256 позиций.

Тест в eval сравнивает логиты через `torch.testing.assert_close` для промпта,
продолжения блоком и одиночных шагов до 256 токенов. Каждый результат сверяется
с полным пересчётом соответствующего префикса. Ещё один входной токен сверх
лимита вызывает ошибку. На обученном чекпойнте после промпта из 240 токенов
максимальная абсолютная разница за 16 одиночных шагов составила 0.00000811 (CPU, FP32).

### Время и память

Чекпойнт шага 4 096, CPU arm64, PyTorch 2.15.0, четыре потока, FP32,
батч 1. Для каждой длины и каждого режима бенчмарк выполняет два прогрева и
семь измерений с чередованием порядка. В таблице приведены медиана времени
обработки промпта и скорость по медиане времени 16 следующих шагов. Каждый
такой шаг включает argmax и один вызов модели. Для сравнимой длины замера
бенчмарк всегда выполняет 16 шагов, включая случай предсказания EOS.
Токенизация и загрузка весов находятся вне таймера. На MPS и CUDA скрипт
синхронизирует устройство на границах замеров.

| Токенов промпта | Промпт целиком, мс | Промпт с кешем, мс | Полный пересчёт, ток/с | С кешем, ток/с | KV после промпта → после 16 шагов, КиБ |
|---:|---:|---:|---:|---:|---:|
| 16 | 4.85 | 5.12 | 188.3 | 410.0 | 288 → 576 |
| 96 | 9.51 | 9.40 | 92.5 | 366.5 | 1 728 → 2 016 |
| 240 | 17.33 | 18.71 | 57.6 | 318.0 | 4 320 → 4 608 |

На один токен в кеше приходится 18 КиБ: K и V × 6 слоёв × 384 координаты ×
4 байта. Итоговый размер получен суммированием байтов удерживаемых тензоров.
Временные выделения при конкатенации и остальная память модели учитываются отдельно от KV.
