# WAMler v2 (0.5B)

Второе поколение WAMler — компактная открытая языковая модель на ~503 млн параметров,
обучаемая с нуля на смеси энциклопедических текстов, учебников, кода и веба.

Отличается от v1 принципиально:

| | v1 | v2 |
|---|---|---|
| Параметры | ~180M | **503M (0.5B)** |
| Слои / головы / embd | 12 / 12 / 768 | **28 / 16 / 1024** |
| Данные | TinyStories + диалоги | **Wikipedia + Cosmopedia + Python + FineWeb-Edu** |
| Стиль | детские сказки | факты, объяснения, код |
| RoPE | интерливинг (несовместим с Llama) | **rotate_half (как в HF Llama)** |
| GGUF | самописный, не грузился в LM Studio | **официальный `convert_hf_to_gguf.py`** |
| Личность | нет | **знает имя, студию starlelab и основателя gplyno** |

## Архитектура

Decoder-only transformer в стиле Llama:

- RMSNorm (pre-norm)
- RoPE (`rotate_half`, theta = 10000), контекст 1024
- SwiGLU MLP (`intermediate_size = 4096`)
- MHA: 16 голов, `head_dim = 64`
- без bias, `lm_head` не связан с эмбеддингами
- словарь BPE 16k, спецтокены: `<|endoftext|>`=0, `<|user|>`=1, `<|assistant|>`=2

Такая семантика полностью совпадает с `LlamaForCausalLM`, поэтому веса конвертируются
в GGUF официальным скриптом llama.cpp и загружаются в LM Studio.

## Данные

| Источник | Что даёт | Доля |
|---|---|---|
| WikiText-103 | энциклопедический английский | 15% |
| Cosmopedia-v2 | учебники по науке, математике, коду | 45% |
| Python-Edu | учебный Python-код | 15% |
| FineWeb-Edu | отобранные образовательные веб-страницы | 25% |

Плюс блок self-knowledge (имя модели, `starlelab`, `gplyno`), который вставляется
каждые ~4M токенов.

## Быстрый старт

```bash
# 1. зависимости (используйте venv проекта)
pip install -r requirements.txt

# 2. скачать данные (~8 GB parquet)
python download_data.py

# 3. обучить токенизатор (16k BPE)
python train_tokenizer.py --vocab-size 16384 --sample-mb 200

# 4. токенизировать источники и смешать
python prepare_dataset.py --family wiki  --tokens 150000000
python prepare_dataset.py --family cosmo --tokens 450000000
python prepare_dataset.py --family web   --tokens 250000000
python prepare_dataset.py --family py    --tokens 150000000
python prepare_dataset.py --merge

# 5. обучение
# NOTE: запускать в обычном терминале хоста. Если команду даёт агент из
# OpenCode (Flatpak), нужен `flatpak-spawn --host ...`, иначе CUDA не видна.
./start_training.sh          # resume auto + все флаги уже внутри
# или вручную:
python train.py --steps 60000 --batch-size 24 --grad-accum 1 --seq-len 1024 --grad-checkpoint
# продолжить с самого свежего чекпоинта (выбирается по номеру шага):
python train.py --resume auto

# 6. экспорт в GGUF для LM Studio
python export_gguf.py --checkpoint checkpoints/best.pt --name wamler-0.5b --quant q4_k_m
```

## Диалоговые датасеты (v3, отдельно от текущего претрейна)

`prepare_chat_dataset.py` превращает скачанные диалоговые корпуса в наш
uint16-поток с теми же спецтокенами и шаблоном, но пишет всё в `data_v3/`
и **не трогает** `data/`, на которой учится текущая модель.

```bash
python prepare_chat_dataset.py                      # qa + dialog + friends
python prepare_chat_dataset.py --exclude friends,qa # только диалоги
```

Что получается:

- `data_v3/parts/{qa,dialog,friends}.npy` — по источникам
- `data_v3/train_ids.npy`, `val_ids.npy` — общий поток (round-robin + identity-вставки)
- `data_v3/meta.json` — счётчики и отброшенные примеры
- `data_v3/text/preview.txt` — человекочитаемый превью формата

Это SFT/чат-данные (~5.3M токенов): их стоит подмешивать в новую версию
претрейна небольшим процентом (5–10%) или использовать для дообучения после
претрейна, а не заменять ими основной корпус.

## Чат

```bash
python chat.py --checkpoint checkpoints/best.pt
python chat.py --checkpoint checkpoints/best.pt --prompt "Who are you?"
```

## Чекпоинты

- `checkpoints/latest.pt` — модель + оптимизатор + RNG (для `--resume auto`)
- `checkpoints/latest_model.pt` — только веса, часто
- `checkpoints/best.pt` — лучший по val loss
- `checkpoints/final.pt` — финальный

## LM Studio

1. Соберите или скачайте `llama.cpp` (нужен `convert_hf_to_gguf.py`).
2. `python export_gguf.py --checkpoint checkpoints/best.pt`
3. Положите `exports/wamler-0.5b-f16.gguf` в папку моделей LM Studio.
4. Chat template уже записан в GGUF; при необходимости выберите вручную:

```
<|user|>{prompt}<|assistant|>
```

## Ограничения

0.5B — маленькая модель. При ночном обучении на одном RTX 3060 она получает
порядка 100–200M токенов, чего достаточно для связного текста и базовых знаний,
но недостаточно для надёжных фактов. Обучение можно продолжать: чекпоинты
полностью возобновляемы.

---

Проект студии **starlelab**, основатель и ведущий разработчик — **gplyno**.
