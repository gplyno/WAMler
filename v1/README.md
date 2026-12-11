# WAMler v1

> **WAMler v1** — первая модель WAMler. Небольшой трансформер (~180M параметров),
> обученный с нуля на английском языке. Уже умеет писать настоящие английские
> слова и строить простые фразы. Первый шаг к собственной ИИ.

<p align="center">
  <img alt="params" src="https://img.shields.io/badge/params-~180M-blue">
  <img alt="arch" src="https://img.shields.io/badge/architecture-LLaMA--style%20Transformer-purple">
  <img alt="lang" src="https://img.shields.io/badge/language-English-green">
  <img alt="format" src="https://img.shields.io/badge/export-GGUF%20%2F%20LM%20Studio-orange">
  <img alt="license" src="https://img.shields.io/badge/license-MIT-lightgrey">
</p>

---

## О проекте

**WAMler v1** — это полностью самобытная модель, написанная с нуля: свой
токенизатор, своя архитектура, свой цикл обучения и конвертер в GGUF. Никаких
готовых весов — всё обучено с нуля на открытых текстовых данных.

Цель первой версии — **научиться писать связные английские слова** (пусть пока
не идеально осмысленные). Дальнейшие версии будут масштабироваться.

### Ключевые характеристики

| Параметр | Значение |
|---|---|
| Параметров | **~180 млн** |
| Архитектура | LLaMA-style decoder-only Transformer |
| Нормализация | RMSNorm (pre-norm) |
| Активация FFN | SwiGLU |
| Позиции | RoPE (Rotary Positional Embeddings) |
| Attention | Multi-Head Causal Self-Attention |
| Слоёв | 12 |
| Голов внимания | 12 (head_dim = 64) |
| Размерность (d_model) | 768 |
| FFN (intermediate) | 2048 |
| Контекст | 1024 токена |
| Токенизатор | Byte-level BPE, vocab ≈ 8192 |
| Язык | Английский |
| Формат экспорта | GGUF (llama.cpp) → LM Studio |

---

## Данные

Обучение идёт на сбалансированной смеси английских текстов:

- **TinyStories** — простые связные рассказы (чистые английские слова);
- **Разговорный/инструктивный корпус** — обычные повседневные диалоги и вопросы.

Смесь даёт «средний» стиль: не только сказки и не только пьесы, а живой
разговорный английский.

> Данные не входят в репозиторий — скрипт `download_data.py` скачает их сам.

---

## Быстрый старт

### 1. Требования

- Python 3.10+ (проверено на 3.14)
- NVIDIA GPU с CUDA (обучение), либо CPU (медленно)
- ~4 ГБ видеопамяти достаточно для fp16-обучения модели этого размера

### 2. Установка

```bash
python3 -m venv .venv
source .venv/bin/activate

# PyTorch с CUDA (пример для CUDA 12.8)
pip install --index-url https://download.pytorch.org/whl/cu128 torch

# Остальные зависимости
pip install -r requirements.txt
```

### 3. Скачивание данных

```bash
python download_data.py
```

### 4. Обучение токенизатора

```bash
python train_tokenizer.py
```

### 5. Обучение модели

```bash
# быстрый прогон (~1 час)
python train.py --steps 3000 --batch-size 32 --grad-accum 2

# сбалансированный прогон
python train.py --steps 30000 --batch-size 32 --grad-accum 2
```

Чекпоинты сохраняются в `checkpoints/`.

### 6. Генерация текста

```bash
python generate.py --prompt "Once upon a time" --max-new-tokens 200
```

### 7. Экспорт в GGUF для LM Studio

```bash
python export_gguf.py --checkpoint checkpoints/wamler_best.pt --out exports/wamler-v1.fp16.gguf
```

Затем в **LM Studio** → *My Models* → положите `.gguf` в папку моделей и
загрузите. Модель появится в списке для чата.

---

## Структура проекта

```
v1/
├── model.py            # архитектура WAMler (LLaMA-style transformer)
├── train_tokenizer.py  # обучение byte-level BPE токенизатора
├── download_data.py    # скачивание и подготовка данных
├── prepare_dataset.py  # токенизация корпуса → dataset.pt
├── train.py            # цикл обучения (CUDA, mixed precision)
├── generate.py         # генерация текста из чекпоинта
├── export_gguf.py      # конвертация чекпоинта в GGUF (llama.cpp)
├── requirements.txt
└── README.md
```

---

## Как это работает

1. **Токенизатор** — byte-level BPE на ~8k токенов. Byte-level означает
   полное покрытие любого текста (без `<unk>`), совместимо с llama.cpp.
2. **Модель** — классический decoder-only Transformer в стиле LLaMA: pre-norm
   RMSNorm, RoPE, SwiGLU-FFN, причинно-маскированное self-attention.
3. **Обучение** — next-token prediction (cross-entropy), AdamW, косинусный
   планировщик LR, mixed precision (fp16/bf16), gradient accumulation.
4. **Экспорт** — веса конвертируются в GGUF через `gguf`-пакет; метаданные
   (архитектура LLaMA) совместимы с llama.cpp и LM Studio.

---

## Roadmap

- [x] Архитектура и обучение WAMler v1 (~180M)
- [x] Собственный BPE-токенизатор
- [x] Смешанный англоязычный датасет
- [x] Экспорт в GGUF для LM Studio
- [ ] WAMler v2 — больше параметров и данных
- [ ] Инструкт-тюнинг (диалоговый режим)
- [ ] Мультиязычность

---

## Лицензия

MIT. Обучающие данные принадлежат их авторам (TinyStories и др.).
