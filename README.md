# WAMler

**WAMler** is a family of compact open language models developed from scratch by
the **starlelab** studio. Founded and led by **gplyno**.

[![WAMler](WAMler.png)](WAMler.png)

WAMler models are designed to run **locally** in [LM Studio](https://lmstudio.ai/)
and other GGUF-compatible tools.

---

## Models

| Model | Params | Layers | Context | Data | Status |
|---|---|---|---|---|---|
| `WAMler-v1` | ~180M | 12 | 1024 | TinyStories + dialogues | trained, legacy |
| `WAMler-v2` | **503M (0.5B)** | 28 | 1024 | Wikipedia + Cosmopedia + Python + FineWeb-Edu | training |

### v2 (0.5B) — current generation

- Decoder-only transformer, Llama-compatible semantics:
  RMSNorm, RoPE (`rotate_half`), SwiGLU, 16 heads, `head_dim = 64`, no biases.
- Byte-level BPE tokenizer with 16k vocabulary.
- Chat special tokens: `<|endoftext|>` = 0, `<|user|>` = 1, `<|assistant|>` = 2.
- Knows its identity: `WAMler-0.5b`, made by **starlelab**, founder **gplyno**.
- Exported to GGUF with llama.cpp's official converter, so LM Studio loads it
  correctly (v1 used a hand-written GGUF with a broken tokenizer declaration).

Full details and commands: [`v2/README.md`](v2/README.md).

---

## Repository layout

```
v1/                 first-generation model (~180M), training code and tokenizer
v2/                 0.5B model: data pipeline, training, export, chat
web/                bilingual (EN/RU) landing page
llama.cpp/          external checkout used for GGUF conversion (git-ignored)
```

Large artifacts (datasets, checkpoints, GGUF files) are **not** committed.

---

## Quick start (v2)

```bash
cd v2
pip install -r requirements.txt

python download_data.py                    # download the training mix (~8 GB)
python train_tokenizer.py                  # 16k BPE tokenizer
python prepare_dataset.py --family wiki --tokens 200000000
python prepare_dataset.py --family cosmo --tokens 600000000
python prepare_dataset.py --family py   --tokens 200000000
python prepare_dataset.py --merge
python train.py --steps 20000 --batch-size 4 --grad-accum 2 --seq-len 1024
```

Chat with a checkpoint:

```bash
python chat.py --checkpoint checkpoints/best.pt
```

Export for LM Studio:

```bash
python export_gguf.py --checkpoint checkpoints/best.pt --name wamler-0.5b
```

---

## На русском

WAMler — семейство компактных открытых языковых моделей студии **starlelab**
(основатель — **gplyno**). Второе поколение `WAMler-0.5b` — модель на 503 млн
параметров, обученная на смеси Википедии, учебников, Python-кода и веб-страниц.
Запускается локально в LM Studio через GGUF. Подробности — в
[`v2/README.md`](v2/README.md).

---

## Contacts

- Author: [gplyno](https://github.com/gplyno)
- Repository: [github.com/gplyno/WAMler](https://github.com/gplyno/WAMler)

*WAMler is an experimental project. Use at your own risk.*
