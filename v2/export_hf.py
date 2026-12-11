#!/usr/bin/env python3
"""Convert a WAMler v2 PyTorch checkpoint to HuggingFace Llama format.

The result can be fed to llama.cpp's ``convert_hf_to_gguf.py`` (and thus
loaded by LM Studio).  Weights are written as float16 safetensors.

Usage:
    python export_hf.py --checkpoint checkpoints/best.pt --out hf_format
"""
import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import save_file

from model import WAMler, WamlConfig

BASE = Path(__file__).resolve().parent

# Map WAMler parameter names -> HuggingFace LlamaForCausalLM names.
DIRECT = {
    "input_layernorm.weight": "input_layernorm.weight",
    "post_attention_layernorm.weight": "post_attention_layernorm.weight",
    "self_attn.q_proj.weight": "self_attn.q_proj.weight",
    "self_attn.k_proj.weight": "self_attn.k_proj.weight",
    "self_attn.v_proj.weight": "self_attn.v_proj.weight",
    "self_attn.o_proj.weight": "self_attn.o_proj.weight",
    "mlp.gate_proj.weight": "mlp.gate_proj.weight",
    "mlp.up_proj.weight": "mlp.up_proj.weight",
    "mlp.down_proj.weight": "mlp.down_proj.weight",
}

CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "{% if message['role'] == 'user' %}<|user|>{{ message['content'] }}"
    "{% elif message['role'] == 'assistant' %}<|assistant|>{{ message['content'] }}"
    "{% endif %}{% endfor %}"
    "{% if add_generation_prompt %}<|assistant|>{% endif %}"
)


def map_state_dict(sd):
    out = {}
    for k, v in sd.items():
        if k.startswith("_orig_mod."):
            k = k[len("_orig_mod."):]
        if k == "tok_emb.weight":
            name = "model.embed_tokens.weight"
        elif k == "norm.weight":
            name = "model.norm.weight"
        elif k == "lm_head.weight":
            name = "lm_head.weight"
        elif k.startswith("blocks."):
            _, idx, rest = k.split(".", 2)
            if rest not in DIRECT:
                raise KeyError(f"unmapped parameter {k}")
            name = f"model.layers.{idx}.{DIRECT[rest]}"
        else:
            raise KeyError(f"unmapped parameter {k}")
        out[name] = v.detach().to(torch.float16).contiguous()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", default=str(BASE / "hf_format"))
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = WamlConfig(**ck["config"])
    model = WAMler(cfg)
    model.load_state_dict(ck["model"])
    model.eval()

    sd = map_state_dict(model.state_dict())
    save_file(sd, str(out / "model.safetensors"),
              metadata={"format": "pt", "model": "wamler-v2"})

    hf_cfg = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "hidden_size": cfg.n_embd,
        "intermediate_size": cfg.n_intermediate,
        "num_hidden_layers": cfg.n_layer,
        "num_attention_heads": cfg.n_head,
        "num_key_value_heads": cfg.n_head,
        "max_position_embeddings": cfg.max_seq_len,
        "rms_norm_eps": 1e-5,
        "rope_theta": cfg.rope_theta,
        "vocab_size": cfg.vocab_size,
        "tie_word_embeddings": bool(cfg.tie_weights),
        "torch_dtype": "float16",
        "hidden_act": "silu",
        "initializer_range": 0.02,
        "use_cache": True,
        "attention_bias": False,
        "mlp_bias": False,
        "bos_token_id": 0,
        "eos_token_id": 0,
    }
    (out / "config.json").write_text(json.dumps(hf_cfg, indent=2))

    tok_cfg = {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "model_max_length": cfg.max_seq_len,
        "bos_token": "<|endoftext|>",
        "eos_token": "<|endoftext|>",
        "unk_token": "<|endoftext|>",
        "pad_token": "<|endoftext|>",
        "add_bos_token": False,
        "add_eos_token": False,
        "clean_up_tokenization_spaces": False,
        "chat_template": CHAT_TEMPLATE,
    }
    (out / "tokenizer_config.json").write_text(json.dumps(tok_cfg, indent=2))
    (out / "special_tokens_map.json").write_text(json.dumps({
        "bos_token": "<|endoftext|>",
        "eos_token": "<|endoftext|>",
        "unk_token": "<|endoftext|>",
        "pad_token": "<|endoftext|>",
        "additional_special_tokens": ["<|user|>", "<|assistant|>"],
    }, indent=2))
    (out / "generation_config.json").write_text(json.dumps({
        "bos_token_id": 0,
        "eos_token_id": 0,
        "pad_token_id": 0,
        "do_sample": True,
        "temperature": 0.8,
        "top_p": 0.9,
        "repetition_penalty": 1.1,
        "max_new_tokens": 512,
    }, indent=2))

    tok_dir = BASE / "tokenizer" / "tokenizer.json"
    if tok_dir.exists():
        shutil.copyfile(tok_dir, out / "tokenizer.json")
    else:
        raise SystemExit(f"missing {tok_dir}")

    n = sum(v.numel() for v in sd.values())
    print(f"[export] saved {len(sd)} tensors ({n/1e9:.3f}B params) -> {out}")


if __name__ == "__main__":
    main()
