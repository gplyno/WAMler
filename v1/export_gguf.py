#!/usr/bin/env python3
"""Export WAMler v1 to GGUF with standard Llama metadata for LM Studio compatibility."""
import os
import argparse
import torch
import gguf
import numpy as np
from model import WAMler, WamlConfig

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=str, required=True)
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    # Load pt
    ck = torch.load(args.checkpoint, map_location="cpu")
    cfg = WamlConfig(**ck["config"])
    model = WAMler(cfg)
    model.load_state_dict(ck["model"])
    
    writer = gguf.GGUFWriter(args.out, "llama")
    
    # Standard Llama Metadata
    writer.add_name("WAMler-v1")
    writer.add_context_length(cfg.max_seq_len)
    writer.add_embedding_length(cfg.n_embd)
    writer.add_block_count(cfg.n_layer)
    writer.add_feed_forward_length(cfg.n_intermediate)
    writer.add_head_count(cfg.n_head)
    writer.add_head_count_kv(cfg.n_head)
    writer.add_layer_norm_rms_eps(1e-5)
    writer.add_rope_dimension_count(cfg.n_embd // cfg.n_head)
    
    # Add tokenizer (essential for LM Studio)
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file("tokenizer/tokenizer.json")
    vocab_size = tok.get_vocab_size()
    tokens = []
    scores = []
    toktypes = []
    for i in range(vocab_size):
        token = tok.id_to_token(i)
        tokens.append(token.encode("utf-8"))
        scores.append(0.0) # Dummy scores for BPE
        toktypes.append(1) # Normal token
    writer.add_token_list(tokens)
    writer.add_token_scores(scores)
    writer.add_token_types(toktypes)
    writer.add_tokenizer_model("llama") # Tell it to use byte-level BPE
    
    # Map our tensor names to standard llama.cpp names
    state_dict = model.state_dict()
    for name, param in state_dict.items():
        w = param.detach().to(torch.float16).numpy()
        
        # Mapping logic
        new_name = name
        if name == "tok_emb.weight": new_name = "token_embd.weight"
        elif name == "norm.weight": new_name = "output_norm.weight"
        elif name == "lm_head.weight": new_name = "output.weight"
        elif "blocks." in name:
            layer_idx = name.split(".")[1]
            rest = ".".join(name.split(".")[2:])
            if rest == "norm1.weight": new_name = f"blk.{layer_idx}.attn_norm.weight"
            elif rest == "norm2.weight": new_name = f"blk.{layer_idx}.ffn_norm.weight"
            elif rest == "attn.proj.weight": new_name = f"blk.{layer_idx}.attn_output.weight"
            elif rest == "mlp.gate_proj.weight": new_name = f"blk.{layer_idx}.ffn_gate.weight"
            elif rest == "mlp.up_proj.weight": new_name = f"blk.{layer_idx}.ffn_up.weight"
            elif rest == "mlp.down_proj.weight": new_name = f"blk.{layer_idx}.ffn_down.weight"
            elif rest == "attn.qkv.weight":
                # Need to split QKV into three tensors
                q, k, v = np.split(w, 3, axis=0)
                writer.add_tensor(f"blk.{layer_idx}.attn_q.weight", q)
                writer.add_tensor(f"blk.{layer_idx}.attn_k.weight", k)
                writer.add_tensor(f"blk.{layer_idx}.attn_v.weight", v)
                continue # Already added
        
        writer.add_tensor(new_name, w)
    
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"[export] SUCCESS: WAMler v1 converted to standard GGUF -> {args.out}")

if __name__ == "__main__":
    main()
