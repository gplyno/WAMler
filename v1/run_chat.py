#!/usr/bin/env python3
import torch
import os
import sys
from model import WAMler, WamlConfig
from tokenizers import Tokenizer

def main():
    # Получаем путь к папке, где лежит этот скрипт
    base_dir = os.path.dirname(os.path.abspath(__file__))
    
    ckpt_path = os.path.join(base_dir, "checkpoints/wamler_best.pt")
    tok_path = os.path.join(base_dir, "tokenizer/tokenizer.json")

    if not os.path.exists(ckpt_path) or not os.path.exists(tok_path):
        print(f"Ошибка: не найдены файлы:\n{ckpt_path}\n{tok_path}")
        return

    print("--- Загрузка WAMler v1... ---")
    checkpoint = torch.load(ckpt_path, map_location="cpu")
    cfg = WamlConfig(**checkpoint["config"])
    model = WAMler(cfg)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    tok = Tokenizer.from_file(tok_path)
    
    print("\nWAMler v1 запущен! (введи 'exit' для выхода)")
    while True:
        text = input("\nТы: ")
        if text.lower() == 'exit':
            break
            
        ids = tok.encode(text).ids
        gen_ids = model.generate(ids, max_new_tokens=100)
        print("WAMler:", tok.decode(gen_ids))

if __name__ == "__main__":
    main()
