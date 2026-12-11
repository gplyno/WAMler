#!/usr/bin/env python3
"""WAMler Chat — переносимый клиент для WAMler v1."""
import sys
import os
import argparse
from llama_cpp import Llama

def main():
    parser = argparse.ArgumentParser(description="WAMler v1 Chat")
    parser.add_argument("--model", type=str, default="models/wamler-v1.gguf", help="Путь к файлу модели")
    args = parser.parse_args()

    # Ищем модель в папке проекта, если не указано иное
    model_path = args.model
    if not os.path.exists(model_path):
        print(f"Ошибка: Модель не найдена по пути {model_path}")
        sys.exit(1)

    print(f"--- WAMler v1 Chat (загрузка: {model_path}) ---")
    llm = Llama(
        model_path=model_path,
        n_ctx=1024,
        n_gpu_layers=-1, # Авто-GPU
        verbose=False
    )
    
    print("Чат готов. Введи /exit для выхода.")
    while True:
        try:
            user_input = input("\nВы: ")
            if user_input.lower() in ["/exit", "/quit"]:
                break
            
            print("WAMler: ", end="", flush=True)
            output = llm(f"User: {user_input}\nAssistant:", max_tokens=200, stop=["User:"], stream=True)
            for chunk in output:
                print(chunk["choices"][0]["text"], end="", flush=True)
        except KeyboardInterrupt:
            break
    print("\nПока!")

if __name__ == "__main__":
    main()
