import sys, json, torch
from chat import load_model, stream_reply
from tokenizers import Tokenizer

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = Tokenizer.from_file("tokenizer/tokenizer.json")
    model, cfg = load_model("checkpoints/chat_eval.pt", device)
    
    print("[eval] WAMler 0.5b ready. Оценивай ответы для RLHF датасета.")
    history = ""
    while True:
        try:
            user = input("\nYou: ")
            if user == "/exit": break
            history += f"<|user|>{user}"
            print("AI: ", end="", flush=True)
            reply = stream_reply(model, tok, history, device, 200, 0.7, 50, 0.9, 1.1)
            history += f"<|assistant|>{reply}<|endoftext|>"
            
            rating = input("\nОценка (0-5, где 5 - идеально): ")
            comment = input("Что улучшить? (пропусти, если ок): ")
            with open("feedback.jsonl", "a") as f:
                f.write(json.dumps({"prompt": user, "response": reply, "rating": rating, "comment": comment}) + "\n")
            print("--- Записано ---")
        except: break

if __name__ == "__main__": main()
