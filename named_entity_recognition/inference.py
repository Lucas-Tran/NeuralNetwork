from model import NamedEntityRecognition
from word2idx import word2idx
import torch
import re

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from select_device import select_device
from storage import load_data

RED = "\033[31m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
BLUE = "\033[34m"
DEFAULT = "\033[0m"

CLASS2COLOR = [DEFAULT, RED, RED, GREEN, GREEN, YELLOW, YELLOW, BLUE, BLUE]

if __name__ == "__main__":
    device = select_device()
    checkpoint = load_data(device)
    vocab = word2idx(checkpoint["word2vec"])
    model = NamedEntityRecognition(len(vocab)).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    print(f"{RED}RED = Person Name")
    print(f"{GREEN}GREEN = Organization Name")
    print(f"{YELLOW}YELLOW = Location Name")
    print(f"{BLUE}BLUE = Misc Name{DEFAULT}")

    with torch.no_grad():
        while True:
            input_text = input("Enter a sentence: ").strip()
            if input_text.lower() == "exit":
                break

            words = re.findall(r"\w+(?:['-]\w+)*|[^\w\s]", input_text)

            if not words:
                continue

            tokens = [vocab[word] for word in words]
            logits = model(torch.tensor([tokens], dtype=torch.long).to(device))
            classes = torch.argmax(logits, dim=2).squeeze(0).cpu()
            for i, word in enumerate(words):
                print(f"{CLASS2COLOR[classes[i]]}{word}", end=" ")
            print(f"{DEFAULT}")