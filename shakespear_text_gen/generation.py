from model import ShakespeareTextGen
import torch
import time


import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from storage import load_data
from select_device import select_device

LENGTH = 300

if __name__ == "__main__":
    device = select_device()
    checkpoint = load_data(device)
    idx_to_char = checkpoint["idx_to_char"]
    model = ShakespeareTextGen(len(idx_to_char)).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    first_char = input("Enter first character: ")

    def find_index(char):
        for idx, c in checkpoint["idx_to_char"].items():
            if c == char:
                return idx
        raise ValueError(f"Unknown character {char}")

    cur_char = find_index(first_char)
    hidden = None
    print(first_char, end="", flush=True)

    if (len(sys.argv) > 1):
        temperature = float(sys.argv[1])
    else:
        temperature = 0.2

    try:
        while True:
            with torch.no_grad():
                x = torch.tensor([[cur_char]], dtype=torch.long, device=device)
                x_one_hot = torch.nn.functional.one_hot(x, len(idx_to_char)).float()
                logits, hidden = model(
                    x_one_hot.to(device),
                    hidden
                )
                distribution = torch.nn.functional.softmax(logits[:, -1, :] / temperature, dim=-1)
                cur_char = torch.multinomial(distribution, 1).item()
                print(idx_to_char[cur_char], end="", flush=True)
                time.sleep(0.03)
    except KeyboardInterrupt:
        print("\nText Generation Stopped")