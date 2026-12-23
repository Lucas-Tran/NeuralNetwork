from model import ShakespeareTextGen


import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from storage import load_data
from select_device import select_device

LENGTH = 300

if __name__ == "__main__":
    device = select_device()
    checkpoint = load_data(device)
    model = ShakespeareTextGen(len(checkpoint["idx_to_char"])).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    first_char = input("Enter first character: ")

    def find_index(char):
        for c, idx in checkpoint["idx_to_char"].items():
            if c == char:
                return idx
        raise ValueError(f"Unknown character {char}")

    prev_char = find_index(first_char)
    hidden = None

    try:
        while True:

    except KeyboardInterrupt:
        print("\nText Generation Stopped")