import json
from shakespear_dataset import ShakespeareDataset
from torch.utils.data import DataLoader
from model import ShakespeareTextGen
from torch.nn import CrossEntropyLoss
import torch

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from select_device import select_device
from gradient_decent import gradient_decent
from error_percentage import calculate_error_multiple_classes_multiple_outputs

if __name__ == "__main__":
    with open("hyperparameters.json", "r") as f:
        hyperparameters = json.load(f)
    hyperparams_train = hyperparameters["train"]
    hyperparams_data = hyperparameters["data"]

    train_dataset = ShakespeareDataset(split="train", seq_len=hyperparameters["seq_len"], stride=hyperparameters.get("stride"))
    dev_dataset = ShakespeareDataset(split="dev", seq_len=hyperparameters["seq_len"], stride=hyperparameters.get("stride"))

    device = select_device()
    persistent_workers = hyperparams_data["num_workers"] > 0
    pin_memory = device.type == "cuda"

    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        persistent_workers=persistent_workers,
        pin_memory=pin_memory,
        **hyperparams_data
    )

    dev_loader = DataLoader(
        dev_dataset,
        shuffle=False,
        persistent_workers=persistent_workers,
        pin_memory=pin_memory,
        **hyperparams_data
    )

    model = ShakespeareTextGen(vocab_size=len(train_dataset.char_to_idx)).to(device)

    ce = CrossEntropyLoss()

    def seq_cross_entropy(logits, targets):
        return ce(logits[0].transpose(1, 2), targets)

    def error_func_wrapper(output, targets):
        return calculate_error_multiple_classes_multiple_outputs(output[0], targets)

    gradient_decent(
        device=device,
        model=model,
        train_loader=train_loader,
        dev_loader=dev_loader,
        cost_func=seq_cross_entropy,
        hyperparameters=hyperparams_train,
        error_func=calculate_error_multiple_classes_multiple_outputs
    )
    torch.save({
        "model_state_dict": model.state_dict(),
        "idx_to_char": train_dataset.idx_to_char
    }, "model.pth")