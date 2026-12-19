from torch.utils.data import DataLoader, random_split
from Oxford_Dataset import Oxford_Dataset
from torch.nn import CrossEntropyLoss
import json
from torch import save, Generator

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from select_device import select_device
from ModelUNet import ModelUNet
from gradient_decent import gradient_decent

if __name__ == "__main__":
    with open("hyperparameters.json") as f:
        hyperparameters = json.load(f)
    hyperparams_train = hyperparameters["train"]
    hyperparams_data = hyperparameters["data"]

    full_dataset = Oxford_Dataset("trainval")
    train_size = int(0.85 * len(full_dataset))
    dev_size = len(full_dataset) - train_size
    train_dataset, dev_dataset = random_split(
        full_dataset,
        [train_size, dev_size],
        generator=Generator().manual_seed(42)
    )

    device = select_device()

    train_loader = DataLoader(
        train_dataset,
        batch_size=hyperparams_data["batch_size"],
        shuffle=True,
        num_workers=hyperparams_data["num_workers"],
        persistent_workers=hyperparams_data["num_workers"] > 0,
        pin_memory=device.type == "cuda"
    )

    dev_loader = DataLoader(
        dev_dataset,
        batch_size=hyperparams_data["batch_size"],
        shuffle=False,
        num_workers=hyperparams_data["num_workers"],
        persistent_workers=hyperparams_data["num_workers"] > 0,
        pin_memory=device.type == "cuda"
    )

    model = ModelUNet("architecture.json").to(device)
    gradient_decent(
        device=device,
        model=model,
        train_loader=train_loader,
        dev_loader=dev_loader,
        hyperparameters=hyperparams_train,
        cost_func=CrossEntropyLoss()
    )
    save(model.state_dict(), "model.pth")