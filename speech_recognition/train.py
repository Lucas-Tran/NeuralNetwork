from dataset import SpeechCommandDataset
import model
import json
from torch.utils.data import DataLoader
from torch.nn import CrossEntropyLoss
from torch import save, compile

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from model import SpeechCommandsModel
from select_device import select_device
from gradient_decent import gradient_decent

if __name__ == '__main__':
    with open("hyperparameters.json", "r") as f:
        hyperparameters = json.load(f)
    hyperparams_train = hyperparameters["train"]
    hyperparams_data = hyperparameters["data"]

    train = SpeechCommandDataset("training")
    dev = SpeechCommandDataset("validation")

    device = select_device()
    pin_memory = device.type == "cuda"
    persistent_workers = hyperparams_data["num_workers"] > 0

    train_loader = DataLoader(
        train,
        shuffle=True,
        persistent_workers=persistent_workers,
        pin_memory=pin_memory,
        **hyperparams_data
    )

    dev_loader = DataLoader(
        dev,
        shuffle=False,
        persistent_workers=persistent_workers,
        pin_memory=pin_memory,
        **hyperparams_data
    )

    model = SpeechCommandsModel("architecture.json").to(device)
    compile(model)

    gradient_decent(
        device=device,
        model=model,
        train_loader=train_loader,
        dev_loader=dev_loader,
        cost_func=CrossEntropyLoss(),
        hyperparameters=hyperparams_train,
    )
    save(model.state_dict(), "model.pth")