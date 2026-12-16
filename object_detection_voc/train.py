import json
from torch.utils.data import DataLoader
import torch
from general import YOLO_Loss, get_model, YOLO_Dataset
import kornia.augmentation as K

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from select_device import select_device
from gradient_decent import gradient_decent


if __name__ == "__main__":
    with open("hyperparameters.json", "r") as f:
        hyperparameters = json.load(f)
    hyperparams_data = hyperparameters["data"]
    hyperparams_train = hyperparameters["train"]

    device = select_device()

    train_dataset = YOLO_Dataset(split="train")

    dev_dataset = YOLO_Dataset(split="val")

    pin_memory = device.type == "cuda"

    train_loader = DataLoader(
        train_dataset,
        batch_size=hyperparams_data["batch_size"],
        shuffle=True,
        num_workers=hyperparams_data["num_workers"],
        persistent_workers=hyperparams_data["num_workers"] > 0,
        pin_memory=pin_memory
    )

    dev_loader = DataLoader(
        dev_dataset,
        batch_size=hyperparams_data["batch_size"],
        shuffle=False,
        num_workers=hyperparams_data["num_workers"],
        persistent_workers=hyperparams_data["num_workers"] > 0,
        pin_memory=pin_memory
    )

    aug = K.AugmentationSequential(
        K.ColorJiggle(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1, p=0.8),
        K.RandomGrayscale(p=0.15),
        K.RandomGaussianBlur((3, 3), (0.1, 2.0), p=0.2),
        data_keys=["input"]
    ).to(device)

    model = get_model().to(device)
    gradient_decent(
        device,
        model,
        train_loader,
        dev_loader,
        YOLO_Loss(**hyperparameters["loss_function"]),
        hyperparams_train,
        augmentation=aug
    )
    torch.save(model.state_dict(), "model.pth")