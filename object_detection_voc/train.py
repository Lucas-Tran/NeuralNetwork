import json
from torch.utils.data import DataLoader
import torch
from YOLO_Dataset import YOLO_Dataset
from YOLOv8GridDetector import YOLOv8GridDetector
from YOLO_Loss import YOLO_Loss
from Yolo_Augmentation import YOLO_Augmentation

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

    model = YOLOv8GridDetector().to(device)
    gradient_decent(
        device,
        model,
        train_loader,
        dev_loader,
        YOLO_Loss(**hyperparameters["loss_function"]),
        hyperparams_train,
        augmentation=YOLO_Augmentation().to(device),
        augment_target=True
    )
    torch.save(model.state_dict(), "model.pth")