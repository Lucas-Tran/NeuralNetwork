import json
from torch.utils.data import DataLoader
import torch
from general import YOLO_Loss, get_model, YOLO_Dataset, IMAGENET_MEAN, IMAGENET_STD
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
        pin_memory=pin_memory
    )

    dev_loader = DataLoader(
        dev_dataset,
        batch_size=hyperparams_data["batch_size"],
        shuffle=False,
        num_workers=hyperparams_data["num_workers"],
        pin_memory=pin_memory
    )

    aug = K.AugmentationSequential(
        K.ColorJiggle(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05, p=0.8),
        K.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        data_keys=["input"]
    ).to(device)

    model = get_model().to(device)
    gradient_decent(
        device,
        model,
        train_loader,
        dev_loader,
        YOLO_Loss(obj_weight=1.0, class_weight=1.0, box_weight=5.0),
        hyperparams_train,
        augmentation=aug
    )
    trainable_state = {
        k: v for k, v in model.state_dict().items()
        if k.startswith(("7.", "8."))
    }
    torch.save(trainable_state, "model.pth")