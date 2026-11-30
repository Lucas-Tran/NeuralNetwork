import json
from torch.utils.data import DataLoader
from torchvision.datasets import VOCDetection, wrap_dataset_for_transforms_v2
import torchvision.transforms.v2 as v2
import torch
from general import YOLO_Loss, get_model, IMG_SIZE, GRID_SIZE

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from select_device import select_device
from gradient_decent import gradient_decent


transform = v2.Compose([
    v2.ToImage(),
    v2.Resize((IMG_SIZE, IMG_SIZE), antialias=True),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

def collate_fn(batch):
    images, targets = zip(*batch)
    X = torch.stack(images, dim=0)  # [B, 3, 224, 224]

    Y = torch.zeros((len(targets), 5, GRID_SIZE, GRID_SIZE), dtype=torch.float32)
    for b, target in enumerate(targets):
        for box, label in zip(target["boxes"], target["labels"]):
            xmin, ymin, xmax, ymax = box.tolist()
            x_center = ((xmin + xmax) / 2.0) / IMG_SIZE
            y_center = ((ymin + ymax) / 2.0) / IMG_SIZE
            w = (xmax - xmin) / IMG_SIZE
            h = (ymax - ymin) / IMG_SIZE

            gx = min(int(x_center * GRID_SIZE), GRID_SIZE - 1)
            gy = min(int(y_center * GRID_SIZE), GRID_SIZE - 1)
            x_offset = (x_center * GRID_SIZE) - gx
            y_offset = (y_center * GRID_SIZE) - gy

            Y[b, :, gy, gx] = torch.tensor([float(label), x_offset, y_offset, w, h])

    return X, Y

if __name__ == "__main__":
    with open("hyperparameters.json", "r") as f:
        hyperparameters = json.load(f)
    hyperparams_data = hyperparameters["data"]
    hyperparmas_train = hyperparameters["train"]

    device = select_device()

    train_dataset = wrap_dataset_for_transforms_v2(
        VOCDetection(
            ".",
            year="2012",
            image_set="train",
            download=True,
            transforms=transform
        ),
        target_keys=("boxes", "labels")
    )

    dev_dataset = wrap_dataset_for_transforms_v2(
        VOCDetection(
            ".",
            year="2012",
            image_set="val",
            download=True,
            transforms=transform
        ),
        target_keys=("boxes", "labels")
    )

    pin_memory = device.type == "cuda"

    train_loader = DataLoader(
        train_dataset,
        batch_size=hyperparams_data["batch_size"],
        shuffle=True,
        num_workers=hyperparams_data["num_workers"],
        pin_memory=pin_memory,
        collate_fn=collate_fn
    )

    dev_loader = DataLoader(
        dev_dataset,
        batch_size=hyperparams_data["batch_size"],
        shuffle=False,
        num_workers=hyperparams_data["num_workers"],
        pin_memory=pin_memory,
        collate_fn=collate_fn
    )

    model = get_model().to(device)
    gradient_decent(
        device,
        model,
        train_loader,
        dev_loader,
        YOLO_Loss(),
        hyperparmas_train
    )
    torch.save(model.state_dict(), "model.pth")