import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from datasets import load_dataset
from torch.nn import BCEWithLogitsLoss
import kornia.augmentation as K
import json
from torchvision.models import resnet18, ResNet18_Weights
from dataset import *

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ModelCNN import ModelCNN
from select_device import select_device
from gradient_decent import gradient_decent
from error_percentage import calculate_error_binary

if __name__ == "__main__":
    with open("use_pretrained.json", "r") as f:
        use_pretrained = json.load(f)["use_pretrained"]

    with open("hyperparameters_pt.json" if use_pretrained else "hyperparameters.json", "r") as f:
        hyperparams = json.load(f)
    hyperparams_train = hyperparams["train"]
    hyperparams_data = hyperparams["data"]

    dataset = load_dataset("theoriclabs/face-or-not")
    train_dataset = FaceDataset(dataset["train"], transform)
    dev_dataset = FaceDataset(dataset["validation"], transform_pt if use_pretrained else transform)

    device = select_device()
    pin_memory = device.type == "cuda"

    train_loader = DataLoader(
        train_dataset,
        batch_size=hyperparams_data["batch_size"],
        shuffle=True,
        num_workers=hyperparams_data["num_workers"],
        pin_memory=pin_memory,
        persistent_workers=hyperparams_data["num_workers"] > 0
    )

    dev_loader = DataLoader(
        dev_dataset,
        batch_size=hyperparams_data["batch_size"],
        shuffle=False,
        num_workers=hyperparams_data["num_workers"],
        pin_memory=pin_memory,
        persistent_workers=hyperparams_data["num_workers"] > 0
    )

    if use_pretrained:
        train_augmentation = K.AugmentationSequential(
            K.RandomHorizontalFlip(p=0.5),
            K.RandomRotation(degrees=20, p=0.5),
            K.RandomResizedCrop(
                size=(128, 128),
                scale=(0.70, 1.0),
                ratio=(0.85, 1.15),
                p=0.6
            ),
            K.ColorJiggle(
                brightness=0.3,
                contrast=0.3,
                saturation=0.2,
                hue=0.05,
                p=0.6
            ),
            K.RandomGrayscale(p=0.15),
            K.RandomErasing(
                scale=(0.02, 0.12),
                ratio=(0.5, 2.0),
                value=0.0,
                p=0.25
            ),
            K.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            data_keys=["input"]
        )
    else:
        train_augmentation = K.AugmentationSequential(
            K.RandomHorizontalFlip(p=0.5),
            K.RandomRotation(degrees=45, p=0.5),
            K.RandomResizedCrop(
                size=(128, 128),
                scale=(0.70, 1.0),
                ratio=(0.85, 1.15),
                p=0.6
            ),
            K.ColorJiggle(
                brightness=0.3,
                contrast=0.3,
                saturation=0.2,
                hue=0.05,
                p=0.6
            ),
            K.RandomGrayscale(p=0.25),
            K.RandomErasing(
                scale=(0.02, 0.12),
                ratio=(0.5, 2.0),
                value=0.0,
                p=0.25
            ),
            data_keys=["input"]
        )
    train_augmentation = train_augmentation.to(device)

    if use_pretrained:
        model = resnet18(weights=ResNet18_Weights.DEFAULT)
        model.fc = torch.nn.Linear(model.fc.in_features, 1)
        for param in model.parameters():
            param.requires_grad = False # 2. Unfreeze only the final residual block (layer4) and the classifier (fc)
        for param in model.layer4.parameters():
            param.requires_grad = True
        for param in model.fc.parameters():
            param.requires_grad = True
    else:
        model = ModelCNN("architecture.json")
    model.to(device)
    gradient_decent(
        device,
        model,
        train_loader,
        dev_loader,
        BCEWithLogitsLoss(),
        hyperparams_train,
        error_func=calculate_error_binary,
        augmentation=train_augmentation
    )
    if use_pretrained:
        partial_state = {
            k: v for k, v in model.state_dict().items()
            if k.startswith(("layer4.", "fc."))
        }
        torch.save(partial_state, "model_pt.pth")
    else:
        torch.save(model.state_dict(), "model.pth")