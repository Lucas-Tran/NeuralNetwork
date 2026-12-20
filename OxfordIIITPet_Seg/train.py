from torch.utils.data import DataLoader, random_split, ConcatDataset
from Oxford_Dataset import Oxford_Dataset_Full, Oxford_Dataset, NegativeBackgroundDataset, MEAN, STD
from torch.nn import CrossEntropyLoss
import json
from torch import save, Generator, where
import kornia.augmentation as K
from kornia.losses import DiceLoss
from torchvision.datasets import DTD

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

    pet_dataset = Oxford_Dataset_Full("trainval")
    neg_raw = DTD(root="/content/datasets/DTD", split="train", download=True)
    neg_dataset = NegativeBackgroundDataset(neg_raw, max_samples=600)

    full_dataset = ConcatDataset([pet_dataset, neg_dataset])


    train_size = int(0.85 * len(full_dataset))
    dev_size = len(full_dataset) - train_size
    train_dataset, dev_dataset = random_split(
        full_dataset,
        [train_size, dev_size],
        generator=Generator().manual_seed(42)
    )
    train_dataset = Oxford_Dataset("train", train_dataset)
    dev_dataset = Oxford_Dataset("dev", dev_dataset)

    device = select_device()

    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        persistent_workers=hyperparams_data["num_workers"] > 0,
        pin_memory=device.type == "cuda",
        **hyperparams_data
    )

    dev_loader = DataLoader(
        dev_dataset,
        shuffle=False,
        persistent_workers=hyperparams_data["num_workers"] > 0,
        pin_memory=device.type == "cuda",
        **hyperparams_data
    )

    augmentation = K.AugmentationSequential(
        K.RandomHorizontalFlip(p=0.5),
        K.RandomAffine(
            degrees=15.0,
            translate=(0.08, 0.08),
            scale=(0.9, 1.1),
            padding_mode="zeros"
        ),
        K.ColorJiggle(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05, p=0.8),
        K.Normalize(mean=MEAN, std=STD),
        data_keys=["input", "mask"],
        same_on_batch=False
    ).to(device)

    def augment(image, mask):
        image, mask = augmentation(image, mask)
        mask = where(mask == 0, 2, mask)
        return image, (mask.squeeze(1).long() - 1)


    ce_loss = CrossEntropyLoss()
    dice_loss = DiceLoss()

    def combined_loss(logits, targets):
        return 0.5 * ce_loss(logits, targets) + 0.5 * dice_loss(logits, targets)

    model = ModelUNet("architecture.json").to(device)
    gradient_decent(
        device=device,
        model=model,
        train_loader=train_loader,
        dev_loader=dev_loader,
        hyperparameters=hyperparams_train,
        cost_func=combined_loss,
        augmentation=augment,
        augment_target=True
    )
    save(model.state_dict(), "model.pth")