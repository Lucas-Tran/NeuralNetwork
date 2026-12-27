from pathlib import Path
from torchvision.datasets import OxfordIIITPet
from torchvision.transforms import v2
from torch.utils.data import Dataset, Subset
import torch
from torchvision import tv_tensors

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

transform = v2.Compose([
    v2.Resize((256, 256)),
    v2.ToDtype(dtype=torch.float32, scale=True)
])

normalize = v2.Normalize(mean=MEAN, std=STD)

class Oxford_Dataset(Dataset):
    def __init__(self, split, dataset):
        self.split = split
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        img, mask = self.dataset[index]
        if self.split == "dev":
            img, mask = normalize(img, mask)
            mask = mask.squeeze(0).long() - 1
        elif self.split == "train":
            mask = mask.float()
        return img, mask


class Oxford_Dataset_Full(Dataset):
    def __init__(self, split):
        self.raw_dataset = OxfordIIITPet(
            root=Path(__file__).resolve().parent / ".cache" / "OxfordIIITPet",
            split=split,
            target_types="segmentation",
            download=True
        )
        self.split = split

    def __len__(self):
        return len(self.raw_dataset)

    def __getitem__(self, index):
        img, mask = self.raw_dataset[index]
        img = tv_tensors.Image(img)
        mask = tv_tensors.Mask(mask)
        img, mask = transform(img, mask)
        return img, mask