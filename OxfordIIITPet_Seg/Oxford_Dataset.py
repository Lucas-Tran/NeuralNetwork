from torchvision.datasets import OxfordIIITPet
from torchvision.transforms import v2
from torch.utils.data import Dataset
import torch
from torchvision import tv_tensors

transform = v2.Compose([
    v2.Resize((256, 256)),
    v2.ToDtype(dtype=torch.float32, scale=True),
    v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

class Oxford_Dataset(Dataset):
    def __init__(self, split):
        self.raw_dataset = OxfordIIITPet(
            root="/content/datasets/OxfordIIITPet",
            split=split,
            target_types="segmentation",
            download=True
        )

    def __len__(self):
        return len(self.raw_dataset)

    def __getitem__(self, index):
        img, mask = self.raw_dataset[index]
        img = tv_tensors.Image(img)
        mask = tv_tensors.Mask(mask)
        img, mask = transform(img, mask)
        mask = mask.squeeze(0).long() - 1
        return img, mask