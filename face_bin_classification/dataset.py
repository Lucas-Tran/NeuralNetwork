from torchvision import transforms
from torch.utils.data import Dataset
import torch

transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
])

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406])
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225])

transform_pt = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])



class FaceDataset(Dataset):
    def __init__(self, hf_dataset, transform):
        self.dataset = hf_dataset
        self.transform = transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        item = self.dataset[index]

        image = item["image"].convert("RGB")
        label = item["label"]

        image = self.transform(image)

        return image, torch.tensor(label, dtype=torch.float32).unsqueeze(0)