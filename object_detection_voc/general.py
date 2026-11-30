from torch.nn import CrossEntropyLoss, MSELoss, Module, Conv2d, Sequential
from torchvision.models import resnet50
from torch.utils.data import Dataset
import torch
from torchvision.datasets import VOCDetection, wrap_dataset_for_transforms_v2
import torchvision.transforms.v2 as v2



class YOLO_Loss(Module):
    def __init__(self):
        super(YOLO_Loss, self).__init__()
        self.CE = CrossEntropyLoss()
        self.MSE = MSELoss()

    def forward(self, output, Y):
        target_class = Y[:, 0].long()
        target_box = Y[:, 1:]
        loss = self.CE(output[:, :21], target_class)

        mask = (target_class == 0).unsqueeze(1)
        loss += self.MSE(output[:, 21:] + (target_box - output[:, 21:]) * mask, target_box).mean()
        return loss

def get_model():
    model = resnet50(pretrained=True)
    for param in model.parameters():
        param.requires_grad = False

    for param in model.layer4.parameters():
        param.requires_grad = True

    model = Sequential(
        model.conv1,
        model.bn1,
        model.relu,
        model.maxpool,
        model.layer1,
        model.layer2,
        model.layer3,
        model.layer4,
        Conv2d(2048, 25, kernel_size=1)
    )
    return model

IMG_SIZE = 224
GRID_SIZE = 7

class YOLO_Dataset(Dataset):
    def __init__(self, split="train", img_size=IMG_SIZE, grid_size=GRID_SIZE):
        super().__init__()
        transform = v2.Compose([
            v2.ToImage(),
            v2.Resize((img_size, img_size), antialias=True),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        dataset = wrap_dataset_for_transforms_v2(
            VOCDetection(
                ".",
                year="2012",
                image_set=split,
                download=True,
                transforms=transform
            ),
            target_keys=("boxes", "labels")
        )

        # Pre-allocate tensors in RAM for fast, zero-overhead indexing
        num_samples = len(dataset)
        self.images = torch.empty((num_samples, 3, img_size, img_size), dtype=torch.float32)
        self.targets = torch.zeros((num_samples, 5, grid_size, grid_size), dtype=torch.float32)

        print(f"Preloading {num_samples} '{split}' samples into RAM...")
        for i in range(num_samples):
            img, target = dataset[i]
            self.images[i] = img

            for box, label in zip(target["boxes"], target["labels"]):
                xmin, ymin, xmax, ymax = box.tolist()
                x_center = ((xmin + xmax) / 2.0) / img_size
                y_center = ((ymin + ymax) / 2.0) / img_size
                w = (xmax - xmin) / img_size
                h = (ymax - ymin) / img_size

                gx = min(int(x_center * grid_size), grid_size - 1)
                gy = min(int(y_center * grid_size), grid_size - 1)
                x_offset = (x_center * grid_size) - gx
                y_offset = (y_center * grid_size) - gy

                self.targets[i, :, gy, gx] = torch.tensor([float(label), x_offset, y_offset, w, h])

        print(f"Finished preloading '{split}'!")

    def __len__(self):
        return self.images.size(0)

    def __getitem__(self, index):
        return self.images[index], self.targets[index]