from torch.nn import *
from torchvision.models import resnet50, ResNet50_Weights
from torch.utils.data import Dataset
import torch
from torchvision.datasets import VOCDetection, wrap_dataset_for_transforms_v2
import torchvision.transforms.v2 as v2
from torchvision.ops import complete_box_iou_loss

class YOLO_Loss(Module):


    def __init__(self, obj_weight, class_weight, box_weight):
        super(YOLO_Loss, self).__init__()
        self.obj_weight = obj_weight
        self.class_weight = class_weight
        self.box_weight = box_weight

        self.bce = BCEWithLogitsLoss(reduction="sum")
        self.ce = CrossEntropyLoss(reduction="none")


    def forward(self, output, Y):
        # output shape: (Batch, 25, 7, 7) -> [conf_logit (0), classes (1:21), x (21), y (22), w (23), h (24)]
        # Y shape:      (Batch, 6, 7, 7)  -> [obj_mask (0), class_idx (1), x (2), y (3), w (4), h (5)]
        batch_size = output.size(0)
        obj_mask = Y[:, 0] == 1.0  # Boolean mask (Batch, 7, 7)

        # 1. Objectness Loss (BCE on channel 0)
        pred_conf_logits = output[:, 0]
        target_conf = Y[:, 0]

        obj_loss = self.bce(pred_conf_logits, target_conf)

        # 2. Classification Loss (CE on channels 1:21 vs Y channel 1)
        pred_classes = output[:, 1:21]
        target_classes = (Y[:, 1]).long()

        class_loss = (self.ce(pred_classes, target_classes) * obj_mask).sum()

        # 3. Bounding Box Loss (MSE on output channels 21:25 vs Y channels 2:6)
        target_boxes = Y[:, 2:6]

        epsilon = 1e-4
        px1 = torch.min(output[:, 21], output[:, 23]) - epsilon
        py1 = torch.min(output[:, 22], output[:, 24]) - epsilon
        px2 = torch.max(output[:, 23], output[:, 21])
        py2 = torch.max(output[:, 24], output[:, 22])

        valid_pred_boxes = torch.stack([px1, py1, px2, py2], dim=1)
        pred_flat = valid_pred_boxes.permute(0, 2, 3, 1).reshape(-1, 4)
        target_flat = target_boxes.permute(0, 2, 3, 1).reshape(-1, 4)
        mask_flat = obj_mask.reshape(-1).float()

        losses = complete_box_iou_loss(pred_flat, target_flat, reduction="none")  # shape: (N,)
        box_loss = (losses * mask_flat).sum()

        total_loss =  ((
            obj_loss * self.obj_weight +
            class_loss * self.class_weight +
            box_loss * self.box_weight
        ) / batch_size)
        return total_loss

def get_model():
    model = resnet50(weights=ResNet50_Weights.DEFAULT)
    for param in model.parameters():
        param.requires_grad = False

    for param in model.layer4.parameters():
        param.requires_grad = True

    detection_head = Sequential(
        Conv2d(2048, 512, kernel_size=3, padding=1, bias=False),
        BatchNorm2d(512),
        LeakyReLU(0.1, inplace=True),
        Conv2d(512, 25, kernel_size=1)
    )

    model = Sequential(
        model.conv1,
        model.bn1,
        model.relu,
        model.maxpool,
        model.layer1,
        model.layer2,
        model.layer3,
        model.layer4,
        detection_head
    )
    return model

IMG_SIZE = 224
GRID_SIZE = 7

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32)

transforms = {
    "train": v2.Compose([
        v2.ToImage(),
        v2.Resize((IMG_SIZE, IMG_SIZE), antialias=True),
        v2.ToDtype(torch.float32, scale=True)
    ]),
    "val": v2.Compose([
        v2.ToImage(),
        v2.Resize((IMG_SIZE, IMG_SIZE), antialias=True),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ]),
}

class YOLO_Dataset(Dataset):
    def __init__(self, split="train", grid_size=GRID_SIZE):
        super().__init__()


        dataset = wrap_dataset_for_transforms_v2(
            VOCDetection(
                ".",
                year="2012",
                image_set=split,
                download=True,
                transforms=transforms[split]
            ),
            target_keys=("boxes", "labels")
        )

        # Pre-allocate tensors in RAM for fast, zero-overhead indexing
        num_samples = len(dataset)
        self.images = torch.empty((num_samples, 3, IMG_SIZE, IMG_SIZE), dtype=torch.float32)
        self.targets = torch.zeros((num_samples, 6, grid_size, grid_size), dtype=torch.float32)
        self.targets[:, 4:6, :, :] = 1.0

        print(f"Preloading {num_samples} '{split}' samples into RAM...")
        for i in range(num_samples):
            img, target = dataset[i]
            self.images[i] = img

            for box, label in zip(target["boxes"], target["labels"]):
                x_min, y_min, x_max, y_max = box.tolist()

                x_min_norm = x_min / IMG_SIZE
                y_min_norm = y_min / IMG_SIZE
                x_max_norm = x_max / IMG_SIZE
                y_max_norm = y_max / IMG_SIZE

                if (x_max - x_min) < 1e-3 or (y_max - y_min) < 1e-3 or not (1 <= int(label) <= 20):
                    continue

                x_center = (x_min_norm + x_max_norm) / 2.0
                y_center = (y_min_norm + y_max_norm) / 2.0

                gx = min(int(x_center * grid_size), grid_size - 1)
                gy = min(int(y_center * grid_size), grid_size - 1)

                x_min_cell = (x_min_norm * grid_size) - gx
                y_min_cell = (y_min_norm * grid_size) - gy
                x_max_cell = (x_max_norm * grid_size) - gx
                y_max_cell = (y_max_norm * grid_size) - gy

                self.targets[i, :, gy, gx] = torch.tensor(
                    [1, float(label - 1), x_min_cell, y_min_cell, x_max_cell, y_max_cell]
                )

        print(f"Finished preloading '{split}'!")

    def __len__(self):
        return self.images.size(0)

    def __getitem__(self, index):
        return self.images[index], self.targets[index]