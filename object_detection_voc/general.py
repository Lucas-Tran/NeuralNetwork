from torch.nn import *
from torch.utils.data import Dataset
import torch
from torchvision.datasets import VOCDetection, wrap_dataset_for_transforms_v2
import torchvision.transforms.v2 as v2
from torchvision.ops import complete_box_iou_loss
import torch.nn.functional as F
import random
from ultralytics import YOLO

def decode_boxes(raw_box_preds):
    """
    Converts cell-local predictions (tx, ty, tw, th) into global [0, 1] (x_min, y_min, x_max, y_max).
    """
    grid_size = raw_box_preds.size(2)
    gy, gx = torch.meshgrid(
        torch.arange(grid_size, device=raw_box_preds.device, dtype=raw_box_preds.dtype),
        torch.arange(grid_size, device=raw_box_preds.device, dtype=raw_box_preds.dtype),
        indexing="ij"
    )
    grid_xy = torch.stack([gx, gy], dim=0).unsqueeze(0)  # (1, 2, 7, 7)

    # Local offset (0..1) + cell index (0..6), divided by 7 -> global [0, 1] center
    center = (torch.sigmoid(raw_box_preds[:, 0:2]) + grid_xy) / grid_size
    size_half = torch.sigmoid(raw_box_preds[:, 2:4]) / 2.0

    return torch.cat([center - size_half, center + size_half], dim=1)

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

        pred_boxes = decode_boxes(output[:, 21:25])
        pred_boxes = pred_boxes.permute(0, 2, 3, 1)[obj_mask]
        target_boxes = Y[:, 2:6].permute(0, 2, 3, 1)[obj_mask]

        if pred_boxes.numel() > 0:
            box_loss = complete_box_iou_loss(pred_boxes, target_boxes, reduction="sum")
        else:
            box_loss = torch.tensor(0.0, device=output.device)

        total_loss =  ((
            obj_loss * self.obj_weight +
            class_loss * self.class_weight +
            box_loss * self.box_weight
        ) / batch_size)
        return total_loss

class YOLOv8GridDetector(Module):
    def __init__(self, backbone, detection_head):
        super().__init__()
        self.backbone = backbone
        self.detection_head = detection_head

    def forward(self, x):
        return self.detection_head(self.backbone(x))

    def train(self, mode=True):
        super().train(mode)
        if mode:
            self.backbone[:8].eval()  # Keep frozen layers' BatchNorm stats locked
        return self

    def state_dict(self, *args, **kwargs):
        full_state = super().state_dict(*args, **kwargs)
        return {
            k: v for k, v in full_state.items()
            if k.startswith(("backbone.8.", "backbone.9.", "detection_head."))
        }

    def load_state_dict(self, state_dict, strict=False, assign=False):
        return super().load_state_dict(state_dict, strict=False, assign=assign)

def get_model():
    yolo = YOLO("yolov8n.pt")
    backbone = Sequential(*list(yolo.model.model[:10]))  # Layers 0–9 (ends with SPPF)

    # 2. Freeze early layers, unfreeze the last two blocks (C2f + SPPF, layers 8 & 9)
    for param in backbone.parameters():
        param.requires_grad = False
    for param in backbone[8:].parameters():
        param.requires_grad = True

    detection_head = Sequential(
        Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
        BatchNorm2d(256),
        LeakyReLU(0.1, inplace=True),
        Dropout2d(0.1),
        Conv2d(256, 25, kernel_size=1)
    )

    return YOLOv8GridDetector(backbone, detection_head)

IMG_SIZE = 224
GRID_SIZE = 7

transforms = {
    "train": v2.Compose([
        v2.ToImage(),
        v2.Resize((IMG_SIZE, IMG_SIZE), antialias=True),
        v2.ToDtype(torch.float32, scale=True)
    ]),
    "val": v2.Compose([
        v2.ToImage(),
        v2.Resize((IMG_SIZE, IMG_SIZE), antialias=True),
        v2.ToDtype(torch.float32, scale=True)
    ]),
}

spatial_aug = v2.Compose([
    v2.RandomHorizontalFlip(p=0.5),
    v2.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.85, 1.15)),
    v2.SanitizeBoundingBoxes(min_size=1.0), # Removes boxes clipped out of frame
])

class YOLO_Dataset(Dataset):
    def __init__(self, split="train", grid_size=GRID_SIZE):
        super().__init__()

        dataset = wrap_dataset_for_transforms_v2(
            VOCDetection(
                "/content/datasets/VOC",
                year="2012",
                image_set=split,
                download=True,
                transforms=transforms[split]
            ),
            target_keys=("boxes", "labels")
        )

        num_samples = len(dataset)
        # Double capacity only for training
        total_samples = num_samples * 2 if split == "train" else num_samples

        self.images = torch.empty((total_samples, 3, IMG_SIZE, IMG_SIZE), dtype=torch.float32)
        self.targets = torch.zeros((total_samples, 6, grid_size, grid_size), dtype=torch.float32)
        self.targets[:, 4:6, :, :] = 1.0

        print(f"Preloading {total_samples} '{split}' samples into RAM...")

        # Helper to encode image + boxes into grid target
        def store_sample(slot_idx, img, target):
            self.images[slot_idx] = img
            for box, label in zip(target["boxes"], target["labels"]):
                x_min, y_min, x_max, y_max = box.tolist()

                x_min_norm = max(0.0, min(1.0, x_min / IMG_SIZE))
                x_max_norm = max(0.0, min(1.0, x_max / IMG_SIZE))
                y_min_norm = max(0.0, min(1.0, y_min / IMG_SIZE))
                y_max_norm = max(0.0, min(1.0, y_max / IMG_SIZE))

                if (x_max_norm - x_min_norm) < 1e-3 or (y_max_norm - y_min_norm) < 1e-3 or not (1 <= int(label) <= 20):
                    continue

                x_center_norm = (x_min_norm + x_max_norm) / 2
                y_center_norm = (y_min_norm + y_max_norm) / 2

                gx = min(int(x_center_norm * grid_size), grid_size - 1)
                gy = min(int(y_center_norm * grid_size), grid_size - 1)

                self.targets[slot_idx, :, gy, gx] = torch.tensor(
                    [1, float(label - 1), x_min_norm, y_min_norm, x_max_norm, y_max_norm]
                )

        # 1. First half: original examples
        for i in range(num_samples):
            img, target = dataset[i]
            store_sample(i, img, target)

        # 2. Second half (train only): random examples + spatial augmentations
        if split == "train":
            for i in range(num_samples, total_samples):
                rand_idx = random.randint(0, num_samples - 1)
                img, target = dataset[rand_idx]
                img_aug, target_aug = spatial_aug(img, target)
                store_sample(i, img_aug, target_aug)

        print(f"Finished preloading '{split}'!")

    def __len__(self):
        return self.images.size(0)

    def __getitem__(self, index):
        return self.images[index], self.targets[index]