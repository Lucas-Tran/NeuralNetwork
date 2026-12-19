from torch.nn import *
from torch.utils.data import Dataset
import torch
from torchvision.datasets import VOCDetection, wrap_dataset_for_transforms_v2
import torchvision.transforms.v2 as v2
from torchvision.ops import complete_box_iou_loss
from ultralytics import YOLO
import kornia.augmentation as K



anchor_boxes = 0.15 * torch.tensor([
    [-1, -2, 1, 2],
    [-1, -1, 1, 1],
    [-2, -1, 2, 1]
], dtype=torch.float32)

def decode_boxes(raw_box_preds, anchor_size):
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
    size_half = (anchor_size * (torch.sigmoid(raw_box_preds[:, 2:4]) * 2.0) ** 2) / 2.0

    return torch.cat([center - size_half, center + size_half], dim=1)

class YOLO_Loss(Module):


    def __init__(self, obj_weight, no_obj_weight, class_weight, box_weight):
        super(YOLO_Loss, self).__init__()
        self.obj_weight = obj_weight
        self.no_obj_weight = no_obj_weight
        self.class_weight = class_weight
        self.box_weight = box_weight

        self.bce = BCEWithLogitsLoss(reduction="none")
        self.ce = CrossEntropyLoss(reduction="none")

        anchor_wh = (anchor_boxes[:, 2:4] - anchor_boxes[:, 0:2]).view(1, -1, 2, 1, 1)  # (1, A, 2, 1, 1)
        self.register_buffer("anchor_wh", anchor_wh)

    def forward(self, output, Y):
        total_loss = 0
        for i in range(anchor_boxes.size(0)):
            index_output = i * 25
            index_label = i * 6
            total_loss += self.calculate_loss_single_box(output[:, index_output:index_output+25], Y[:, index_label:index_label+6], i)
        return total_loss

    def calculate_loss_single_box(self, output, Y, anchor_idx):
        # output shape: (Batch, 25, 7, 7) -> [conf_logit (0), classes (1:21), x (21), y (22), w (23), h (24)]
        # Y shape:      (Batch, 6, 7, 7)  -> [obj_mask (0), class_idx (1), x (2), y (3), w (4), h (5)]
        batch_size = output.size(0)
        obj_mask = Y[:, 0] == 1.0  # Boolean mask (Batch, 7, 7)

        # 1. Objectness Loss (BCE on channel 0)
        pred_conf_logits = output[:, 0]
        target_conf = Y[:, 0]

        raw_loss = self.bce(pred_conf_logits, target_conf)
        obj_loss = (raw_loss * obj_mask).sum()
        no_obj_loss = (raw_loss * ~obj_mask).sum()

        # 2. Classification Loss (CE on channels 1:21 vs Y channel 1)
        pred_classes = output[:, 1:21]
        target_classes = (Y[:, 1]).long()

        class_loss = (self.ce(pred_classes, target_classes) * obj_mask).sum()

        # 3. Bounding Box Loss (MSE on output channels 21:25 vs Y channels 2:6)

        pred_boxes = decode_boxes(output[:, 21:25], self.anchor_wh[:, anchor_idx])
        pred_boxes = pred_boxes.permute(0, 2, 3, 1)[obj_mask]
        target_boxes = Y[:, 2:6].permute(0, 2, 3, 1)[obj_mask]

        if pred_boxes.numel() > 0:
            box_loss = complete_box_iou_loss(pred_boxes, target_boxes, reduction="sum")
        else:
            box_loss = torch.tensor(0.0, device=output.device)

        total_loss =  ((
            obj_loss * self.obj_weight +
            no_obj_loss * self.no_obj_weight +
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
            self.backbone[:6].eval()  # Keep frozen layers' BatchNorm stats locked
        return self

    def state_dict(self, *args, **kwargs):
        full_state = super().state_dict(*args, **kwargs)
        return {
            k: v for k, v in full_state.items()
            if k.startswith(("backbone.6.", "backbone.7.", "backbone.8.", "backbone.9.", "detection_head."))
        }

    def load_state_dict(self, state_dict, strict=False, assign=False):
        return super().load_state_dict(state_dict, strict=False, assign=assign)

def get_model():
    yolo = YOLO("yolov8n.pt")
    backbone = Sequential(*list(yolo.model.model[:10]))  # Layers 0–9 (ends with SPPF)

    # 2. Freeze early layers, unfreeze the last two blocks (C2f + SPPF, layers 8 & 9)
    for param in backbone.parameters():
        param.requires_grad = False
    for param in backbone[6:].parameters():
        param.requires_grad = True

    detection_head = Sequential(
        Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
        BatchNorm2d(256),
        SiLU(inplace=True),
        Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
        BatchNorm2d(256),
        SiLU(inplace=True),
        Conv2d(256, 25 * anchor_boxes.size(0), kernel_size=1)
    )

    return YOLOv8GridDetector(backbone, detection_head)

IMG_SIZE = 448
GRID_SIZE = 14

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

def anchor_iou(bounding_box, anchor_box):
    bb_center_x = (bounding_box[0] + bounding_box[2]) / 2
    bb_center_y = (bounding_box[1] + bounding_box[3]) / 2
    bounding_box = torch.tensor([
            bounding_box[0] - bb_center_x,
            bounding_box[1] - bb_center_y,
            bounding_box[2] - bb_center_x,
            bounding_box[3] - bb_center_y
        ],
        dtype=bounding_box.dtype
    )

    total_area_bb = (bounding_box[2] - bounding_box[0]) * (bounding_box[3] - bounding_box[1])
    total_area_ab = (anchor_box[:, 2] - anchor_box[:, 0]) * (anchor_box[:, 3] - anchor_box[:, 1])

    inter_width = (torch.minimum(bounding_box[2], anchor_box[:, 2]) - torch.maximum(bounding_box[0], anchor_box[:, 0])).clamp(min=0)
    inter_height = (torch.minimum(bounding_box[3], anchor_box[:, 3]) - torch.maximum(bounding_box[1], anchor_box[:, 1])).clamp(min=0)
    intersection = inter_width * inter_height
    union = total_area_ab + total_area_bb - intersection
    return intersection / (union + 1e-7)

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

        self.images = torch.empty((num_samples, 3, IMG_SIZE, IMG_SIZE), dtype=torch.float32)
        self.targets = torch.zeros((num_samples, 6 * anchor_boxes.size(0), grid_size, grid_size), dtype=torch.float32)

        print(f"Preloading {num_samples} '{split}' samples into RAM...")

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

                target = torch.tensor([1, float(label - 1), x_min_norm, y_min_norm, x_max_norm, y_max_norm], dtype=torch.float32)

                ious = anchor_iou(target[2:6], anchor_boxes)
                index = torch.argmax(ious) * 6
                self.targets[slot_idx, index:index + 6, gy, gx] = target

        # 1. First half: original examples
        for i in range(num_samples):
            img, target = dataset[i]
            store_sample(i, img, target)

        print(f"Finished preloading '{split}'!")

    def __len__(self):
        return self.images.size(0)

    def __getitem__(self, index):
        return self.images[index], self.targets[index]


class YOLO_Augmentation(Module):
    def __init__(self, anchor_boxes=anchor_boxes, img_size=IMG_SIZE, grid_size=GRID_SIZE):
        super().__init__()
        self.register_buffer("anchor_boxes", anchor_boxes)  # (A, 4)
        self.num_anchors = anchor_boxes.size(0)
        self.img_size = img_size
        self.grid_size = grid_size

        self.aug = K.AugmentationSequential(
            K.RandomHorizontalFlip(p=0.5),
            K.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.85, 1.15), p=0.7),
            K.ColorJiggle(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1, p=0.8),
            K.RandomGrayscale(p=0.15),
            K.RandomGaussianBlur((3, 3), (0.1, 1.2), p=0.15),
            data_keys=["input", "bbox_xyxy"],
        )

    @torch.no_grad()
    def build_grid_targets(self, Y_raw):
        B, N, _ = Y_raw.shape
        A = self.num_anchors
        G = self.grid_size
        device = Y_raw.device

        targets = torch.zeros((B, A, 6, G, G), device=device)

        labels = Y_raw[..., 0].long()
        boxes = (Y_raw[..., 1:5] / self.img_size).clamp(0.0, 1.0)
        x1, y1, x2, y2 = boxes.unbind(dim=-1)

        valid = (labels >= 1) & (labels <= 20) & ((x2 - x1) >= 1e-3) & ((y2 - y1) >= 1e-3)
        if not valid.any():
            return targets.reshape(B, A * 6, G, G)

        b_idx = torch.arange(B, device=device).unsqueeze(1).expand(B, N)[valid]
        vx1, vy1, vx2, vy2 = x1[valid], y1[valid], x2[valid], y2[valid]
        vlabels = labels[valid]

        # Sort smallest -> largest so larger objects win collisions
        areas = (vx2 - vx1) * (vy2 - vy1)
        order = torch.argsort(areas)
        b_idx, vlabels = b_idx[order], vlabels[order]
        vx1, vy1, vx2, vy2 = vx1[order], vy1[order], vx2[order], vy2[order]

        # Center-aligned shape IoU against anchor_boxes: (M, 4) vs (A, 4) -> (M, A)
        w_bb, h_bb = vx2 - vx1, vy2 - vy1
        half_w, half_h = w_bb * 0.5, h_bb * 0.5
        anc_w = self.anchor_boxes[:, 2] - self.anchor_boxes[:, 0]  # (A,)
        anc_h = self.anchor_boxes[:, 3] - self.anchor_boxes[:, 1]  # (A,)

        inter_w = torch.minimum(w_bb.unsqueeze(1), anc_w.unsqueeze(0))
        inter_h = torch.minimum(h_bb.unsqueeze(1), anc_h.unsqueeze(0))
        inter = inter_w * inter_h
        union = (w_bb * h_bb).unsqueeze(1) + (anc_w * anc_h).unsqueeze(0) - inter
        best_anchor = torch.argmax(inter / (union + 1e-7), dim=1)  # (M,)

        gx = (((vx1 + vx2) * 0.5) * G).long().clamp(0, G - 1)
        gy = (((vy1 + vy2) * 0.5) * G).long().clamp(0, G - 1)

        packed = torch.stack([
            torch.ones_like(vlabels, dtype=torch.float32),
            (vlabels - 1).float(),
            vx1, vy1, vx2, vy2
        ], dim=-1)

        targets[b_idx, best_anchor, :, gy, gx] = packed
        return targets.reshape(B, A * 6, G, G)

    @torch.no_grad()
    def forward(self, X, Y_grid):
        B, _, G, _ = Y_grid.shape
        A = self.num_anchors
        device = Y_grid.device

        # Flatten (B, A*6, G, G) -> (B, A*G*G, 6)
        flat = Y_grid.view(B, A, 6, G, G).permute(0, 1, 3, 4, 2).reshape(B, A * G * G, 6)
        obj_mask = flat[..., 0:1] == 1.0
        labels = torch.where(obj_mask, flat[..., 1:2] + 1.0, torch.zeros_like(flat[..., 1:2]))

        pixel_boxes = flat[..., 2:6] * self.img_size
        dummy_boxes = torch.tensor([0.0, 0.0, 1.0, 1.0], device=device).expand_as(pixel_boxes)
        safe_boxes = torch.where(obj_mask.expand_as(pixel_boxes), pixel_boxes, dummy_boxes)

        X, aug_boxes = self.aug(X, safe_boxes)
        Y_raw = torch.cat([labels, aug_boxes], dim=-1)
        return X, self.build_grid_targets(Y_raw)