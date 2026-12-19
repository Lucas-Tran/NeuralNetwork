from general import anchor_boxes
import torch
from torch.nn import *
from ultralytics import YOLO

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

class YOLOv8GridDetector(Module):
    def __init__(self):
        super().__init__()
        yolo = YOLO("yolov8n.pt")
        self.backbone = Sequential(*list(yolo.model.model[:10]))

        for param in self.backbone.parameters():
            param.requires_grad = False
        for param in self.backbone[6:].parameters():
            param.requires_grad = True

        self.detection_head = Sequential(
            Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
            BatchNorm2d(256),
            SiLU(inplace=True),
            Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
            BatchNorm2d(256),
            SiLU(inplace=True),
            Conv2d(256, 25 * anchor_boxes.size(0), kernel_size=1)
        )

        anchor_wh = (anchor_boxes[:, 2:4] - anchor_boxes[:, 0:2]).view(1, -1, 2, 1, 1)  # (1, A, 2, 1, 1)
        self.register_buffer("anchor_wh", anchor_wh, persistent=False)

    def forward(self, x):
        raw = self.detection_head(self.backbone(x))
        decoded_anchors = []
        for i in range(anchor_boxes.size(0)):
            idx = i * 25
            logits = raw[:, idx : idx + 21]
            boxes = decode_boxes(raw[:, idx + 21 : idx + 25], self.anchor_wh[:, i])
            decoded_anchors.append(torch.cat([logits, boxes], dim=1))
        return torch.cat(decoded_anchors, dim=1)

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