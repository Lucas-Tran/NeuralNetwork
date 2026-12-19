from torch.nn import Module
import kornia.augmentation as K
import torch
from general import anchor_boxes, IMG_SIZE, GRID_SIZE

class YOLO_Augmentation(Module):
    def __init__(self, anchor_boxes=anchor_boxes, img_size=IMG_SIZE, grid_size=GRID_SIZE):
        super().__init__()
        self.register_buffer("anchor_boxes", anchor_boxes)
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
        A = self.anchor_boxes.size(0)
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
        batch_size, _, _, _ = Y_grid.shape
        device = Y_grid.device

        # Flatten (B, A*6, G, G) -> (B, A*G*G, 6)
        flat = Y_grid.view(batch_size, self.anchor_boxes.size(0), 6, self.grid_size, self.grid_size).permute(0, 1, 3, 4, 2).reshape(batch_size, -1, 6)
        obj_mask = flat[..., 0:1] == 1.0
        labels = torch.where(obj_mask, flat[..., 1:2] + 1.0, torch.zeros_like(flat[..., 1:2]))

        pixel_boxes = flat[..., 2:6] * self.img_size
        dummy_boxes = torch.tensor([0.0, 0.0, 1.0, 1.0], device=device).expand_as(pixel_boxes)
        safe_boxes = torch.where(obj_mask.expand_as(pixel_boxes), pixel_boxes, dummy_boxes)

        X, aug_boxes = self.aug(X, safe_boxes)
        Y_raw = torch.cat([labels, aug_boxes], dim=-1)
        return X, self.build_grid_targets(Y_raw)