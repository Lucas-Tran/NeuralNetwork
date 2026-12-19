import torch

SCALE_FACTOR = 0.15

anchor_boxes = SCALE_FACTOR * torch.tensor([
    [-1, -2, 1, 2],
    [-1, -1, 1, 1],
    [-2, -1, 2, 1]
], dtype=torch.float32)

GRID_SIZE = 14
IMG_SIZE = GRID_SIZE * 32