from pathlib import Path
import torch
from torch.utils.data import Dataset
from torchvision.datasets import VOCDetection, wrap_dataset_for_transforms_v2
import torchvision.transforms.v2 as v2
from general import IMG_SIZE, GRID_SIZE, anchor_boxes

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

transform = v2.Compose([
    v2.ToImage(),
    v2.Resize((IMG_SIZE, IMG_SIZE), antialias=True),
    v2.ToDtype(torch.float32, scale=True)
])

class YOLO_Dataset(Dataset):
    def __init__(self, split="train", grid_size=GRID_SIZE):
        super().__init__()

        root = Path(__file__).resolve().parent
        dataset = wrap_dataset_for_transforms_v2(
            VOCDetection(
                root,
                year="2012",
                image_set=split,
                download=not (root / "VOCdevkit" / "VOC2012").is_dir(),
                transforms=transform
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

        for i in range(num_samples):
            img, target = dataset[i]
            store_sample(i, img, target)

        print(f"Finished preloading '{split}'!")

    def __len__(self):
        return self.images.size(0)

    def __getitem__(self, index):
        return self.images[index], self.targets[index]