import argparse
import cv2
import torch
import torchvision.transforms.v2 as v2
from torchvision.ops import nms
from general import get_model

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from select_device import select_device

IMG_SIZE = 224
GRID_SIZE = 7
CONF_THRESHOLD = 0.30
NMS_IOU_THRESHOLD = 0.45
DEFAULT_DISPLAY_SIZE = 480  # Default square window size (e.g., 480x480)

VOC_CLASSES = [
    "__background__", "aeroplane", "bicycle", "bird", "boat", "bottle",
    "bus", "car", "cat", "chair", "cow", "dining table", "dog", "horse",
    "motorbike", "person", "potted plant", "sheep", "sofa", "train", "tv monitor"
]

preprocess = v2.Compose([
    v2.ToImage(),
    v2.Resize((IMG_SIZE, IMG_SIZE), antialias=True),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def crop_to_square(frame, square_size):
    """Center-crops a rectangular frame to a square and resizes it to (square_size, square_size)."""
    h, w = frame.shape[:2]
    side = min(h, w)
    top = (h - side) // 2
    left = (w - side) // 2
    cropped = frame[top : top + side, left : left + side]
    return cv2.resize(cropped, (square_size, square_size), interpolation=cv2.INTER_LINEAR)


import torch.nn.functional as F

def decode_grid(output, frame_w, frame_h, conf_thresh=CONF_THRESHOLD):
    """
    Converts (1, 25, 7, 7) model output into pixel-space bounding boxes, scores, and class IDs.
    Channel layout: [obj_logit (0), class_0..19 (1:21), cx (21), cy (22), raw_w (23), raw_h (24)]
    """
    out = output.squeeze(0)  # (25, 7, 7)

    # 1. Objectness probability via sigmoid on channel 0
    obj_probs = torch.sigmoid(out[0])                         # (7, 7)

    # 2. Class probabilities via softmax across channels 1..20
    cls_probs = torch.softmax(out[1:21], dim=0)               # (20, 7, 7)
    max_cls_probs, cls_indices = torch.max(cls_probs, dim=0)  # each (7, 7), indices in 0..19

    # Combined confidence score
    scores = obj_probs * max_cls_probs                        # (7, 7)

    # 3. Decode center (cx, cy) and softplus dimensions (w, h) to match YOLO_Loss
    cx = F.sigmoid(out[21])                                              # (7, 7)
    cy = F.sigmoid(out[22])                                              # (7, 7)
    w = F.softplus(out[23])                                   # (7, 7)
    h = F.softplus(out[24])                                   # (7, 7)

    x_min_grid = cx - w / 2.0
    y_min_grid = cy - h / 2.0
    x_max_grid = cx + w / 2.0
    y_max_grid = cy + h / 2.0

    boxes, valid_scores, valid_classes = [], [], []

    for gy in range(GRID_SIZE):
        for gx in range(GRID_SIZE):
            score = scores[gy, gx].item()
            if score < conf_thresh:
                continue

            cls_id = cls_indices[gy, gx].item() + 1

            # Coordinates are already image-normalized [0, 1]—do NOT add gx/gy or divide by GRID_SIZE
            x_min_norm = x_min_grid[gy, gx].item()
            y_min_norm = y_min_grid[gy, gx].item()
            x_max_norm = x_max_grid[gy, gx].item()
            y_max_norm = y_max_grid[gy, gx].item()

            # Scale to pixel [xmin, ymin, xmax, ymax] and clamp inside frame boundaries
            xmin = max(0, min(int(x_min_norm * frame_w), frame_w - 1))
            ymin = max(0, min(int(y_min_norm * frame_h), frame_h - 1))
            xmax = max(0, min(int(x_max_norm * frame_w), frame_w - 1))
            ymax = max(0, min(int(y_max_norm * frame_h), frame_h - 1))

            if xmax <= xmin or ymax <= ymin:
                continue

            boxes.append([xmin, ymin, xmax, ymax])
            valid_scores.append(score)
            valid_classes.append(cls_id)

    if not boxes:
        return [], [], []

    # 4. Non-Maximum Suppression (NMS)
    boxes_tensor = torch.tensor(boxes, dtype=torch.float32)
    scores_tensor = torch.tensor(valid_scores, dtype=torch.float32)
    keep = nms(boxes_tensor, scores_tensor, NMS_IOU_THRESHOLD)

    final_boxes = [boxes[i] for i in keep]
    final_scores = [valid_scores[i] for i in keep]
    final_classes = [valid_classes[i] for i in keep]

    return final_boxes, final_scores, final_classes



def main(square_size=DEFAULT_DISPLAY_SIZE):
    device = select_device()

    model = get_model().to(device)
    state_dict = torch.load("model.pth", map_location=device, weights_only=True)
    model.load_state_dict(state_dict, strict=False)
    model.eval()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam.")

    print(f"Running square capture ({square_size}x{square_size}). Press 'q' to quit.")
    with torch.no_grad():
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Make the captured frame a square of (square_size, square_size)
            frame = cv2.flip(frame, 1)
            frame = crop_to_square(frame, square_size)

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            input_tensor = preprocess(rgb_frame).unsqueeze(0).to(device)

            output = model(input_tensor)

            # Decode grid using square_size for both width and height
            boxes, scores, class_ids = decode_grid(output, square_size, square_size)

            for (xmin, ymin, xmax, ymax), score, cls_id in zip(boxes, scores, class_ids):
                label = f"{VOC_CLASSES[cls_id]}: {score:.2f}"
                cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), (0, 255, 0), 2)
                cv2.putText(
                    frame, label, (xmin, max(ymin - 8, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2
                )

            cv2.imshow("ResNet-50 Grid Detector", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run square webcam inference.")
    parser.add_argument(
        "--size",
        type=int,
        default=DEFAULT_DISPLAY_SIZE,
        help=f"Square frame width and height in pixels (default: {DEFAULT_DISPLAY_SIZE})",
    )
    args = parser.parse_args()
    main(square_size=args.size)