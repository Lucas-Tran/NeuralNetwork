import argparse
import cv2
import torch
import torchvision.transforms.v2 as v2
from torchvision.ops import nms
from YOLOv8GridDetector import YOLOv8GridDetector
from general import IMG_SIZE, anchor_boxes

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from select_device import select_device

CONF_THRESHOLD = 0.45
NMS_IOU_THRESHOLD = 0.35
DEFAULT_DISPLAY_SIZE = 480

VOC_CLASSES = [
    "__background__", "aeroplane", "bicycle", "bird", "boat", "bottle",
    "bus", "car", "cat", "chair", "cow", "dining table", "dog", "horse",
    "motorbike", "person", "potted plant", "sheep", "sofa", "train", "tv monitor"
]

preprocess = v2.Compose([
    v2.ToImage(),
    v2.Resize((IMG_SIZE, IMG_SIZE), antialias=True),
    v2.ToDtype(torch.float32, scale=True)
])

def crop_to_square(frame, square_size):
    h, w = frame.shape[:2]
    side = min(h, w)
    top = (h - side) // 2
    left = (w - side) // 2
    cropped = frame[top : top + side, left : left + side]
    return cv2.resize(cropped, (square_size, square_size), interpolation=cv2.INTER_LINEAR)

def parse_predictions(output, scale_tensor, conf_thresh=CONF_THRESHOLD):
    """
    Parses (1, A * 25, G, G) model output where channels 21:25 are already decoded [0, 1] boxes.
    """
    num_anchors = anchor_boxes.size(0)
    all_boxes, all_scores, all_classes = [], [], []

    for i in range(num_anchors):
        out = output[:, i * 25 : (i + 1) * 25].squeeze(0)  # (25, G, G)

        obj_probs = torch.sigmoid(out[0])
        cls_probs = torch.softmax(out[1:21], dim=0)
        max_cls_probs, cls_indices = torch.max(cls_probs, dim=0)
        scores = obj_probs * max_cls_probs

        # Boxes are already decoded by YOLOv8GridDetector—just clamp to [0, 1]
        boxes_norm = out[21:25].clamp(0.0, 1.0)

        keep_mask = scores >= conf_thresh
        if not keep_mask.any():
            continue

        valid_boxes_px = boxes_norm[:, keep_mask].T * scale_tensor
        all_boxes.append(valid_boxes_px)
        all_scores.append(scores[keep_mask])
        all_classes.append(cls_indices[keep_mask] + 1)

    if not all_boxes:
        return [], [], []

    boxes_tensor = torch.cat(all_boxes, dim=0)
    scores_tensor = torch.cat(all_scores, dim=0)
    classes_tensor = torch.cat(all_classes, dim=0)

    valid_size = (boxes_tensor[:, 2] > boxes_tensor[:, 0]) & (boxes_tensor[:, 3] > boxes_tensor[:, 1])
    boxes_tensor = boxes_tensor[valid_size]
    scores_tensor = scores_tensor[valid_size]
    classes_tensor = classes_tensor[valid_size]

    if boxes_tensor.numel() == 0:
        return [], [], []

    keep = nms(boxes_tensor, scores_tensor, NMS_IOU_THRESHOLD)
    return (
        boxes_tensor[keep].int().tolist(),
        scores_tensor[keep].tolist(),
        classes_tensor[keep].tolist(),
    )

def main(square_size=DEFAULT_DISPLAY_SIZE):
    device = select_device()
    scale_tensor = torch.tensor([square_size, square_size, square_size, square_size], device=device, dtype=torch.float32)

    model = YOLOv8GridDetector().to(device)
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

            frame = cv2.flip(frame, 1)
            frame = crop_to_square(frame, square_size)

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            input_tensor = preprocess(rgb_frame).unsqueeze(0).to(device)

            output = model(input_tensor)
            boxes, scores, class_ids = parse_predictions(output, scale_tensor)

            for (xmin, ymin, xmax, ymax), score, cls_id in zip(boxes, scores, class_ids):
                label = f"{VOC_CLASSES[cls_id]}: {score:.2f}"
                cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), (0, 255, 0), 2)
                cv2.putText(
                    frame, label, (xmin, max(ymin - 8, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2
                )

            cv2.imshow("YOLOv8 Grid Detector", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run square webcam inference.")
    parser.add_argument("--size", type=int, default=DEFAULT_DISPLAY_SIZE)
    args = parser.parse_args()
    main(square_size=args.size)
