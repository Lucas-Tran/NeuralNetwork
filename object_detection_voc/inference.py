import argparse
import cv2
import torch
import torchvision.transforms.v2 as v2
from torchvision.ops import nms
from general import get_model, IMG_SIZE, decode_boxes, anchor_boxes

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from select_device import select_device

CONF_THRESHOLD = 0.45
NMS_IOU_THRESHOLD = 0.35
DEFAULT_DISPLAY_SIZE = 480  # Default square window size (e.g., 480x480)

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
    """Center-crops a rectangular frame to a square and resizes it to (square_size, square_size)."""
    h, w = frame.shape[:2]
    side = min(h, w)
    top = (h - side) // 2
    left = (w - side) // 2
    cropped = frame[top : top + side, left : left + side]
    return cv2.resize(cropped, (square_size, square_size), interpolation=cv2.INTER_LINEAR)


def decode_grid(output, frame_w, frame_h, anchor_wh, scale_tensor, conf_thresh=CONF_THRESHOLD):
    """
    Converts (1, A * 25, G, G) model output into pixel-space bounding boxes, scores, and class IDs.
    """
    num_anchors = anchor_boxes.size(0)
    all_boxes = []
    all_scores = []
    all_classes = []

    for i in range(num_anchors):
        slice_out = output[:, i * 25 : (i + 1) * 25]              # (1, 25, G, G)
        out = slice_out.squeeze(0)                                # (25, G, G)

        # 1. Objectness probability via sigmoid on channel 0
        obj_probs = torch.sigmoid(out[0])                         # (G, G)

        # 2. Class probabilities via softmax across channels 1..20
        cls_probs = torch.softmax(out[1:21], dim=0)               # (20, G, G)
        max_cls_probs, cls_indices = torch.max(cls_probs, dim=0)  # each (G, G), indices in 0..19

        # Combined confidence score
        scores = obj_probs * max_cls_probs                        # (G, G)

        # 3. Decode boxes using anchor_wh[:, i] -> (4, G, G)
        decoded = decode_boxes(slice_out[:, 21:25], anchor_wh[:, i]).squeeze(0).clamp(0.0, 1.0)

        # Filter by confidence threshold before converting to CPU
        keep_mask = scores >= conf_thresh
        if not keep_mask.any():
            continue

        valid_boxes_norm = decoded[:, keep_mask].T                # (K, 4) -> [xmin, ymin, xmax, ymax]
        valid_scores = scores[keep_mask]                          # (K,)
        valid_classes = cls_indices[keep_mask] + 1                # (K,) in 1..20

        # Scale normalized [0, 1] boxes to pixel coordinates
        valid_boxes_px = valid_boxes_norm * scale_tensor

        all_boxes.append(valid_boxes_px)
        all_scores.append(valid_scores)
        all_classes.append(valid_classes)

    if not all_boxes:
        return [], [], []

    boxes_tensor = torch.cat(all_boxes, dim=0)
    scores_tensor = torch.cat(all_scores, dim=0)
    classes_tensor = torch.cat(all_classes, dim=0)

    # Remove degenerate boxes
    valid_size = (boxes_tensor[:, 2] > boxes_tensor[:, 0]) & (boxes_tensor[:, 3] > boxes_tensor[:, 1])
    boxes_tensor = boxes_tensor[valid_size]
    scores_tensor = scores_tensor[valid_size]
    classes_tensor = classes_tensor[valid_size]

    if boxes_tensor.numel() == 0:
        return [], [], []

    # 4. Non-Maximum Suppression (NMS)
    keep = nms(boxes_tensor, scores_tensor, NMS_IOU_THRESHOLD)

    final_boxes = boxes_tensor[keep].int().tolist()
    final_scores = scores_tensor[keep].tolist()
    final_classes = classes_tensor[keep].tolist()

    return final_boxes, final_scores, final_classes


def main(square_size=DEFAULT_DISPLAY_SIZE):
    device = select_device()

    # Precompute anchor dimensions and pixel scale on device once
    anchor_wh = (anchor_boxes[:, 2:4] - anchor_boxes[:, 0:2]).view(1, -1, 2, 1, 1).to(device)
    scale_tensor = torch.tensor([square_size, square_size, square_size, square_size], device=device, dtype=torch.float32)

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

            # Decode grid using precomputed anchor_wh and scale_tensor
            boxes, scores, class_ids = decode_grid(output, square_size, square_size, anchor_wh, scale_tensor)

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
    parser.add_argument(
        "--size",
        type=int,
        default=DEFAULT_DISPLAY_SIZE,
        help=f"Square frame width and height in pixels (default: {DEFAULT_DISPLAY_SIZE})",
    )
    args = parser.parse_args()
    main(square_size=args.size)
