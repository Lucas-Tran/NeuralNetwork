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
CONF_THRESHOLD = 0.50   # Minimum softmax confidence to show a box
NMS_IOU_THRESHOLD = 0.45

# Pascal VOC class names matching wrap_dataset_for_transforms_v2 (0 = background)
VOC_CLASSES = [
    "__background__", "aeroplane", "bicycle", "bird", "boat", "bottle",
    "bus", "car", "cat", "chair", "cow", "diningtable", "dog", "horse",
    "motorbike", "person", "pottedplant", "sheep", "sofa", "train", "tvmonitor"
]

# Exact same preprocessing as your training script
preprocess = v2.Compose([
    v2.ToImage(),
    v2.Resize((IMG_SIZE, IMG_SIZE), antialias=True),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def decode_grid(output, frame_w, frame_h, conf_thresh=CONF_THRESHOLD):
    """
    Converts model output into pixel-space bounding boxes, scores, and class IDs.
    """
    # output: -> remove batch dim ->
    out = output.squeeze(0)

    # 1. Class probabilities via softmax across the 21 classes
    cls_probs = torch.softmax(out[:21], dim=0)          #
    scores, class_ids = torch.max(cls_probs, dim=0)     # each

    # 2. Raw linear bounding box predictions clamped to to match training
    box_preds = torch.clamp(out[21:], 0.0, 1.0)         #

    boxes, valid_scores, valid_classes = [], [], []

    for gy in range(GRID_SIZE):
        for gx in range(GRID_SIZE):
            cls_id = class_ids[gy, gx].item()
            score = scores[gy, gx].item()

            # Skip background (class 0) and low-confidence cells
            if cls_id == 0 or score < conf_thresh:
                continue

            x_offset, y_offset, w, h = box_preds[:, gy, gx].tolist()

            # Reverse the grid encoding back to normalized image coords
            x_center = (gx + x_offset) / GRID_SIZE
            y_center = (gy + y_offset) / GRID_SIZE

            # Convert center + width/height to pixel [xmin, ymin, xmax, ymax] on the original camera frame
            xmin = int((x_center - w / 2.0) * frame_w)
            ymin = int((y_center - h / 2.0) * frame_h)
            xmax = int((x_center + w / 2.0) * frame_w)
            ymax = int((y_center + h / 2.0) * frame_h)

            # Clamp inside frame boundaries
            xmin = max(0, min(xmin, frame_w - 1))
            ymin = max(0, min(ymin, frame_h - 1))
            xmax = max(0, min(xmax, frame_w - 1))
            ymax = max(0, min(ymax, frame_h - 1))

            boxes.append([xmin, ymin, xmax, ymax])
            valid_scores.append(score)
            valid_classes.append(cls_id)

    if not boxes:
        return [], [], []

    # 3. Apply Non-Maximum Suppression (NMS) so adjacent grid cells don't draw duplicate boxes
    boxes_tensor = torch.tensor(boxes, dtype=torch.float32)
    scores_tensor = torch.tensor(valid_scores, dtype=torch.float32)
    keep = nms(boxes_tensor, scores_tensor, NMS_IOU_THRESHOLD)

    final_boxes = [boxes[i] for i in keep]
    final_scores = [valid_scores[i] for i in keep]
    final_classes = [valid_classes[i] for i in keep]

    return final_boxes, final_scores, final_classes


def main():
    device = select_device()

    # Load model and your fine-tuned weights (works with both full and partial checkpoints)
    model = get_model().to(device)
    state_dict = torch.load("model.pth", map_location=device, weights_only=True)
    model.load_state_dict(state_dict, strict=False)
    model.eval()

    # Open default webcam (index 0)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam.")

    print("Press 'q' to quit.")
    with torch.no_grad():
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_h, frame_w = frame.shape[:2]

            # OpenCV reads BGR; convert to RGB to match training data
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            input_tensor = preprocess(rgb_frame).unsqueeze(0).to(device)  #

            # Forward pass ->
            output = model(input_tensor)

            # Decode grid back to original camera frame coordinates
            boxes, scores, class_ids = decode_grid(output, frame_w, frame_h)

            # Draw bounding boxes and labels on the frame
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
    main()
