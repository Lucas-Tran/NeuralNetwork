import argparse
import socket
import cv2
import torch
import torchvision.transforms.v2 as v2
from torchvision.ops import nms
from flask import Flask, Response
from general import get_model

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from select_device import select_device

IMG_SIZE = 224
GRID_SIZE = 7
CONF_THRESHOLD = 0.40
NMS_IOU_THRESHOLD = 0.45
DEFAULT_DISPLAY_SIZE = 480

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

app = Flask(__name__)


def get_lan_ip():
    """Finds your computer's local Wi-Fi/LAN IP address."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except Exception:
        return "127.0.0.1"


def crop_to_square(frame, square_size):
    h, w = frame.shape[:2]
    side = min(h, w)
    top = (h - side) // 2
    left = (w - side) // 2
    cropped = frame[top : top + side, left : left + side]
    return cv2.resize(cropped, (square_size, square_size), interpolation=cv2.INTER_LINEAR)


def decode_grid(output, frame_w, frame_h, conf_thresh=CONF_THRESHOLD):
    out = output.squeeze(0)
    obj_probs = torch.sigmoid(out[0])
    cls_probs = torch.softmax(out[1:21], dim=0)
    max_cls_probs, cls_indices = torch.max(cls_probs, dim=0)
    scores = obj_probs * max_cls_probs
    box_preds = torch.clamp(out[21:25], 0.0, 1.0)

    boxes, valid_scores, valid_classes = [], [], []
    for gy in range(GRID_SIZE):
        for gx in range(GRID_SIZE):
            score = scores[gy, gx].item()
            if score < conf_thresh:
                continue

            cls_id = cls_indices[gy, gx].item() + 1
            x_offset, y_offset, w, h = box_preds[:, gy, gx].tolist()

            x_center = (gx + x_offset) / GRID_SIZE
            y_center = (gy + y_offset) / GRID_SIZE

            xmin = max(0, min(int((x_center - w / 2.0) * frame_w), frame_w - 1))
            ymin = max(0, min(int((y_center - h / 2.0) * frame_h), frame_h - 1))
            xmax = max(0, min(int((x_center + w / 2.0) * frame_w), frame_w - 1))
            ymax = max(0, min(int((y_center + h / 2.0) * frame_h), frame_h - 1))

            if xmax <= xmin or ymax <= ymin:
                continue

            boxes.append([xmin, ymin, xmax, ymax])
            valid_scores.append(score)
            valid_classes.append(cls_id)

    if not boxes:
        return [], [], []

    keep = nms(
        torch.tensor(boxes, dtype=torch.float32),
        torch.tensor(valid_scores, dtype=torch.float32),
        NMS_IOU_THRESHOLD,
    )
    return [boxes[i] for i in keep], [valid_scores[i] for i in keep], [valid_classes[i] for i in keep]


def generate_frames(device, model, square_size, source):
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")

    try:
        with torch.no_grad():
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                # Mirror only if using local webcam (integer index)
                if isinstance(source, int):
                    frame = cv2.flip(frame, 1)

                frame = crop_to_square(frame, square_size)
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                input_tensor = preprocess(rgb_frame).unsqueeze(0).to(device)

                output = model(input_tensor)
                boxes, scores, class_ids = decode_grid(output, square_size, square_size)

                for (xmin, ymin, xmax, ymax), score, cls_id in zip(boxes, scores, class_ids):
                    label = f"{VOC_CLASSES[cls_id]}: {score:.2f}"
                    cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), (0, 255, 0), 2)
                    cv2.putText(
                        frame, label, (xmin, max(ymin - 8, 15)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2
                    )

                # Encode annotated frame as JPEG for MJPEG HTTP streaming
                ok, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if not ok:
                    continue

                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"
                )
    finally:
        cap.release()


@app.route("/")
def index():
    return """
    <html>
      <head>
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>YOLO LAN Detector</title>
        <style>
          body { margin: 0; background: #111; display: flex; justify-content: center; align-items: center; height: 100vh; }
          img { max-width: 95vw; max-height: 95vh; border: 2px solid #00ff00; border-radius: 8px; }
        </style>
      </head>
      <body>
        <img src="/video_feed" />
      </body>
    </html>
    """


@app.route("/video_feed")
def video_feed():
    return Response(
        generate_frames(app.config["DEVICE"], app.config["MODEL"], app.config["SQUARE_SIZE"], app.config["SOURCE"]),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run YOLO detector over LAN.")
    parser.add_argument("--size", type=int, default=DEFAULT_DISPLAY_SIZE, help="Square frame size")
    parser.add_argument("--port", type=int, default=5000, help="LAN server port (default: 5000)")
    parser.add_argument("--source", type=str, default="0", help="Camera index (0) or phone IP stream URL")
    args = parser.parse_args()

    device = select_device()
    model = get_model().to(device)
    state_dict = torch.load("model.pth", map_location=device, weights_only=True)
    model.load_state_dict(state_dict, strict=False)
    model.eval()

    app.config["DEVICE"] = device
    app.config["MODEL"] = model
    app.config["SQUARE_SIZE"] = args.size
    app.config["SOURCE"] = int(args.source) if args.source.isdigit() else args.source

    lan_ip = get_lan_ip()
    print(f"\nOpen on your phone (same Wi-Fi): http://{lan_ip}:{args.port}\n")
    app.run(host="0.0.0.0", port=args.port, threaded=False)
