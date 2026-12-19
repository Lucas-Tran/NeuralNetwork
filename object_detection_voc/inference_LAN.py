import argparse
import base64
import socket
import cv2
import numpy as np
import torch
import torchvision.transforms.v2 as v2
from torchvision.ops import nms
from flask import Flask, jsonify, request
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
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except Exception:
        return "127.0.0.1"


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
        return []

    keep = nms(
        torch.tensor(boxes, dtype=torch.float32),
        torch.tensor(valid_scores, dtype=torch.float32),
        NMS_IOU_THRESHOLD,
    )

    detections = []
    for i in keep:
        detections.append({
            "box": boxes[i],
            "label": VOC_CLASSES[valid_classes[i]],
            "score": round(valid_scores[i], 2),
        })
    return detections


@app.route("/")
def index():
    size = app.config["SQUARE_SIZE"]
    return f"""
    <!DOCTYPE html>
    <html>
    <head>
      <meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no">
      <title>Phone YOLO Detector</title>
      <style>
        body {{
          margin: 0; background: #111; color: #fff; font-family: sans-serif;
          display: flex; flex-direction: column; align-items: center; justify-content: center; height: 100vh;
        }}
        .container {{
          position: relative; width: min(92vw, {size}px); height: min(92vw, {size}px);
          border: 2px solid #00ff00; border-radius: 8px; overflow: hidden;
        }}
        video, canvas {{
          position: absolute; top: 0; left: 0; width: 100%; height: 100%; object-fit: cover;
        }}
        #status {{ margin-top: 10px; font-size: 14px; color: #0f0; }}
      </style>
    </head>
    <body>
      <div class="container">
        <video id="video" autoplay playsinline muted></video>
        <canvas id="overlay" width="{size}" height="{size}"></canvas>
      </div>
      <div id="status">Starting phone camera...</div>

      <script>
        const SIZE = {size};
        const video = document.getElementById("video");
        const overlay = document.getElementById("overlay");
        const ctx = overlay.getContext("2d");
        const statusEl = document.getElementById("status");

        // Offscreen canvas to center-crop and resize frames to SIZE x SIZE before sending
        const sendCanvas = document.createElement("canvas");
        sendCanvas.width = SIZE;
        sendCanvas.height = SIZE;
        const sendCtx = sendCanvas.getContext("2d");

        async function startCamera() {{
          try {{
            // Request phone's rear camera ("environment")
            const stream = await navigator.mediaDevices.getUserMedia({{
              video: {{ facingMode: {{ ideal: "environment" }} }},
              audio: false
            }});
            video.srcObject = stream;
            await video.play();
            statusEl.textContent = "Running live detection...";
            requestAnimationFrame(processLoop);
          }} catch (err) {{
            statusEl.textContent = "Camera error: " + err.message;
          }}
        }}

        let busy = false;
        async function processLoop() {{
          if (!busy && video.readyState === video.HAVE_ENOUGH_DATA) {{
            busy = true;
            const t0 = performance.now();

            // Center-crop rectangular phone camera feed into a square
            const vw = video.videoWidth;
            const vh = video.videoHeight;
            const side = Math.min(vw, vh);
            const sx = (vw - side) / 2;
            const sy = (vh - side) / 2;
            sendCtx.drawImage(video, sx, sy, side, side, 0, 0, SIZE, SIZE);

            const dataUrl = sendCanvas.toDataURL("image/jpeg", 0.75);

            try {{
              const res = await fetch("/predict", {{
                method: "POST",
                headers: {{ "Content-Type": "application/json" }},
                body: JSON.stringify({{ image: dataUrl }})
              }});
              const data = await res.json();

              // Draw bounding boxes on the transparent overlay canvas
              ctx.clearRect(0, 0, SIZE, SIZE);
              ctx.lineWidth = 3;
              ctx.font = "bold 16px sans-serif";

              for (const det of data.detections) {{
                const [xmin, ymin, xmax, ymax] = det.box;
                const text = `${{det.label}}: ${{det.score.toFixed(2)}}`;

                ctx.strokeStyle = "#00ff00";
                ctx.strokeRect(xmin, ymin, xmax - xmin, ymax - ymin);

                ctx.fillStyle = "#00ff00";
                ctx.fillText(text, xmin + 4, Math.max(ymin - 6, 18));
              }}

              const ms = Math.round(performance.now() - t0);
              statusEl.textContent = `Latency: ${{ms}} ms (~${{Math.round(1000 / Math.max(ms, 1))}} FPS)`;
            }} catch (e) {{
              console.error(e);
            }}
            busy = false;
          }}
          requestAnimationFrame(processLoop);
        }}

        startCamera();
      </script>
    </body>
    </html>
    """


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True)
    if not data or "image" not in data:
        return jsonify({"detections": []})

    # Decode base64 JPEG sent from phone browser
    header, encoded = data["image"].split(",", 1)
    img_bytes = base64.b64decode(encoded)
    np_arr = np.frombuffer(img_bytes, np.uint8)
    frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    if frame is None:
        return jsonify({"detections": []})

    square_size = app.config["SQUARE_SIZE"]
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    input_tensor = preprocess(rgb_frame).unsqueeze(0).to(app.config["DEVICE"])

    with torch.no_grad():
        output = app.config["MODEL"](input_tensor)
        detections = decode_grid(output, square_size, square_size)

    return jsonify({"detections": detections})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run YOLO detector using phone browser camera.")
    parser.add_argument("--size", type=int, default=DEFAULT_DISPLAY_SIZE, help="Square capture size")
    parser.add_argument("--port", type=int, default=5000, help="LAN server port (default: 5000)")
    args = parser.parse_args()

    device = select_device()
    model = get_model().to(device)
    state_dict = torch.load("model.pth", map_location=device, weights_only=True)
    model.load_state_dict(state_dict, strict=False)
    model.eval()

    app.config["DEVICE"] = device
    app.config["MODEL"] = model
    app.config["SQUARE_SIZE"] = args.size

    lan_ip = get_lan_ip()
    print(f"\nOpen on your phone (same Wi-Fi): https://{lan_ip}:{args.port}\n")
    # ssl_context="adhoc" enables HTTPS so mobile browsers allow camera access over LAN
    app.run(host="0.0.0.0", port=args.port, ssl_context="adhoc")
