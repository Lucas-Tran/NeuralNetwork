import torch
import cv2
from torchvision import transforms
import json
from torchvision.models import resnet18
from dataset import transform, transform_pt
import sys


import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ModelCNN import ModelCNN
from select_device import select_device
from storage import load_model as load_model_weights

def load_model(use_pretrained: bool, device: torch.device) -> torch.nn.Module:
    if use_pretrained:
        model = resnet18(weights=None)  # weights=None avoids re-downloading ImageNet weights
        model.fc = torch.nn.Linear(model.fc.in_features, 1)
        weights_path = "model_pt.pth"
    else:
        model = ModelCNN("architecture.json")
        weights_path = "model.pth"

    model.to(device)
    load_model_weights(model, device, filename=weights_path)
    model.eval()
    return model

def predict(frame, model, preprocess, device):
    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    tensor = preprocess(image).unsqueeze(0).to(device)

    with torch.inference_mode():
        logits = model(tensor)
        probability = torch.sigmoid(logits).item()

    prediction = "Face" if probability >= 0.5 else "Not Face"
    return prediction, probability

if __name__ == '__main__':
    with open("use_pretrained.json", "r") as f:
        use_pretrained = json.load(f)["use_pretrained"]
    device = select_device()

    model = load_model(use_pretrained, device)

    base_transform = transform_pt if use_pretrained else transform
    preprocess = transforms.Compose([
        transforms.ToPILImage(),
        base_transform,
    ])

    cap = cv2.VideoCapture(0)
    size = int(sys.argv[1]) if len(sys.argv) > 1 else 720
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, size)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size)

    if not cap.isOpened():
        raise RuntimeError("Could not open camera")

    try:
        while True:
            ret, frame = cap.read()

            if not ret:
                break

            frame = cv2.flip(frame, 1)

            h, w, _ = frame.shape
            side = min(h, w)
            x1, y1 = (w - side) // 2, (h - side) // 2
            frame = frame[y1:y1 + side, x1:x1 + side]
    

            prediction, probability = predict(frame, model, preprocess, device)

            color = (0, 255, 0) if prediction == "Face" else (0, 0, 255)
            text = f"{prediction}: {probability:.2%}"

            cv2.putText(
                frame,
                text,
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                color,
                2,
            )

            cv2.imshow("Face Classifier", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()