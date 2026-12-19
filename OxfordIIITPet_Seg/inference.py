import cv2
import numpy as np
from torch import load, argmax, no_grad
from torchvision import transforms
from torch.nn.functional import one_hot

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from select_device import select_device
from ModelUNet import ModelUNet

transform = transforms.ToTensor()

@no_grad()
def predict(frame, model, device):
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    input_tensor = transform(rgb_frame).unsqueeze(0).to(device)
    output = model(input_tensor)
    class_labels = argmax(output, dim=1)
    mask = one_hot(class_labels, 3).squeeze(0) * 255
    return mask.cpu().numpy().astype(np.uint8)

def crop_to_square(frame):
    height, width = frame.shape[:2]
    square_size = min(width, height)
    return frame[
        (height - square_size)//2:(height + square_size)//2,
        (width - square_size)//2:(width + square_size)//2]

if __name__ == "__main__":
    device = select_device()
    model = ModelUNet("architecture.json").to(device)
    model.load_state_dict(load("model.pth", weights_only=True, map_location=device))

    cap = cv2.VideoCapture(0)

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)
        frame = crop_to_square(frame)

        segmentation = predict(frame, model, device)

        cv2.imshow('Video Feed', segmentation)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()