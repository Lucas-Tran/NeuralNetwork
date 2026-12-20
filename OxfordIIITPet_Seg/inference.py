import cv2
import numpy as np
import subprocess
from torch import load, argmax, no_grad
from torchvision import transforms
from torch.nn.functional import one_hot

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from select_device import select_device
from ModelUNet import ModelUNet

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Resize((256, 256)),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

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

def show_segmentation(image, model, device, window_title='Segmented Snapshot'):
    segmentation = predict(image, model, device)
    cv2.imshow(window_title, np.hstack((
        cv2.resize(image, (400, 400), interpolation=cv2.INTER_AREA),
        cv2.resize(segmentation, (400, 400), interpolation=cv2.INTER_NEAREST)
    )))

def load_image_dialog():
    script = 'POSIX path of (choose file with prompt "Select an image" of type {"public.image"})'
    result = subprocess.run(["osascript", "-e", script], capture_output=True, text=True)
    return result.stdout.strip()

if __name__ == "__main__":
    device = select_device()
    model = ModelUNet("architecture.json").to(device)
    model.load_state_dict(load("model.pth", weights_only=True, map_location=device))
    model.eval()

    cap = cv2.VideoCapture(0)

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)
        frame = crop_to_square(frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord(' '):
            show_segmentation(frame, model, device)
        elif key == ord('l'):
            file_path = load_image_dialog()
            if file_path:
                loaded_img = cv2.imread(file_path)
                if loaded_img is not None:
                    loaded_img = crop_to_square(loaded_img)
                    show_segmentation(loaded_img, model, device)
                else:
                    print(f"Error: Could not read image at {file_path}")
        elif key == ord('q'):
            break



        cv2.putText(
            frame,
            "Blue: Pet Body",
            (5, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 0),
            2,
            cv2.LINE_AA
        )
        cv2.putText(
            frame,
            "Green: Background",
            (5, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 0),
            2,
            cv2.LINE_AA
        )
        cv2.putText(
            frame,
            "Red: Pet Edges",
            (5, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 0),
            2,
            cv2.LINE_AA
        )
        cv2.imshow("Live Feed (Press 'space' to segment)", frame)

    cap.release()
    cv2.destroyAllWindows()