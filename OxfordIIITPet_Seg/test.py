import torch
from torch.utils.data import DataLoader
from Oxford_Dataset import Oxford_Dataset_Full, Oxford_Dataset


import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from select_device import select_device
from ModelUNet import ModelUNet

device = select_device()
test_raw = Oxford_Dataset_Full("test")
test_dataset = Oxford_Dataset("dev", test_raw)  # Applies Normalize + {0, 1, 2} mask formatting
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=2)

model = ModelUNet("architecture.json").to(device)
model.load_state_dict(torch.load("model.pth", weights_only=True, map_location=device))
model.eval()

intersections = torch.zeros(3, device=device)
unions = torch.zeros(3, device=device)

with torch.no_grad():
    for X, Y in test_loader:
        X, Y = X.to(device), Y.to(device)
        preds = model(X).argmax(dim=1)
        for cls in range(3):
            intersections[cls] += ((preds == cls) & (Y == cls)).sum()
            unions[cls] += ((preds == cls) | (Y == cls)).sum()

class_names = ["Pet Body", "Background", "Pet Edges"]
ious = (intersections / (unions + 1e-6)) * 100.0
for name, iou in zip(class_names, ious):
    print(f"{name} IoU: {iou:.2f}%")
print(f"Mean IoU (mIoU): {ious.mean():.2f}%")
