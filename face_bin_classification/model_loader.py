import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from torchvision.models import resnet18, ResNet18_Weights
from storage import load_model as load_model_weights
from ModelCNN import ModelCNN

def load_model(use_pretrained: bool, device: torch.device) -> torch.nn.Module:
    if use_pretrained:
        model = resnet18(weights=ResNet18_Weights.DEFAULT)  # weights=None avoids re-downloading ImageNet weights
        model.fc = torch.nn.Linear(model.fc.in_features, 1)
        model.to(device)
        load_model_weights(model, device, filename="model_pt.pth", strict=False)
    else:
        model = ModelCNN("architecture.json")
        model.to(device)
        load_model_weights(model, device, filename="model.pth")

    model.eval()
    return model