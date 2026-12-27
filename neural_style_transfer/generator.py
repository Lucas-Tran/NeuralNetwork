import argparse
from PIL import Image
from torchvision import transforms
import torch
from cost_function import Cost
import shutil

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from select_device import select_device
from storage import load_model

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

IMG_SIZE = 512


def load_image(path, imsize=512):
    image = Image.open(path).convert("RGB")

    transform = transforms.Compose([
        transforms.Resize((imsize, imsize)),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD)
    ])

    return transform(image)


def save_image(tensor, path="output.png"):
    img = tensor.detach().cpu().clone()

    mean = torch.tensor(MEAN).view(3, 1, 1)
    std = torch.tensor(STD).view(3, 1, 1)
    img = img * std + mean

    img = img.clamp(0, 1)
    pil_image = transforms.ToPILImage()(img)
    pil_image.save(path)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Apply the style of one image to another.")
    parser.add_argument("content", nargs="?", default="input/test.jpeg", help="Path to the content image")
    parser.add_argument("style", nargs="?", default="input/style.png", help="Path to the style image")
    args = parser.parse_args()

    content_img = load_image(args.content, IMG_SIZE)
    style_img = load_image(args.style, IMG_SIZE)

    output_dir = Path("output")
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)

    device = select_device()
    cost_fn = Cost(device, content_img, style_img, '22', ['1', '6', '11', '20', '29'], [1e6, 1e6, 1e6, 1e6, 1e6])

    output = content_img.clone().to(device).requires_grad_(True)

    min_val = torch.tensor([-0.485 / 0.229, -0.456 / 0.224, -0.406 / 0.225], device=device).view(3, 1, 1)
    max_val = torch.tensor([(1 - 0.485) / 0.229, (1 - 0.456) / 0.224, (1 - 0.406) / 0.225], device=device).view(3, 1, 1)

    optimizer = torch.optim.Adam([output], lr=2e-2)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=400, gamma=0.3)
    for iteration in range(2501):
        optimizer.zero_grad()
        cost = cost_fn(output)
        cost.backward()
        optimizer.step()
        # scheduler.step()

        with torch.no_grad():
            output.clamp_(min_val, max_val)

        if iteration % 100 == 0:
            print(f"Iteration {iteration} | Cost: {cost.item():.2f}")
            save_image(output, f"output/output_ittr{iteration}.png")