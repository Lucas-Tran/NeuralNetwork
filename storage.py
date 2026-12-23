from pathlib import Path
from huggingface_hub import hf_hub_download
from torch import load

def load_model(model, device, filename="model.pth", strict=True):
    model.load_state_dict(load_data(device, filename=filename, weights_only=True), strict=strict)

def load_data(device, filename="model.pth", weights_only=False):
    local_path = Path.cwd() / filename
    if not local_path.exists():
        hf_hub_download(
            repo_id=f"Lucas-Tran123/{Path.cwd().name}",
            filename=filename,
            local_dir=Path.cwd()
        )
    return load(local_path, weights_only=weights_only, map_location=device)