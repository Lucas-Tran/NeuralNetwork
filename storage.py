from pathlib import Path
from huggingface_hub import hf_hub_download
from torch import load

def load_model(model, device, filename="model.pth", strict=True):
    local_path = Path.cwd() / filename
    if not local_path.exists():
        hf_hub_download(
            repo_id=f"Lucas-Tran123/{Path.cwd().name}",
            filename=filename,
            local_dir=Path.cwd()
        )
    model.load_state_dict(load(local_path, weights_only=True, map_location=device), strict=strict)