from pathlib import Path
from huggingface_hub import hf_hub_download
from torch import load

def load_model(model, device, filename="model.pth", strict=True, *, directory: Path | None = None):
    checkpoint = load_data(device, filename=filename, weights_only=True, directory=directory)
    model.load_state_dict(checkpoint, strict=strict)

def load_data(device, filename="model.pth", weights_only=False, *, directory: Path | None = None):
    directory = Path.cwd() if directory is None else directory
    local_path = directory / filename
    if not local_path.exists():
        hf_hub_download(
            repo_id=f"Lucas-Tran123/{directory.name}",
            filename=filename,
            local_dir=directory
        )
    return load(local_path, weights_only=weights_only, map_location=device)