import json
from datasets import load_dataset
from named_entity_dataset import named_entity_dataset
from word2idx import word2idx
from torch.utils.data import DataLoader
from model import NamedEntityRecognition
from torch.nn import CrossEntropyLoss
from general import LABEL_PAD
from torch import save

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from select_device import select_device
from gradient_decent import gradient_decent
from error_percentage import calculate_error_multiple_classes_multiple_outputs

if __name__ == "__main__":
    with open("hyperparameters.json") as f:
        hyperparameters = json.load(f)
    hyperparams_train = hyperparameters["train"]
    hyperparams_data = hyperparameters["data"]

    cache_dir = Path(__file__).resolve().parent / ".cache"
    cache_dir.mkdir(exist_ok=True)
    raw_dataset = load_dataset("lhoestq/conll2003", cache_dir=str(cache_dir))
    vocab = word2idx(raw_dataset["train"], cache_path=cache_dir / "word2idx.json")

    train_dataset = named_entity_dataset(vocab, raw_dataset["train"], hyperparameters["max_len"])
    dev_dataset = named_entity_dataset(vocab, raw_dataset["validation"], hyperparameters["max_len"])

    device = select_device()
    pin_memory = device.type == "cuda"
    persistent_workers = hyperparams_data["num_workers"] > 0

    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        persistent_workers=persistent_workers,
        pin_memory=pin_memory,
        **hyperparams_data
    )

    dev_loader = DataLoader(
        dev_dataset,
        shuffle=False,
        persistent_workers=persistent_workers,
        pin_memory=pin_memory,
        **hyperparams_data
    )

    model = NamedEntityRecognition(len(vocab), dropout=0.4).to(device)

    cross_entropy = CrossEntropyLoss(ignore_index=LABEL_PAD, label_smoothing=0.05)

    gradient_decent(
        device,
        model,
        train_loader,
        dev_loader,
        lambda pred, label: cross_entropy(pred.permute(0, 2, 1), label),
        hyperparams_train,
        lambda pred, label: calculate_error_multiple_classes_multiple_outputs(pred, label, ignore_label=LABEL_PAD)
    )
    save({
        "model": model.state_dict(),
        "word2idx": vocab.dictionary
    }, "model.pth")