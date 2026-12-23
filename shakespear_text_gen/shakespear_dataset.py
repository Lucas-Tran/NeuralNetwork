import os
import urllib.request
import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F

class ShakespeareDataset(Dataset):
    _full_data = None
    char_to_idx = None
    idx_to_char = None

    def __init__(self, split="train", seq_len=128, stride=None):
        self.seq_len = seq_len
        # Default to non-overlapping chunks if stride is not specified
        self.stride = stride if stride is not None else seq_len

        # Lazy-load and encode the text once across all instances
        if ShakespeareDataset._full_data is None:
            if not os.path.exists("shakespeare.txt"):
                url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
                urllib.request.urlretrieve(url, "shakespeare.txt")

            with open("shakespeare.txt", "r", encoding="utf-8") as f:
                text = f.read()

            chars = sorted(list(set(text)))
            ShakespeareDataset.char_to_idx = {ch: i for i, ch in enumerate(chars)}
            ShakespeareDataset.idx_to_char = {i: ch for i, ch in enumerate(chars)}
            ShakespeareDataset._full_data = torch.tensor(
                [ShakespeareDataset.char_to_idx[c] for c in text], dtype=torch.long
            )

        # Spawned DataLoader workers receive instance state, not the class cache.
        self.char_to_idx = ShakespeareDataset.char_to_idx
        self.idx_to_char = ShakespeareDataset.idx_to_char

        # Slice the appropriate split
        n = int(0.9 * len(self._full_data))
        if split == "train":
            self.data = self._full_data[:n]
        elif split == "dev":
            self.data = self._full_data[n:]
        else:
            raise ValueError("split must be 'train' or 'dev'")

    @property
    def vocab_size(self):
        return len(self.char_to_idx)

    def __len__(self):
        return (len(self.data) - self.seq_len) // self.stride

    def __getitem__(self, index):
        start = index * self.stride
        x = self.data[start: start + self.seq_len]
        x = F.one_hot(x, num_classes=self.vocab_size).float()
        y = self.data[start + 1: start + self.seq_len + 1]
        return x, y