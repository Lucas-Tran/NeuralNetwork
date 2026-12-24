from pathlib import Path
import json
from collections import Counter

PAD_TOKEN = 0
UNKNOWN_TOKEN = 1

class word2idx:
    def __init__(self, dataset, cache_path="word2idx.json", min_freq=2):
        if isinstance(dataset, dict):
            self.dictionary = dataset
            return
        path = Path(cache_path)

        if path.is_file():
            with open(path) as f:
                self.dictionary = json.load(f)
            return

        counts = Counter(word for example in dataset for word in example["tokens"])

        self.dictionary = {"<PAD>": PAD_TOKEN, "<UNK>": UNKNOWN_TOKEN}
        for word, count in counts.items():
            if count >= min_freq:
                self.dictionary[word] = len(self.dictionary)

        with open(path, "w") as f:
            json.dump(self.dictionary, f)

    def __len__(self):
        return len(self.dictionary)

    def __getitem__(self, word):
        return self.dictionary.get(word, UNKNOWN_TOKEN)