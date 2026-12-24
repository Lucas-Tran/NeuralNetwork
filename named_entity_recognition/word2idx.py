from pathlib import Path
import json

PAD_TOKEN = 0
UNKNOWN_TOKEN = 1

class word2idx:
    def __init__(self, dataset, cache_path="word2idx.json"):
        if isinstance(dataset, dict):
            self.dictionary = dataset
            return
        path = Path(cache_path)

        if path.is_file():
            with open(path) as f:
                self.dictionary = json.load(f)
            return

        self.dictionary = {"<PAD>": PAD_TOKEN, "<UNK>": UNKNOWN_TOKEN}
        for example in dataset:
            for word in example["tokens"]:
                if word not in self.dictionary:
                    self.dictionary[word] = len(self.dictionary)

        with open(path, "w") as f:
            json.dump(self.dictionary, f)

    def __len__(self):
        return len(self.dictionary)

    def __getitem__(self, word):
        return self.dictionary.get(word, UNKNOWN_TOKEN)