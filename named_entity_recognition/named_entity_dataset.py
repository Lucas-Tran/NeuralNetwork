from torch.utils.data import Dataset
from torch import tensor, long
from word2idx import PAD_TOKEN
from general import LABEL_PAD


class named_entity_dataset(Dataset):
    def __init__(self, vocab, raw_dataset, max_len=128):
        self.vocab = vocab
        self.raw_dataset = raw_dataset
        self.max_len = max_len

    def __len__(self):
        return len(self.raw_dataset)

    def __getitem__(self, index):
        example = self.raw_dataset[index]
        token_ids = [self.vocab[word] for word in example["tokens"][:self.max_len]]
        token_ids += [PAD_TOKEN] * (self.max_len - len(token_ids))

        labels = example["ner_tags"][:self.max_len]
        labels += [LABEL_PAD] * (self.max_len - len(labels))

        return tensor(token_ids, dtype=long), tensor(labels, dtype=long)
