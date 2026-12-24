from torch.nn import *
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from general import NUM_CLASSES
from word2idx import PAD_TOKEN, UNKNOWN_TOKEN
import torch

class NamedEntityRecognition(Module):
    def __init__(self, vocab_size, dropout=0.3):
        super(NamedEntityRecognition, self).__init__()
        embedding_dim = 100
        hidden_dim = 100
        self.embedding = Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=PAD_TOKEN
        )
        self.lstm = LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            dropout=dropout,
            batch_first=True,
            bidirectional=True
        )
        self.dropout = Dropout(p=dropout)
        self.classifier = Linear(in_features=hidden_dim * 2, out_features=NUM_CLASSES)

    def forward(self, tokens):
        if self.training:
            word_drop = (torch.rand_like(tokens, dtype=torch.float32) < 0.05) & (tokens != PAD_TOKEN)
            tokens = torch.where(word_drop, UNKNOWN_TOKEN, tokens)

        orig_length = tokens.size(1)
        lengths = (tokens != PAD_TOKEN).sum(dim=1).cpu() # Sum across dim=1, which is the sequence length
        tokens = pack_padded_sequence(
            self.embedding(tokens),
            lengths,
            batch_first=True,
            enforce_sorted=False
        )

        tokens, _ = self.lstm(tokens)

        tokens, _ = pad_packed_sequence(
            tokens,
            batch_first=True,
            padding_value=0,
            total_length=orig_length
        )

        return self.classifier(self.dropout(tokens))