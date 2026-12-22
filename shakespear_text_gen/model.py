from torch.nn import *

class ShakespeareTextGen(Module):
    def __init__(self, vocab_size, hidden_size=256):
        super(ShakespeareTextGen, self).__init__()
        self.lstm = LSTM(
            input_size=vocab_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
        )
        self.classifier = Linear(hidden_size, vocab_size)

    def forward(self, x):
        x, _ = self.lstm(x)
        x = self.classifier(x)
        return x