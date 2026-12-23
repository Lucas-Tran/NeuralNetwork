from torch.nn import *

class ShakespeareTextGen(Module):
    def __init__(self, vocab_size, ):
        super(ShakespeareTextGen, self).__init__()
        self.lstm = LSTM(
            input_size=vocab_size,
            hidden_size=256,
            num_layers=1,
            batch_first=True,
        )
        self.dropout = Dropout(0.3)
        self.classifier = Linear(256, vocab_size)

    def forward(self, x):
        x, _ = self.lstm(x)
        x = self.dropout(x)
        x = self.classifier(x)
        return x