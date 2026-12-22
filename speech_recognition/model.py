from torch.nn import *
import torch

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ModelRNN import ModelRNN

class SpeechCommandsModel(Module):
    def __init__(self, architecture_json_path):
        super(SpeechCommandsModel, self).__init__()
        self.conv_stem = Sequential(
            Conv1d(in_channels=64, out_channels=128, kernel_size=5, stride=2, padding=2),
            BatchNorm1d(128),
            GELU(),
            Dropout(0.1),
        )
        self.rnn = ModelRNN(architecture_json_path)
        self.classifier = Sequential(LayerNorm(384 * 2), Linear(384 * 2, 35))

    def forward(self, x):
        x = x.transpose(1, 2)
        x = self.conv_stem(x)
        x = x.transpose(1, 2)

        self.rnn.reset()
        states = []
        for i in range(x.size(1)):
            h = self.rnn(x[:, i, :])
            states.append(h)

        states = torch.stack(states, dim=1)

        mean_pool = states.mean(dim=1)
        max_pool = states.max(dim=1).values
        pooled = torch.cat([mean_pool, max_pool], dim=1)

        return self.classifier(pooled)