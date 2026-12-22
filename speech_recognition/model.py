from torch.nn import *

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ModelRNN import ModelRNN

class SpeechCommandsModel(Module):
    def __init__(self, architecture_json_path):
        super(SpeechCommandsModel, self).__init__()
        self.rnn = ModelRNN(architecture_json_path)

    def forward(self, x):
        self.rnn.reset()

        for i in range(x.size(1)):
            output = self.rnn(x[:, i, :])

        return output