from torchaudio.datasets import SPEECHCOMMANDS
from torch.utils.data import Dataset
from classes import CLASSES
import torch.nn.functional as F

class SpeechCommandDataset(Dataset):
    def __init__(self, split):
        self.raw_dataset = SPEECHCOMMANDS(
            root="/content/datasets/speech_commands",
            download=True,
            subset=split
        )

    def __len__(self):
        return len(self.raw_dataset)

    def __getitem__(self, index):
        waveform, sample_rate, label, speaker_id, utterance_number = self.raw_dataset[index]
        length = waveform.shape[-1]

        if length < 16000:
            waveform = F.pad(waveform, (0, 16000 - length))

        elif length > 16000:
            waveform = waveform[:, :16000]

        return waveform, CLASSES.index(label)