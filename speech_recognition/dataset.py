from torchaudio.datasets import SPEECHCOMMANDS
from torch.utils.data import Dataset
from classes import CLASSES
import torch.nn.functional as F
import torchaudio.transforms as T
from torch.nn import Sequential
import torch

transform = Sequential(
        T.MelSpectrogram(
            sample_rate=16000, n_fft=400, hop_length=160, n_mels=64
        ),
        T.AmplitudeToDB(),
    )

class SpeechCommandDataset(Dataset):
    def __init__(self, split):
        raw_dataset = SPEECHCOMMANDS(
            root="/content/datasets/speech_commands", download=True, subset=split
        )

        print(f"Preloading {len(raw_dataset)} samples of split {split} into RAM")
        specs, labels = [], []

        for i in range(len(raw_dataset)):
            if i % 2000 == 0 or i == len(raw_dataset) - 1:
                print(
                    f"\rProcessing example {i + 1} of {len(raw_dataset)}", end="", flush=True
                )
            waveform, _, label, *_ = raw_dataset[i]
            length = waveform.shape[-1]
            if length < 16000:
                waveform = F.pad(waveform, (0, 16000 - length))
            elif length > 16000:
                waveform = waveform[:, :16000]

            specs.append(transform(waveform).squeeze(0).transpose(0, 1))
            labels.append(CLASSES.index(label))
        print()

        self.specs = torch.stack(specs)
        self.labels = torch.tensor(labels, dtype=torch.long)

        print("Finished preloading")

    def __len__(self):
        return len(self.specs)

    def __getitem__(self, index):
        return self.specs[index], self.labels[index]