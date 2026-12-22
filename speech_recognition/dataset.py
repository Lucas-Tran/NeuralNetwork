from torchaudio.datasets import SPEECHCOMMANDS
from torch.utils.data import Dataset, DataLoader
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
    def __init__(self, split, device):
        raw_dataset = SPEECHCOMMANDS(
            root="/content/datasets/speech_commands", download=True, subset=split
        )

        print(f"Preloading {len(raw_dataset)} samples of split {split} into RAM")

        def collate_raw(batch):
            waves, lbls = [], []
            for waveform, _, label, *_ in batch:
                length = waveform.shape[-1]
                if length < 16000:
                    waveform = F.pad(waveform, (0, 16000 - length))
                elif length > 16000:
                    waveform = waveform[:, :16000]
                waves.append(waveform)
                lbls.append(CLASSES.index(label))
            return torch.stack(waves), torch.tensor(lbls, dtype=torch.long)

            # Use 2 CPU workers to read .wav files in parallel in batches of 512

        loader = DataLoader(
            raw_dataset, batch_size=512, num_workers=2, collate_fn=collate_raw
        )
        gpu_transform = transform.to(device)

        specs, labels = [], []
        with torch.no_grad():
            for waves, lbls in loader:
                spec_batch = (
                    gpu_transform(waves.to(device)).squeeze(1).transpose(1, 2)
                )
                mean = spec_batch.mean(dim=(1, 2), keepdim=True)
                std = spec_batch.std(dim=(1, 2), keepdim=True)
                spec_batch = ((spec_batch - mean) / (std + 1e-6)).cpu()
                specs.append(spec_batch)
                labels.append(lbls)

        self.specs = torch.cat(specs, dim=0)
        self.labels = torch.cat(labels, dim=0)

        print("Finished preloading")

    def __len__(self):
        return len(self.specs)

    def __getitem__(self, index):
        return self.specs[index], self.labels[index]