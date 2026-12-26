from pathlib import Path
import struct
import soundfile
import torch
from torch.nn import Sequential
import torch.nn.functional as F
from torch.utils.data import Dataset
from torchaudio.datasets import SPEECHCOMMANDS
import torchaudio.transforms as T
from classes import CLASSES

transform = Sequential(
    T.MelSpectrogram(sample_rate=16000, n_fft=400, hop_length=160, n_mels=64),
    T.AmplitudeToDB(),
)


class SpeechCommandDataset(Dataset):

  def __init__(self, split):
    root = Path(__file__).resolve().parent / ".cache"
    path = root / f"{split}_data.data"

    if not path.is_file():
      root.mkdir(exist_ok=True)
      audio_dir = "SpeechCommands"
      raw_dataset = SPEECHCOMMANDS(
          root=root, folder_in_archive=audio_dir, download=True, subset=split
      )
      temporary_path = path.with_suffix(".tmp")
      with temporary_path.open("wb") as write:
        for index in range(len(raw_dataset)):
          audio_path, sample_rate, label, *_ = raw_dataset.get_metadata(index)
          samples, decoded_rate = soundfile.read(
              root / audio_dir / audio_path, dtype="float32", always_2d=True
          )
          if decoded_rate != sample_rate:
            raise ValueError(f"Expected {sample_rate} Hz, got {decoded_rate} Hz: {audio_path}")
          waveform = torch.from_numpy(samples).transpose(0, 1)
          length = waveform.shape[-1]
          if length < 16000:
            waveform = F.pad(waveform, (0, 16000 - length))
          elif length > 16000:
            waveform = waveform[:, :16000]

          # Shape: (101, 64), normalized
          specs = transform(waveform).squeeze(0).transpose(0, 1).contiguous()
          specs = (specs - specs.mean()) / (specs.std() + 1e-6)

          # Write entire (101, 64) float32 block + int32 label in 2 fast binary writes
          write.write(specs.numpy().tobytes())
          write.write(struct.pack("i", CLASSES.index(label)))

      temporary_path.replace(path)

    self.path = path
    self.file_size = path.stat().st_size
    self.input_size = struct.calcsize("f") * 101 * 64  # 25,856 bytes
    self.output_size = struct.calcsize("i")  # 4 bytes
    self.record_size = self.input_size + self.output_size  # 25,860 bytes
    self.stream = None

  def __len__(self):
    return self.file_size // self.record_size

  def __getitem__(self, index):
    if self.stream is None:
      self.stream = open(self.path, mode="rb")

    self.stream.seek(self.record_size * index)
    raw_bytes = self.stream.read(self.record_size)

    spec = (
        torch.frombuffer(raw_bytes[: self.input_size], dtype=torch.float32)
        .reshape(101, 64)
        .clone()
    )
    label = struct.unpack("i", raw_bytes[self.input_size :])[0]
    return spec, label
