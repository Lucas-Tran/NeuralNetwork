import sys
from pathlib import Path
import torch
import torch.nn.functional as F
import torchaudio
import torchaudio.transforms as T

from classes import CLASSES
from model import SpeechCommandsModel

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from select_device import select_device

mel_transform = torch.nn.Sequential(
    T.MelSpectrogram(sample_rate=16000, n_fft=400, hop_length=160, n_mels=64),
    T.AmplitudeToDB(),
)

def preprocess_audio(audio_path: str) -> torch.Tensor:
  waveform, sample_rate = torchaudio.load(audio_path)

  if waveform.shape[0] > 1:
    waveform = waveform.mean(dim=0, keepdim=True)

  if sample_rate != 16000:
    resampler = T.Resample(orig_freq=sample_rate, new_freq=16000)
    waveform = resampler(waveform)

  length = waveform.shape[-1]
  if length < 16000:
    waveform = F.pad(waveform, (0, 16000 - length))
  elif length > 16000:
    waveform = waveform[:, :16000]

  specs = mel_transform(waveform).squeeze(0).transpose(0, 1).contiguous()
  specs = (specs - specs.mean()) / (specs.std() + 1e-6)
  return specs.unsqueeze(0)

def predict(model: SpeechCommandsModel, device: torch.device, audio_path: str):
  inputs = preprocess_audio(audio_path).to(device)

  with torch.no_grad():
    logits = model(inputs)
    probs = torch.softmax(logits, dim=-1)
    confidence, pred_idx = torch.max(probs, dim=-1)

  predicted_word = CLASSES[pred_idx.item()]
  return predicted_word, confidence.item()

if __name__ == "__main__":
  device = select_device()

  model = SpeechCommandsModel("architecture.json").to(device)
  model.load_state_dict(torch.load("model.pth", map_location=device))
  model.eval()
  print(f"Model loaded on {device}. Ready for inference!\n")

  while True:
    user_input = input("Enter path to .wav file (or 'q' to quit): ").strip()

    if user_input.lower() == "q":
      print("Exiting...")
      break

    if not user_input:
      continue

    # Strip surrounding quotes in case you drag-and-drop a file into the terminal
    wav_path = user_input.strip("\"'")

    if not Path(wav_path).is_file():
      print(f"File not found: {wav_path}\n")
      continue

    try:
      word, conf = predict(model, device, wav_path)
      print(f"Prediction: {word} ({conf * 100:.2f}% confidence)\n")
    except Exception as e:
      print(f"Error processing file: {e}\n")
