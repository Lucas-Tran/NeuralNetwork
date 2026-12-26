# NeuralNetwork

A collection of PyTorch projects for image recognition, text generation,
speech recognition, and regression.

## Installation

Install Git and Python 3.10 or newer (Python 3.12 is recommended).
All projects share one virtual environment; you do not need to install
dependencies again in each folder.

```bash
git clone https://github.com/Lucas-Tran/NeuralNetwork.git
cd NeuralNetwork
./setup.sh
source ./activate
```

On macOS or Linux, setup creates `.venv`, installs `requirements.txt`, checks
dependencies, and links `activate` at the repository root. To choose an
interpreter, run `PYTHON=python3.12 ./setup.sh`. If switching Python versions,
move the old `.venv` aside before rerunning setup. On Windows PowerShell, use
`py -3.12 -m venv .venv`, `.\.venv\Scripts\Activate.ps1`,
`python -m pip install -r requirements.txt`, and `python -m pip check`.

Start each project from its directory with the shared environment active; the
commands below assume you start at the repository root. Open a new terminal
or return to the root before switching projects. Scripts select CUDA, Apple
MPS, or CPU based on availability. Webcam demos also need a desktop session
and camera permission.

Model checkpoints and downloaded datasets are not included in the clone.
First runs need internet access for the downloads described below. Demos that
use a checkpoint look for it in the project folder and download the published
weights from Hugging Face if it is missing. Training writes a checkpoint in the
project folder; it can replace the downloaded one. Edit the project's
`hyperparameters.json` to change training settings.

## Projects

### MNIST (`MNIST/`)

Classifies handwritten digits from 0 to 9 with a convolutional network.
Run `cd MNIST`, then:

- **Demo:** `python inference.py`, then draw a digit at
  [localhost:7860](http://localhost:7860).
- **Train:** `python train.py`. Torchvision downloads MNIST into the project.

### EMNIST (`EMNIST/`)

Classifies handwritten digits and letters from the EMNIST Balanced split.
Run `cd EMNIST`, then:

- **Demo:** `python inference.py`, then draw a character at
  [localhost:7860](http://localhost:7860). Stop the MNIST demo first if it is running.
- **Train:** `python train.py`. Torchvision downloads EMNIST into the project.

### Oxford-IIIT Pet segmentation (`OxfordIIITPet_Seg/`)

Uses a U-Net to label pixels as pet, boundary, or background.
Run `cd OxfordIIITPet_Seg`, then:

- **Demo:** `python inference.py`. Press Space to segment a webcam frame,
  `l` to choose an image on macOS, or `q` to quit.
- **Train:** `python train.py`. Downloads Oxford-IIIT Pet images and masks
  into `.cache/OxfordIIITPet/` and splits the `trainval` set for training and validation.

### Face classification (`face_bin_classification/`)

Classifies the center of a webcam frame as face or not face.
Run `cd face_bin_classification`, then:

- **Demo:** `python inference.py`. Press `q` to quit.
- **Train:** `python train.py`. Downloads `theoriclabs/face-or-not` from
  Hugging Face.
- **Model choice:** `use_pretrained.json` selects the default pretrained
  ResNet-18 (`model_pt.pth`, settings in `hyperparameters_pt.json`) or a
  custom CNN (`model.pth`, settings in `hyperparameters.json`). Use the same
  setting for training and inference.

### House-price regression (`house_pricing/`)

Estimates a house price from its size, bedrooms, bathrooms, and age.
Run `cd house_pricing`, then:

- **Demo:** `python inference.py`. For example, enter `2`, `3`, `2`, and `1`
  at the prompts for a 2,000-square-foot house with three bedrooms, two
  bathrooms, and an age of ten years. Enter `q` at the first prompt to quit.
- **Train:** `python train.py`. Uses the included `data/train.json` and
  `data/dev.json`; no dataset download is needed.

### Named entity recognition (`named_entity_recognition/`)

Labels person, organization, location, and miscellaneous names in English text.
Run `cd named_entity_recognition`, then:

- **Demo:** `python inference.py`. Enter a sentence such as
  `Ada Lovelace lived in London.` or type `exit` to quit.
- **Train:** `python train.py`. Downloads the CoNLL-2003 dataset
  (`lhoestq/conll2003`) and caches it and the vocabulary under `.cache/`.

### Neural style transfer (`neural_style_transfer/`)

Uses pretrained VGG-19 features to apply one image's style to another.
Run `cd neural_style_transfer`, then:

- **Demo:** `python generator.py /path/to/content.jpg /path/to/style.jpg`.
  Supply your own two images. VGG-19 weights download on first use. The script
  **replaces the `output/` directory** and saves intermediate images there.
- **Train:** No dataset or model training is needed; the script optimizes
  the output image for the supplied pair.

### Pascal VOC object detection (`object_detection_voc/`)

Uses a YOLOv8 backbone with a custom head to detect the 20 Pascal VOC classes.
Run `cd object_detection_voc`, then:

- **Demo:** `python inference.py` (optionally `--size 480`). Press `q` to
  quit. The backbone uses `yolov8n.pt`, which Ultralytics downloads if missing.
- **Train:** `python train.py`. Downloads Pascal VOC 2012 on first use or
  reuses an extracted `VOCdevkit/VOC2012/` in the project. Training preloads
  images into RAM and needs tens of gigabytes of free memory.

### Shakespeare text generation (`shakespear_text_gen/`)

Generates Shakespeare-like text one character at a time with an LSTM.
Run `cd shakespear_text_gen`, then:

- **Demo:** `python generation.py`. Enter a seed character such as `T`.
  Press Ctrl+C to stop generation.
- **Train:** `python train.py`. Downloads Tiny Shakespeare as
  `shakespeare.txt` if the corpus is missing.

### Speech commands (`speech_recognition/`)

Recognizes 35 spoken commands, including words such as `down`, `left`, and `yes`.
Run `cd speech_recognition`, then:

- **Demo:** `python inference.py`. Enter the path to your own WAV recording
  containing one spoken command or `q` to quit.
- **Train:** `python train.py`. Downloads Google Speech Commands v0.02 and
  saves preprocessed mel spectrograms in `.cache/`. Both training and
  inference decode WAV files with SoundFile; FFmpeg is not required.
