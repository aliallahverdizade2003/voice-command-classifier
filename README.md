# Voice Command Classifier

A bachelor's thesis project on recognizing spoken commands for ultrasound imaging. It uses audio signal processing and machine learning to study wake-word detection and recognition of 14 English ultrasound commands.

## Notebooks

| Notebook | What it does |
| --- | --- |
| [`Hey_Nova.ipynb`](./Hey_Nova.ipynb) | Detects the **Hey Nova** wake word using an adaptive PCEN front end and a CNN. |
| [`other_commands.ipynb`](./other_commands.ipynb) | Trains and evaluates an adaptive PCEN + CNN classifier for 14 ultrasound commands and a negative class. |
| [`other_commands_sherpa_onnx.ipynb`](./other_commands_sherpa_onnx.ipynb) | Runs a pretrained Zipformer keyword spotter from [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) on the real-audio test set. |

The two PyTorch notebooks use Google Drive for their training data and checkpoints. See the [model loading and retraining report](./training-inference-report-fa.html) for the setup and the [Persian project guide](./voice-command-classifier-guide-fa.html) for an explanation of the audio processing and model architecture.

## Run the sherpa-onnx benchmark

1. Download [`dataset_real_test_v1.zip`](https://github.com/aliallahverdizade2003/voice-command-classifier/raw/refs/heads/main/dataset_real_test_v1.zip).
2. Open the [sherpa-onnx notebook in Colab](https://colab.research.google.com/github/aliallahverdizade2003/voice-command-classifier/blob/main/other_commands_sherpa_onnx.ipynb) and upload the ZIP in the **Files** pane. If the ZIP is on Google Drive, set `USE_GOOGLE_DRIVE = True` and check `DATASET`. In Jupyter, put the ZIP alongside the notebook.
3. Run all cells in order. The first run downloads the pretrained model. The notebook runs on CPU and writes `summary.json`, `predictions.csv`, `per_class.csv`, and `confusion_matrix.csv` to `sherpa_onnx_test_results/`.

## Real-audio test set

Version 1 has **796 scored recordings across 14 command classes**, with 56–57 examples per class. Audio is stored as mono, 16 kHz, 16-bit PCM WAV. The archive documents 28 exact repeats and keeps one nearly silent recording for review outside the scored set.

Use `status=ok` in the archive's `manifest.csv` to select the scored clips. Join predictions by `sample_id` so model comparisons use the same recordings. Labels come from the original filenames, and recording groups do not identify individual speakers. The set includes command recordings only, so it measures command recognition. Estimating false activations requires recordings without target commands.

## Baseline result

| Model | Correct | No command detected | Wrong command | Accuracy |
| --- | ---: | ---: | ---: | ---: |
| sherpa-onnx Zipformer, default keyword settings | 291 | 502 | 3 | **36.56%** |

The [benchmark results archive](./sherpa_onnx_test_results.zip) contains the per-recording predictions, per-class metrics, confusion matrix, and run configuration.
