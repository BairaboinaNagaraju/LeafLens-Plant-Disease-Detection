# LeafLens | Plant Disease Detection

A computer vision project that classifies a leaf image into one of 38 PlantVillage categories. A Flask app provides an upload interface, top-three predictions, confidence and Grad-CAM visualizations. It explicitly flags uncertain predictions.

## Results on held-out PlantVillage test set

| Model | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|
| CNN baseline (2 epochs) | 60.22% | 61.38% | 51.60% | 49.85% |
| MobileNetV2 transfer learning (5 epochs; best validation checkpoint) | **89.09%** | **86.83%** | **83.17%** | **83.54%** |

- Training: 36,209 images; validation: 6,409; held-out test: 10,709.
- 38 classes; physical-leaf groups checked using the published map and deterministic fallback; zero *measured* overlap after removing 978 overlapping training images.
- Best validation accuracy: 89.97% (epoch 1). Validation fluctuated after unfreezing; best checkpoint retained for final test. The 90% test target was not met.
- Trained on an NVIDIA RTX 3050 laptop GPU, Python 3.12, PyTorch with CUDA.

See [baseline metrics](reports/baseline/metrics.json), [trained metrics](reports/trained/metrics.json), [per-class report](reports/trained/classification_report.txt), [confusion matrix CSV](reports/trained/confusion_matrix.csv), and [split methodology](data/split_report.json).

![Held-out confusion matrix](reports/trained/confusion_matrix.jpg)

## Architecture

```
Leaf image -> preprocessing -> MobileNetV2 -> 38-class probabilities
                             -> Grad-CAM -> explanation overlay
Flask /analyze -> top 3 + confidence + uncertain flag + overlay
```

## Run locally

Install Python 3.11 or 3.12. Create and activate a virtual environment, then:

```bash
pip install -r requirements.txt
python app.py
```

The app expects a trained MobileNetV2 checkpoint in `models/trained` (or set `LEAF_MODEL_DIR` to your trained model directory). This public source repository does **not** distribute the pretrained-derived weight binaries, because redistribution terms for the upstream checkpoint are not clearly specified. The trained configuration is included. Reproduce the model using the steps below, or use a locally saved trained checkpoint with its config and processor. Open http://127.0.0.1:7860 only after the checkpoint is in place.

## Reproduce training

1. Download the original color data and group manifests from [PlantVillage](https://huggingface.co/datasets/mohanty/PlantVillage/tree/main), keeping these assets outside Git. Place them in a local `PlantVillage/` folder:
   - `data.zip`
   - `splits/color_train.txt` saved as `color_train.txt`
   - `splits/color_test.txt` saved as `color_test.txt`
   - `leaf_grouping/leaf-map.json` saved as `leaf-map.json`
2. Prepare the training, validation and independent test directories:

```bash
python prepare_official.py
python train_local.py --data data --model baseline --epochs 2 --batch-size 16 --out models/baseline --reports reports/baseline
python train_local.py --data data --model transfer --epochs 5 --batch-size 8 --lr 0.0003 --out models/trained --reports reports/trained
```

For GPU training, install a compatible PyTorch CUDA build. The training script selects CUDA when available. It initializes transfer learning from Google's MobileNetV2 ImageNet checkpoint; it does not train the backbone from scratch. The baseline trains from scratch. Training selects the best checkpoint on validation before evaluating the held-out test set.

## API and verification

- `GET /health`: verifies local model loading and class count.
- `POST /analyze`: multipart image field `leaf`; returns prediction, confidence, top-three labels and Grad-CAM.
- `python -m unittest discover -s tests`: application tests after installing the model.

The trained app returned HTTP 200 for both health and model inference, with 38 classes and a Grad-CAM heatmap. A held-out tomato early blight sample was incorrectly classified as Septoria leaf spot at 44.77% confidence and flagged uncertain. These are controlled dataset results, not established field performance. The app is an educational prototype, not a diagnosis or treatment recommendation.

## Tech stack

Python · PyTorch · Transformers · Flask · NumPy · scikit-learn · HTML/CSS/JavaScript

[Data and model attribution](ATTRIBUTION.md)
