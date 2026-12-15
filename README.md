# Tuberculosis Screening on Chest X-rays (DenseNet-121)

A PyTorch pipeline that fine-tunes an ImageNet-pretrained DenseNet-121 to screen for tuberculosis (TB) on chest X-rays. The model outputs a 0 to 1 suspicion score for each image.

> **Disclaimer:** This is a research and educational project. It is not a medical device and must not be used for clinical diagnosis.

## Results

Evaluated on a held-out test set (20% of the combined data, 160 images) at a 0.5 decision threshold:

| Metric   | Score  |
|----------|--------|
| Accuracy | 0.8812 |
| AUC      | 0.9581 |

## Datasets

Two public chest X-ray collections are combined (800 images in total):

| Dataset    | Images |
|------------|--------|
| Montgomery | 138    |
| Shenzhen   | 662    |

Both are published by the U.S. National Library of Medicine. Download them separately and keep the original `CXR_png` folders. Labels are read from the filename suffix (`_0.png` = normal, `_1.png` = TB).

## Project structure

```
.
├── generate_annotation.py   # builds train/val/test CSVs
├── common.py                # dataset, transforms, model, metrics
├── train.py                 # training script (see note below)
├── predict.py               # test-set inference and evaluation
└── annotations/             # generated CSVs
```

## Method

**Data split.** `generate_annotation.py` makes a 60/20/20 train/validation/test split, stratified by source dataset and label so every split contains both datasets and both classes. The random seed is fixed (`42`) for reproducibility.

**Preprocessing.** Each image is converted to grayscale, contrast-stretched with autocontrast (1% cutoff), resized to 224×224, replicated to 3 channels, and normalized with ImageNet statistics.

**Augmentation (training only).**
- Random affine: rotation up to ±10°, translation up to 5%, scaling 0.9 to 1.1
- Brightness and contrast jitter (±20%)
- No horizontal flips, to keep the anatomy consistent (the heart stays on the correct side)

**Model.** DenseNet-121 with ImageNet weights and the classifier replaced by a single linear output. A sigmoid turns the logit into a TB suspicion score. If the pretrained weights cannot be downloaded, the code falls back to random initialization and prints a warning.

**Metrics.** Accuracy and ROC-AUC.

## Installation

```bash
pip install torch torchvision pandas numpy pillow scikit-learn
```

## Usage

### 1. Generate annotations

```bash
python generate_annotation.py \
    --montgomery /path/to/montgomery \
    --shenzhen /path/to/shenzhen \
    --out_dir annotations
```

This writes `train.csv`, `val.csv`, `test.csv`, and `all_annotations.csv` (with a `split` column) to `annotations/`.

### 2. Train

```bash
python train.py
```

Training uses a class-weighted loss and keeps the checkpoint with the best validation AUC, saved as `tb_densenet121.pt`.

### 3. Evaluate on the test set

```bash
python predict.py \
    --ann_dir annotations \
    --model tb_densenet121.pt \
    --threshold 0.5 \
    --out test_predictions.csv
```

**Outputs**
- `test_predictions.csv`: the test annotations plus `tb_score` (0 to 1) and `predicted_label`
- `test_metrics.json`: accuracy and AUC

Example console output:

```
[test] accuracy 0.8812  AUC 0.9581
Predictions saved to test_predictions.csv
```

## Limitations

- Small dataset (800 images) from two sources, so results may not generalize to other scanners, populations, or clinical settings.
- Reported metrics come from a single split with a fixed seed. No cross-validation or external validation was performed.
- Accuracy depends on the decision threshold (0.5 by default). A screening use case would likely call for tuning it toward higher sensitivity.

## Acknowledgments

- Montgomery County and Shenzhen chest X-ray datasets, U.S. National Library of Medicine. 
- DenseNet-121 architecture and ImageNet weights via [torchvision](https://pytorch.org/vision/).

