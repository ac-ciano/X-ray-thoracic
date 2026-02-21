# Thoracic X-Ray Multi-Label Classification

**Kaggle Competition:** [Grand X-Ray Slam: Division A](https://www.kaggle.com/competitions/grand-xray-slam-division-a)
**Final Score:** 0.9279 Mean AUC (held-out test set)

An ensemble approach to detecting 14 thoracic conditions from thoracic X-rays, combining DenseNet-121, EfficientNet-B4, EfficientNet-B6, and Swin Transformer Tiny with AUC-weighted averaging.

## Problem Description

The task is **multi-label classification** of thoracic radiographs into 14 thoracic conditions:

| Condition | Condition | Condition |
|---|---|---|
| Atelectasis | Enlarged Cardiomediastinum | Pleural Effusion |
| Cardiomegaly | Fracture | Pleural Other |
| Consolidation | Lung Lesion | Pneumonia |
| Edema | Lung Opacity | Pneumothorax |
|  | No Finding | Support Devices |

Each image may exhibit **zero, one, or multiple** conditions simultaneously. Submissions are evaluated on the **mean Area Under the ROC Curve (AUC)** across all 14 conditions.

The dataset contains both **frontal (PA/AP)** and **lateral** view thoracic radiographs:

<p align="center">
  <img src="media/frontal_view.jpg" width="300" alt="Frontal thoracic X-ray"/>
  &nbsp;&nbsp;&nbsp;
  <img src="media/lateral_view.jpg" width="300" alt="Lateral thoracic X-ray"/>
</p>
<p align="center"><em>Left: Frontal view &nbsp;|&nbsp; Right: Lateral view</em></p>

## Approach

### Preprocessing

- **Grayscale conversion** — all images loaded as single-channel
- **CLAHE** (Contrast Limited Adaptive Histogram Equalization) — enhances local contrast in X-ray images, improving visibility of subtle pathological features
- **Resizing** — model-specific input dimensions (224 to 528 px)

### Data Augmentation

- Random horizontal flip
- Random rotation (±10°)
- Random brightness and contrast perturbation
- **MixUp** (p=0.15, α=0.1) — convex combination of pairs of images and their labels
- **CutMix** (p=0.15, α=0.1) — rectangular patch replacement between image pairs

### Training Strategy

- **Patient-level stratified splitting** — 90/10 train/val split ensuring no patient leakage between splits, stratified by view position and disease burden category
- **Class-weighted BCE loss** — `BCEWithLogitsLoss` with `pos_weight` set to the negative-to-positive ratio per class to handle label imbalance
- **Mixed precision training** (AMP) for faster iteration
- **AdamW** optimizer (lr=1e-4, weight decay=1e-5)
- **ReduceLROnPlateau** scheduler monitoring validation AUC
- **Early stopping** (patience=10) on validation AUC
- **Step-based validation** every 500 training steps

### Final Ensemble

Four models trained on the full training set (90/10 split, no held-out test):

| Model | Input Size | Val AUC |
|---|---|---|
| DenseNet-121 | 384×384 | 0.9178 |
| EfficientNet-B4 | 384×384 | 0.9200 |
| EfficientNet-B6 | 528×528 | 0.9195 |
| Swin Transformer Tiny | 224×224 | 0.9122 |

Predictions are combined via **per-class AUC-weighted averaging**: each model's prediction for each condition is weighted by that model's validation AUC on that condition, then averaged across models. This allows stronger models to contribute more for conditions they classify well.

**Ensemble validation AUC: ~0.9215** | **Test AUC (Kaggle): 0.9279**

### Per-Class AUC (Final Ensemble, Validation Set)

| Condition | DenseNet-121 | EfficientNet-B4 | EfficientNet-B6 | Swin Tiny |
|---|---|---|---|---|
| Atelectasis | 0.9066 | 0.9073 | 0.9060 | 0.9027 |
| Cardiomegaly | 0.9409 | 0.9416 | 0.9407 | 0.9374 |
| Consolidation | 0.9348 | 0.9371 | 0.9364 | 0.9343 |
| Edema | 0.9347 | 0.9373 | 0.9357 | 0.9298 |
| Enlarged Cardiomediastinum | 0.9731 | 0.9736 | 0.9739 | 0.9708 |
| Fracture | 0.9323 | 0.9379 | 0.9368 | 0.9313 |
| Lung Lesion | 0.8353 | 0.8401 | 0.8407 | 0.8168 |
| Lung Opacity | 0.9088 | 0.9089 | 0.9092 | 0.9080 |
| No Finding | 0.9114 | 0.9134 | 0.9150 | 0.9061 |
| Pleural Effusion | 0.9183 | 0.9198 | 0.9176 | 0.9148 |
| Pleural Other | 0.8939 | 0.9023 | 0.8999 | 0.8954 |
| Pneumonia | 0.8954 | 0.8988 | 0.8989 | 0.8922 |
| Pneumothorax | 0.8935 | 0.8909 | 0.8917 | 0.8686 |
| Support Devices | 0.9696 | 0.9710 | 0.9713 | 0.9630 |

## Experiments & Design Decisions

The development process followed an iterative experimentation approach. Key findings:

1. **Lateral-only models** (using only lateral view X-rays) yielded significantly lower AUC (~0.878) compared to view-agnostic training (~0.916+). The hypothesis that separating views would help was quickly abandoned.

2. **Small subset experiments** (10% of data, 80/10/10 split) were used to rapidly evaluate:
   - Different architectures (DenseNet-121, EfficientNet-B4)
   - Augmentation parameters (rotation degrees, brightness/contrast ranges)
   - Advanced techniques (focal loss, class-aware sampling, progressive resizing, multi-scale CNNs, elastic deformations)
   - Resolution impact (256 → 384 → 512 px)

   Key takeaway: standard augmentations with CLAHE and moderate MixUp/CutMix outperformed more complex approaches. Higher resolution consistently helped.

3. **First full runs** (80/10/10 split on full data) confirmed DenseNet-121 and EfficientNet-B4 as strong baselines (~0.916 AUC). A frontal/lateral view binary classifier achieved 99.99% accuracy, confirming the views are easily separable — but this information did not improve multi-label performance.

4. **Final models** were trained with a 90/10 split (maximizing training data) using four diverse architectures, then ensembled for the submission.

Detailed per-experiment results are preserved in [`experiments/`](experiments/).

## Repository Structure

```
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── media/
│   ├── frontal_view.jpg            # Example frontal (PA) thoracic X-ray
│   └── lateral_view.jpg            # Example lateral thoracic X-ray
├── src/
│   ├── __init__.py
│   ├── models.py                   # DenseNet-121, EfficientNet-B4/B6, Swin Transformer Tiny
│   ├── dataset.py                  # Dataset classes, CLAHE, transforms
│   ├── augmentations.py            # MixUp, CutMix collate functions
│   ├── utils.py                    # Metrics, early stopping, stratified splitting
│   ├── train.py                    # Configurable training script (CLI)
│   ├── evaluate.py                 # Ensemble evaluation on validation set
│   └── predict.py                  # Generate Kaggle submission CSV
├── experiments/
│   └── results/
│       ├── final_models/           # Per-class AUC & training metrics for the 4 final models
│       ├── first_runs/             # Early full-data experiments
│       ├── subset_experiments/     # Rapid prototyping on 10% subset
│       └── lateral_only/           # Lateral-view-only experiments
└── notebooks/                      # Early exploratory Jupyter notebooks
```

## Setup

```bash
# Clone
git clone https://github.com/ac-ciano/X-ray-thoracic.git
cd X-ray-thoracic

# Install dependencies
pip install -r requirements.txt
```

> **Note:** The training data is not included in this repository. Download it from the [Kaggle competition page](https://www.kaggle.com/competitions/grand-xray-slam-division-a/data) and place it in a `data/` directory.

## Usage

### Train a single model

```bash
python -m src.train \
    --model densenet121 \
    --data_csv data/train1.csv \
    --image_dir data/train1 \
    --resize 384 \
    --epochs 25 \
    --batch_size 32 \
    --val_interval 500
```

Supported models: `densenet121`, `efficientnet_b4`, `efficientnet_b6`, `swin_tiny`.

### Evaluate the ensemble on validation data

```bash
python -m src.evaluate \
    --data_csv data/train1.csv \
    --image_dir data/train1 \
    --model_dir runs/
```

### Generate a Kaggle submission

```bash
python -m src.predict \
    --test_dir data/test1 \
    --model_dir runs/ \
    --output submission.csv
```

## Author

**Alessandro Costanzo Ciano** — [alessandrociano02@gmail.com](mailto:alessandrociano02@gmail.com)

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
