"""
Evaluate a weighted ensemble of trained models on the validation set.

Usage:
    python -m src.evaluate \
        --data_csv data/train1.csv \
        --image_dir data/train1 \
        --model_dir runs/
"""

import argparse
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .dataset import LABEL_COLS, ChestXrayDataset, get_val_transforms
from .models import INPUT_SIZES, build_model
from .utils import compute_accuracy, compute_auc, patient_stratified_split

ENSEMBLE_MODELS = {
    "densenet121":     {"resize": 384, "batch_size": 32},
    "efficientnet_b4": {"resize": 384, "batch_size": 32},
    "efficientnet_b6": {"resize": 528, "batch_size": 16},
    "swin_tiny":       {"resize": 224, "batch_size": 32},
}


def run_inference(model, loader, device):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in tqdm(loader, desc=f"Inference ({model.__class__.__name__})", leave=False):
            images = images.to(device)
            preds = torch.sigmoid(model(images)).cpu().numpy()
            all_preds.append(preds)
            all_labels.append(labels.numpy())
    return np.vstack(all_preds), np.vstack(all_labels)


def main():
    p = argparse.ArgumentParser(description="Evaluate ensemble on validation set")
    p.add_argument("--data_csv", type=str, required=True)
    p.add_argument("--image_dir", type=str, required=True)
    p.add_argument("--model_dir", type=str, required=True,
                    help="Root directory containing per-model subdirectories (e.g. runs/densenet121/model/best_model.pth)")
    p.add_argument("--val_size", type=float, default=0.1)
    p.add_argument("--num_workers", type=int, default=4)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    df = pd.read_csv(args.data_csv)
    _, val_df = patient_stratified_split(df, test_size=args.val_size)
    print(f"Validation set: {len(val_df)} images")

    individual_aucs = {}
    predictions = {}
    ground_truth = None

    for model_name, cfg in ENSEMBLE_MODELS.items():
        ckpt_path = os.path.join(args.model_dir, model_name, "model", "best_model.pth")
        if not os.path.exists(ckpt_path):
            print(f"  [SKIP] {model_name} — checkpoint not found at {ckpt_path}")
            continue

        model = build_model(model_name, num_classes=len(LABEL_COLS)).to(device)
        model.load_state_dict(torch.load(ckpt_path, map_location=device))

        tfm = get_val_transforms(resize=cfg["resize"])
        ds = ChestXrayDataset(val_df, args.image_dir, transform=tfm)
        loader = DataLoader(ds, batch_size=cfg["batch_size"], shuffle=False,
                            num_workers=args.num_workers, pin_memory=True)

        preds, labels = run_inference(model, loader, device)
        predictions[model_name] = preds
        if ground_truth is None:
            ground_truth = labels

        class_aucs, mean_auc = compute_auc(labels, preds)
        individual_aucs[model_name] = dict(zip(LABEL_COLS, class_aucs))
        print(f"  {model_name}: Mean AUC = {mean_auc:.4f}")

    if not predictions:
        print("No models found. Exiting.")
        return

    # AUC-weighted ensemble: weight each model's per-class prediction by its per-class AUC
    weight_arrays = {}
    for name, aucs_dict in individual_aucs.items():
        weight_arrays[name] = np.array([aucs_dict.get(c, 0.0) for c in LABEL_COLS])

    weighted_sum = np.zeros_like(ground_truth, dtype=np.float64)
    weight_total = np.zeros(len(LABEL_COLS), dtype=np.float64)
    for name, preds in predictions.items():
        w = weight_arrays[name]
        weighted_sum += preds * w
        weight_total += w
    ensemble_preds = weighted_sum / weight_total

    acc = compute_accuracy(ground_truth, ensemble_preds)
    class_aucs, mean_auc = compute_auc(ground_truth, ensemble_preds)
    print(f"\nEnsemble — Mean AUC: {mean_auc:.4f}  Accuracy: {acc:.4f}")
    for label, auc in sorted(zip(LABEL_COLS, class_aucs), key=lambda x: -x[1]):
        print(f"  {label}: {auc:.4f}")


if __name__ == "__main__":
    main()
