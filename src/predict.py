"""
Generate ensemble predictions on the test set and produce a Kaggle submission CSV.

Usage:
    python -m src.predict \
        --test_dir data/test1 \
        --model_dir runs/ \
        --output submission.csv
"""

import argparse
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .dataset import LABEL_COLS, TestChestXrayDataset, get_val_transforms
from .models import build_model

ENSEMBLE_MODELS = {
    "densenet121":     {"resize": 384, "batch_size": 32},
    "efficientnet_b4": {"resize": 384, "batch_size": 32},
    "efficientnet_b6": {"resize": 528, "batch_size": 16},
    "swin_tiny":       {"resize": 224, "batch_size": 32},
}

# Per-class AUC weights from validation (used for weighted averaging)
AUC_WEIGHTS = {
    "densenet121": [
        0.9066, 0.9409, 0.9348, 0.9347, 0.9731, 0.9323, 0.8353,
        0.9088, 0.9114, 0.9183, 0.8939, 0.8954, 0.8935, 0.9696,
    ],
    "efficientnet_b4": [
        0.9073, 0.9416, 0.9371, 0.9373, 0.9736, 0.9379, 0.8401,
        0.9089, 0.9134, 0.9198, 0.9023, 0.8988, 0.8909, 0.9710,
    ],
    "efficientnet_b6": [
        0.9060, 0.9407, 0.9364, 0.9357, 0.9739, 0.9368, 0.8407,
        0.9092, 0.9150, 0.9176, 0.8999, 0.8989, 0.8917, 0.9713,
    ],
    "swin_tiny": [
        0.9027, 0.9374, 0.9343, 0.9298, 0.9708, 0.9313, 0.8168,
        0.9080, 0.9061, 0.9148, 0.8954, 0.8922, 0.8686, 0.9630,
    ],
}


def run_test_inference(model, loader, device):
    model.eval()
    all_preds, all_names = [], []
    with torch.no_grad():
        for images, names in tqdm(loader, desc=f"Predicting ({model.__class__.__name__})", leave=False):
            images = images.to(device)
            preds = torch.sigmoid(model(images)).cpu().numpy()
            all_preds.append(preds)
            all_names.extend(names)
    return np.vstack(all_preds), all_names


def main():
    p = argparse.ArgumentParser(description="Generate ensemble submission")
    p.add_argument("--test_dir", type=str, required=True, help="Directory with test images")
    p.add_argument("--model_dir", type=str, required=True, help="Root runs/ directory")
    p.add_argument("--output", type=str, default="submission.csv")
    p.add_argument("--num_workers", type=int, default=4)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    test_files = sorted(
        f for f in os.listdir(args.test_dir)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    )
    print(f"Found {len(test_files)} test images")

    all_predictions = {}
    filenames = None

    for model_name, cfg in ENSEMBLE_MODELS.items():
        ckpt = os.path.join(args.model_dir, model_name, "model", "best_model.pth")
        if not os.path.exists(ckpt):
            print(f"  [SKIP] {model_name}")
            continue

        model = build_model(model_name, num_classes=len(LABEL_COLS)).to(device)
        model.load_state_dict(torch.load(ckpt, map_location=device))

        tfm = get_val_transforms(resize=cfg["resize"])
        ds = TestChestXrayDataset(test_files, args.test_dir, transform=tfm)
        loader = DataLoader(ds, batch_size=cfg["batch_size"], shuffle=False,
                            num_workers=args.num_workers, pin_memory=True)

        preds, names = run_test_inference(model, loader, device)
        all_predictions[model_name] = preds
        if filenames is None:
            filenames = names
        print(f"  {model_name}: done ({preds.shape})")

    if not all_predictions:
        print("No model checkpoints found. Exiting.")
        return

    # Weighted ensemble
    weighted_sum = np.zeros((len(test_files), len(LABEL_COLS)), dtype=np.float64)
    weight_total = np.zeros(len(LABEL_COLS), dtype=np.float64)
    for name, preds in all_predictions.items():
        w = np.array(AUC_WEIGHTS.get(name, [1.0] * len(LABEL_COLS)))
        weighted_sum += preds * w
        weight_total += w
    ensemble = weighted_sum / weight_total

    submission = pd.DataFrame({"Image_name": filenames})
    for i, label in enumerate(LABEL_COLS):
        submission[label] = ensemble[:, i]
    submission.to_csv(args.output, index=False)
    print(f"\nSubmission saved to {args.output} ({len(submission)} rows)")


if __name__ == "__main__":
    main()
