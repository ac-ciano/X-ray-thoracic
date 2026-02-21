"""
Configurable training script for chest X-ray multi-label classification.

Usage examples:
    # Train DenseNet-121 with default settings
    python -m src.train --model densenet121 --data_csv data/train1.csv --image_dir data/train1

    # Train EfficientNet-B6 at 528x528 on 90/10 split
    python -m src.train --model efficientnet_b6 --resize 528 --val_size 0.1 \
        --data_csv data/train1.csv --image_dir data/train1

    # Resume training from a checkpoint
    python -m src.train --model densenet121 --resume --output_dir runs/densenet121 \
        --data_csv data/train1.csv --image_dir data/train1
"""

import argparse
import os
import time
from functools import partial

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from tqdm import tqdm

from .augmentations import make_collate_fn
from .dataset import LABEL_COLS, ChestXrayDataset, get_train_transforms, get_val_transforms
from .models import build_model
from .utils import (
    EarlyStopping,
    compute_accuracy,
    compute_auc,
    compute_pos_weights,
    patient_stratified_split,
)


def parse_args():
    p = argparse.ArgumentParser(description="Train a chest X-ray classifier")
    p.add_argument("--model", type=str, default="densenet121",
                    choices=["densenet121", "efficientnet_b4", "efficientnet_b6", "swin_tiny"])
    p.add_argument("--data_csv", type=str, required=True, help="Path to training CSV")
    p.add_argument("--image_dir", type=str, required=True, help="Path to image directory")
    p.add_argument("--output_dir", type=str, default=None, help="Output directory (auto-generated if omitted)")
    p.add_argument("--resize", type=int, default=None, help="Image size (default: model-specific)")
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--val_size", type=float, default=0.1, help="Validation fraction")
    p.add_argument("--val_interval", type=int, default=500, help="Validate every N steps (0 = per-epoch)")
    p.add_argument("--patience", type=int, default=10, help="Early stopping patience")
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--mixup_prob", type=float, default=0.15)
    p.add_argument("--cutmix_prob", type=float, default=0.15)
    p.add_argument("--mixup_alpha", type=float, default=0.1)
    p.add_argument("--brightness_range", type=float, nargs=2, default=[0.9, 1.1])
    p.add_argument("--contrast_range", type=float, nargs=2, default=[0.9, 1.1])
    p.add_argument("--rotation", type=int, default=10)
    p.add_argument("--resume", action="store_true", help="Resume training from checkpoint")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def validate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_labels, all_preds = [], []
    with torch.no_grad():
        for images, labels in tqdm(loader, desc="Validation", leave=False):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            running_loss += loss.item() * images.size(0)
            all_labels.append(labels.cpu().numpy())
            all_preds.append(torch.sigmoid(outputs).cpu().numpy())
    all_labels = np.vstack(all_labels)
    all_preds = np.vstack(all_preds)
    class_aucs, mean_auc = compute_auc(all_labels, all_preds)
    accuracy = compute_accuracy(all_labels, all_preds)
    return running_loss / len(loader.dataset), mean_auc, class_aucs, accuracy


def main():
    args = parse_args()
    from .models import INPUT_SIZES

    resize = args.resize or INPUT_SIZES.get(args.model, 384)

    if args.output_dir is None:
        args.output_dir = os.path.join("runs", args.model)
    model_dir = os.path.join(args.output_dir, "model")
    metrics_dir = os.path.join(args.output_dir, "metrics")
    for d in [model_dir, metrics_dir]:
        os.makedirs(d, exist_ok=True)

    best_model_path = os.path.join(model_dir, "best_model.pth")
    resume_ckpt_path = os.path.join(model_dir, "resume_checkpoint.pth")

    # ---- Data ----
    df = pd.read_csv(args.data_csv)
    print(f"Loaded {len(df)} samples from {args.data_csv}")

    train_df, val_df = patient_stratified_split(df, test_size=args.val_size, random_state=args.seed)
    print(f"Train: {len(train_df)} | Val: {len(val_df)}")

    pos_weights = compute_pos_weights(train_df)

    train_tfm = get_train_transforms(
        resize=resize,
        brightness_range=tuple(args.brightness_range),
        contrast_range=tuple(args.contrast_range),
        rotation_degrees=args.rotation,
    )
    val_tfm = get_val_transforms(resize=resize)

    train_ds = ChestXrayDataset(train_df, args.image_dir, transform=train_tfm)
    val_ds = ChestXrayDataset(val_df, args.image_dir, transform=val_tfm)

    collate_fn = make_collate_fn(args.mixup_prob, args.cutmix_prob, args.mixup_alpha)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True, collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
    )

    # ---- Model ----
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(args.model, num_classes=len(LABEL_COLS)).to(device)
    pos_weights = pos_weights.to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weights)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.1, patience=args.patience)
    scaler = GradScaler()

    # ---- Resume logic ----
    start_epoch, global_step, best_auc = 0, 0, 0.0
    metrics_data = {"epoch": [], "step": [], "train_loss": [], "val_loss": [], "val_auc": [], "val_accuracy": []}
    metrics_csv = os.path.join(metrics_dir, "training_metrics.csv")

    if args.resume and os.path.exists(resume_ckpt_path):
        ckpt = torch.load(resume_ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch = ckpt["epoch"]
        global_step = ckpt["global_step"]
        best_auc = ckpt["best_auc"]
        if os.path.exists(metrics_csv):
            metrics_data = pd.read_csv(metrics_csv).to_dict("list")
        print(f"Resumed from epoch {start_epoch + 1}, step {global_step}, best AUC {best_auc:.4f}")
    else:
        print("Starting fresh training")

    early_stopping = EarlyStopping(patience=args.patience, path=best_model_path)
    if best_auc > 0:
        early_stopping.best_score = best_auc
        early_stopping.val_auc_max = best_auc

    # ---- Training loop ----
    val_interval = args.val_interval
    use_step_validation = val_interval > 0

    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        model.train()
        running_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{args.epochs}")

        for i, (images, labels) in enumerate(pbar):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            with torch.amp.autocast(device.type):
                outputs = model(images)
                loss = criterion(outputs, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += loss.item()
            global_step += 1

            if (i + 1) % 100 == 0:
                pbar.set_postfix(train_loss=f"{running_loss / (i + 1):.4f}")

            if use_step_validation and global_step % val_interval == 0:
                avg_train = running_loss / (i + 1)
                val_loss, val_auc, class_aucs, val_acc = validate(model, val_loader, criterion, device)
                scheduler.step(val_auc)
                early_stopping(val_auc, model)
                metrics_data["epoch"].append(epoch + 1)
                metrics_data["step"].append(global_step)
                metrics_data["train_loss"].append(avg_train)
                metrics_data["val_loss"].append(val_loss)
                metrics_data["val_auc"].append(val_auc)
                metrics_data["val_accuracy"].append(val_acc)
                pd.DataFrame(metrics_data).to_csv(metrics_csv, index=False)

                torch.save({
                    "epoch": epoch, "global_step": global_step,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "scaler_state_dict": scaler.state_dict(),
                    "best_auc": early_stopping.val_auc_max,
                }, resume_ckpt_path)

                print(f"  Step {global_step} | Val Loss {val_loss:.4f} | Val AUC {val_auc:.4f} | Val Acc {val_acc:.4f}")
                model.train()
                if early_stopping.early_stop:
                    break

        if not use_step_validation:
            avg_train = running_loss / len(train_loader)
            val_loss, val_auc, class_aucs, val_acc = validate(model, val_loader, criterion, device)
            scheduler.step(val_auc)
            early_stopping(val_auc, model)
            metrics_data["epoch"].append(epoch + 1)
            metrics_data["step"].append(global_step)
            metrics_data["train_loss"].append(avg_train)
            metrics_data["val_loss"].append(val_loss)
            metrics_data["val_auc"].append(val_auc)
            metrics_data["val_accuracy"].append(val_acc)
            pd.DataFrame(metrics_data).to_csv(metrics_csv, index=False)
            print(f"Epoch {epoch + 1} | Train Loss {avg_train:.4f} | Val AUC {val_auc:.4f} | {time.time() - t0:.0f}s")

        if early_stopping.early_stop:
            print("Early stopping triggered.")
            break

    # ---- Final evaluation ----
    model.load_state_dict(torch.load(best_model_path, map_location=device))
    val_loss, val_auc, class_aucs, val_acc = validate(model, val_loader, criterion, device)
    print(f"\nBest model — Val AUC: {val_auc:.4f}  Accuracy: {val_acc:.4f}")

    results = []
    for label, auc in sorted(zip(LABEL_COLS, class_aucs), key=lambda x: -x[1]):
        print(f"  {label}: {auc:.4f}")
        results.append({"label": label, "auc": auc})
    pd.DataFrame(results).to_csv(os.path.join(metrics_dir, "class_auc_results.csv"), index=False)

    with open(os.path.join(args.output_dir, "training_summary.txt"), "w") as f:
        f.write(f"Model: {args.model}\n")
        f.write(f"Training completed: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Epochs: {args.epochs}\n")
        f.write(f"Best validation AUC: {early_stopping.val_auc_max:.4f}\n")
        f.write(f"Final validation AUC: {val_auc:.4f}\n")

    print(f"Artifacts saved to {args.output_dir}")


if __name__ == "__main__":
    main()
