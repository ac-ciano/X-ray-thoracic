import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from .dataset import LABEL_COLS


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_auc(all_labels, all_predictions):
    """Per-class AUC and mean AUC, skipping degenerate classes."""
    aucs = []
    for i in range(all_labels.shape[1]):
        if len(np.unique(all_labels[:, i])) > 1:
            aucs.append(roc_auc_score(all_labels[:, i], all_predictions[:, i]))
    return aucs, (np.mean(aucs) if aucs else 0.0)


def compute_accuracy(all_labels, all_predictions, threshold=0.5):
    """Element-wise accuracy across all labels."""
    binary_preds = (all_predictions >= threshold).astype(np.float32)
    return np.mean((binary_preds == all_labels).astype(np.float32))


# ---------------------------------------------------------------------------
# Stratified patient-level splitting
# ---------------------------------------------------------------------------

def _get_stratification_label(row, label_cols):
    if row["No Finding"] == 1:
        return "no_finding_" + row["ViewPosition"]
    num_conditions = sum(row[l] for l in label_cols if l != "No Finding")
    if num_conditions == 0:
        category = "zero"
    elif num_conditions == 1:
        category = "single"
    elif num_conditions == 2:
        category = "double"
    else:
        category = "multiple"
    return f"{category}_{row['ViewPosition']}"


def patient_stratified_split(df, test_size=0.1, random_state=42):
    """Split a DataFrame into train/val sets at the patient level with stratification.

    Returns:
        (train_df, val_df)
    """
    label_cols = LABEL_COLS
    df = df.copy()
    df["strat_target"] = df.apply(
        lambda r: _get_stratification_label(r, label_cols), axis=1
    )

    patient_strat = (
        df.groupby("Patient_ID")["strat_target"]
        .agg(lambda x: pd.Series.mode(x)[0] if not pd.Series.mode(x).empty else "unknown")
        .to_dict()
    )
    patient_df = df[["Patient_ID"]].drop_duplicates()
    patient_df["strat_target"] = patient_df["Patient_ID"].map(patient_strat)

    strat_counts = patient_df["strat_target"].value_counts()
    rare = strat_counts[strat_counts < 2].index.tolist()
    for cat in rare:
        pids = patient_df.loc[patient_df["strat_target"] == cat, "Patient_ID"].tolist()
        for pid in pids:
            vp = df.loc[df["Patient_ID"] == pid, "ViewPosition"].mode()[0]
            patient_strat[pid] = f"other_{vp}"
    patient_df["strat_target"] = patient_df["Patient_ID"].map(patient_strat)

    train_pids, val_pids = train_test_split(
        patient_df["Patient_ID"].unique(),
        test_size=test_size,
        random_state=random_state,
        stratify=patient_df["strat_target"],
    )

    train_df = df[df["Patient_ID"].isin(train_pids)].drop(columns=["strat_target"]).reset_index(drop=True)
    val_df = df[df["Patient_ID"].isin(val_pids)].drop(columns=["strat_target"]).reset_index(drop=True)
    return train_df, val_df


# ---------------------------------------------------------------------------
# Early stopping
# ---------------------------------------------------------------------------

class EarlyStopping:
    """Stop training when validation AUC stops improving."""

    def __init__(self, patience=10, delta=0.0, path="best_model.pth", verbose=True):
        self.patience = patience
        self.delta = delta
        self.path = path
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_auc_max = 0.0

    def __call__(self, val_auc, model):
        if self.best_score is None or val_auc > self.best_score + self.delta:
            if self.verbose:
                print(
                    f"Validation AUC improved ({self.val_auc_max:.6f} -> {val_auc:.6f}). Saving model..."
                )
            self.best_score = val_auc
            self.val_auc_max = val_auc
            torch.save(model.state_dict(), self.path)
            self.counter = 0
        else:
            self.counter += 1
            if self.verbose:
                print(f"EarlyStopping counter: {self.counter}/{self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True


# ---------------------------------------------------------------------------
# Positive-class weighting for BCEWithLogitsLoss
# ---------------------------------------------------------------------------

def compute_pos_weights(df, label_cols=None):
    """Return a tensor of neg/pos ratios for each label column."""
    if label_cols is None:
        label_cols = LABEL_COLS
    pos_counts = df[label_cols].sum()
    neg_counts = len(df) - pos_counts
    weights = neg_counts / pos_counts
    return torch.tensor(weights.values, dtype=torch.float32)
