import random

import numpy as np
import torch


def mixup_cutmix_collate_fn(batch, mixup_prob=0.15, cutmix_prob=0.15, mixup_alpha=0.1):
    """Collate function that stochastically applies MixUp or CutMix to a batch.

    Args:
        batch: List of (image, label) tuples from the DataLoader.
        mixup_prob: Probability of applying MixUp.
        cutmix_prob: Probability of applying CutMix.
        mixup_alpha: Alpha parameter for the Beta distribution.

    Returns:
        Tuple of (images, labels), potentially augmented.
    """
    images, labels = zip(*batch)
    images = torch.stack(images)
    labels = torch.stack(labels)
    batch_size = len(images)

    rand_val = random.random()

    if rand_val < mixup_prob:
        indices = torch.randperm(batch_size)
        lam = np.random.beta(mixup_alpha, mixup_alpha)
        images = lam * images + (1 - lam) * images[indices]
        labels = lam * labels + (1 - lam) * labels[indices]
        return images, labels

    if rand_val < mixup_prob + cutmix_prob:
        indices = torch.randperm(batch_size)
        lam = np.random.beta(mixup_alpha, mixup_alpha)
        mixed_images = images.clone()
        mixed_labels = labels.clone()

        for i in range(batch_size):
            if random.random() > 0.5:
                continue
            H, W = images[i].shape[1:]
            cut_ratio = np.sqrt(1.0 - lam)
            cut_h, cut_w = int(H * cut_ratio), int(W * cut_ratio)
            cx, cy = random.randint(0, W), random.randint(0, H)
            x1, y1 = max(0, cx - cut_w // 2), max(0, cy - cut_h // 2)
            x2, y2 = min(W, cx + cut_w // 2), min(H, cy + cut_h // 2)
            mixed_images[i, :, y1:y2, x1:x2] = images[indices[i], :, y1:y2, x1:x2]
            area_ratio = (y2 - y1) * (x2 - x1) / (H * W)
            mixed_labels[i] = (1 - area_ratio) * labels[i] + area_ratio * labels[indices[i]]

        return mixed_images, mixed_labels

    return images, labels


def make_collate_fn(mixup_prob=0.15, cutmix_prob=0.15, mixup_alpha=0.1):
    """Return a collate function with the given augmentation parameters."""

    def collate_fn(batch):
        return mixup_cutmix_collate_fn(
            batch, mixup_prob=mixup_prob, cutmix_prob=cutmix_prob, mixup_alpha=mixup_alpha
        )

    return collate_fn
