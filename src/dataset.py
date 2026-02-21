import os

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

LABEL_COLS = [
    "Atelectasis", "Cardiomegaly", "Consolidation", "Edema",
    "Enlarged Cardiomediastinum", "Fracture", "Lung Lesion",
    "Lung Opacity", "No Finding", "Pleural Effusion", "Pleural Other",
    "Pneumonia", "Pneumothorax", "Support Devices",
]


class CLAHETransform:
    """Contrast Limited Adaptive Histogram Equalization for grayscale images."""

    def __init__(self, clip_limit=2.0, tile_grid_size=(8, 8)):
        self.clip_limit = clip_limit
        self.tile_grid_size = tile_grid_size

    def __call__(self, img):
        img_np = np.array(img)
        clahe = cv2.createCLAHE(
            clipLimit=self.clip_limit, tileGridSize=self.tile_grid_size
        )
        enhanced = clahe.apply(img_np)
        return Image.fromarray(enhanced)


class BrightnessContrastAdjust:
    """Random brightness and contrast perturbation for X-ray images."""

    def __init__(self, brightness_range=(0.9, 1.1), contrast_range=(0.9, 1.1)):
        self.brightness_range = brightness_range
        self.contrast_range = contrast_range

    def __call__(self, img):
        img_np = np.array(img).astype(np.float32)
        brightness = np.random.uniform(*self.brightness_range)
        contrast = np.random.uniform(*self.contrast_range)
        img_np = img_np * brightness
        mean = np.mean(img_np)
        img_np = (img_np - mean) * contrast + mean
        img_np = np.clip(img_np, 0, 255).astype(np.uint8)
        return Image.fromarray(img_np)


def get_train_transforms(
    resize=384,
    brightness_range=(0.9, 1.1),
    contrast_range=(0.9, 1.1),
    rotation_degrees=10,
):
    return transforms.Compose([
        transforms.Resize((resize, resize)),
        CLAHETransform(clip_limit=2.0, tile_grid_size=(8, 8)),
        BrightnessContrastAdjust(
            brightness_range=brightness_range, contrast_range=contrast_range
        ),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(rotation_degrees),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),
    ])


def get_val_transforms(resize=384):
    return transforms.Compose([
        transforms.Resize((resize, resize)),
        CLAHETransform(clip_limit=2.0, tile_grid_size=(8, 8)),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),
    ])


class ChestXrayDataset(Dataset):
    """Multi-label chest X-ray dataset with soft/hard labels."""

    def __init__(self, df, img_dir, transform=None):
        self.df = df
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.img_dir, row["Image_name"])
        image = Image.open(img_path).convert("L")
        labels = row[LABEL_COLS].values.astype(float)
        labels = torch.tensor(labels, dtype=torch.float32)
        if self.transform:
            image = self.transform(image)
        return image, labels


class TestChestXrayDataset(Dataset):
    """Test-time dataset (no labels, returns filenames)."""

    def __init__(self, image_files, img_dir, transform=None):
        self.image_files = image_files
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_name = self.image_files[idx]
        img_path = os.path.join(self.img_dir, img_name)
        image = Image.open(img_path).convert("L")
        if self.transform:
            image = self.transform(image)
        return image, img_name
