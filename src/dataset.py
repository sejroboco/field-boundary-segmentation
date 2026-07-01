"""
Dataset PyTorch pour les tuiles Sentinel-2 AI4Boundaries.

Chaque échantillon est composé de :
- Une image multi-bandes (R, G, B, NIR) de taille (4, 256, 256)
- Un masque binaire de segmentation (1, 256, 256) : 1 = parcelle, 0 = fond/frontière

Les fichiers sont attendus au format GeoTIFF (images) et GeoTIFF/PNG (masques),
organisés ainsi après prétraitement (voir preprocess dans utils.py) :

data/processed/
├── images/
│   ├── tile_0001.tif
│   ├── tile_0002.tif
│   └── ...
└── masks/
    ├── tile_0001.tif
    ├── tile_0002.tif
    └── ...
"""
import os
from typing import Optional, Callable

import numpy as np
import rasterio
import torch
from torch.utils.data import Dataset


class FieldBoundaryDataset(Dataset):
    """Dataset de segmentation de parcelles agricoles (AI4Boundaries)."""

    def __init__(
        self,
        images_dir: str,
        masks_dir: str,
        file_ids: list,
        transform: Optional[Callable] = None,
    ):
        """
        Args:
            images_dir: chemin vers le dossier des images
            masks_dir: chemin vers le dossier des masques
            file_ids: liste des identifiants de tuiles à inclure (pour train/val/test split)
            transform: transformations Albumentations à appliquer (augmentation)
        """
        self.images_dir = images_dir
        self.masks_dir = masks_dir
        self.file_ids = file_ids
        self.transform = transform

    def __len__(self) -> int:
        return len(self.file_ids)

    def __getitem__(self, idx: int):
        file_id = self.file_ids[idx]

        image_path = os.path.join(self.images_dir, f"{file_id}.tif")
        mask_path = os.path.join(self.masks_dir, f"{file_id}.tif")

        # Lecture des rasters avec rasterio
        with rasterio.open(image_path) as src:
            image = src.read()  # shape: (bands, H, W)
            image = np.transpose(image, (1, 2, 0))  # -> (H, W, bands) pour Albumentations

        with rasterio.open(mask_path) as src:
            mask = src.read(1)  # shape: (H, W)
            mask = (mask > 0).astype(np.float32)  # binarisation

        # Normalisation simple des réflectances Sentinel-2 (valeurs typiques 0-10000)
        image = image.astype(np.float32) / 10000.0
        image = np.clip(image, 0, 1)

        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented["image"]
            mask = augmented["mask"]
        else:
            image = torch.from_numpy(np.transpose(image, (2, 0, 1)))
            mask = torch.from_numpy(mask)

        mask = mask.unsqueeze(0) if mask.dim() == 2 else mask  # (1, H, W)

        return image.float(), mask.float()


def get_train_transform(image_size: int = 256):
    """Transformations d'augmentation pour l'entraînement (via Albumentations)."""
    import albumentations as A
    from albumentations.pytorch import ToTensorV2

    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.RandomBrightnessContrast(p=0.3),
        ToTensorV2(),
    ])


def get_val_transform(image_size: int = 256):
    """Transformations pour validation/test (sans augmentation)."""
    import albumentations as A
    from albumentations.pytorch import ToTensorV2

    return A.Compose([
        ToTensorV2(),
    ])
