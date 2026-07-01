"""
Script d'évaluation du modèle entraîné : calcul des métriques sur le test set
et visualisation qualitative des prédictions.

Usage:
    python src/evaluate.py --checkpoint models/best_model.pt --config config.yaml
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from dataset import FieldBoundaryDataset, get_val_transform
from model import UNet, get_pretrained_unet
from train import get_file_ids, split_dataset
from utils import iou_score, dice_score


def load_config(config_path: str) -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def load_model(config: dict, checkpoint_path: str, device):
    if config["model"]["architecture"] == "unet":
        model = UNet(
            in_channels=config["model"]["in_channels"],
            num_classes=config["model"]["num_classes"],
        )
    else:
        model = get_pretrained_unet(
            in_channels=config["model"]["in_channels"],
            num_classes=config["model"]["num_classes"],
        )

    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.to(device)
    model.eval()
    return model


@torch.no_grad()
def evaluate_test_set(model, loader, device):
    total_iou, total_dice = 0.0, 0.0
    for images, masks in loader:
        images, masks = images.to(device), masks.to(device)
        preds = model(images)
        total_iou += iou_score(preds, masks)
        total_dice += dice_score(preds, masks)

    n = len(loader)
    return total_iou / n, total_dice / n


def visualize_predictions(model, dataset, device, num_samples: int = 4, save_path: str = "predictions.png"):
    """Affiche image / masque réel / prédiction côte à côte pour quelques échantillons."""
    fig, axes = plt.subplots(num_samples, 3, figsize=(12, 4 * num_samples))

    for i in range(num_samples):
        image, mask = dataset[i]
        with torch.no_grad():
            pred = torch.sigmoid(model(image.unsqueeze(0).to(device)))
            pred = (pred > 0.5).float().cpu().squeeze().numpy()

        image_rgb = image[:3].permute(1, 2, 0).numpy()  # RGB pour visualisation
        mask_np = mask.squeeze().numpy()

        axes[i, 0].imshow(np.clip(image_rgb, 0, 1))
        axes[i, 0].set_title("Image (RGB)")
        axes[i, 1].imshow(mask_np, cmap="gray")
        axes[i, 1].set_title("Masque réel")
        axes[i, 2].imshow(pred, cmap="gray")
        axes[i, 2].set_title("Prédiction")

        for ax in axes[i]:
            ax.axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"Visualisation sauvegardée : {save_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--config", type=str, default="config.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    device = torch.device(
        config["training"]["device"] if torch.cuda.is_available() else "cpu"
    )

    images_dir = os.path.join(config["data"]["processed_dir"], "images")
    masks_dir = os.path.join(config["data"]["processed_dir"], "masks")
    file_ids = get_file_ids(images_dir)
    splits = split_dataset(
        file_ids, config["data"]["train_split"], config["data"]["val_split"],
        config["training"]["seed"],
    )

    test_dataset = FieldBoundaryDataset(
        images_dir, masks_dir, splits["test"],
        transform=get_val_transform(config["data"]["image_size"]),
    )
    test_loader = DataLoader(test_dataset, batch_size=config["training"]["batch_size"], shuffle=False)

    model = load_model(config, args.checkpoint, device)

    test_iou, test_dice = evaluate_test_set(model, test_loader, device)
    print(f"\n📊 Résultats sur le test set :")
    print(f"IoU  : {test_iou:.4f}")
    print(f"Dice : {test_dice:.4f}")

    visualize_predictions(model, test_dataset, device)


if __name__ == "__main__":
    main()
