"""
Script d'entraînement du modèle de segmentation de parcelles agricoles.

Usage:
    python src/train.py --config config.yaml

À exécuter idéalement sur Colab (GPU) une fois le repo cloné :
    !git clone <ton-repo-url>
    %cd field-boundary-segmentation
    !pip install -r requirements.txt
    !python src/train.py --config config.yaml
"""
import argparse
import os

import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import FieldBoundaryDataset, get_train_transform, get_val_transform
from model import UNet, get_pretrained_unet
from utils import set_seed, get_loss_function, iou_score, dice_score


def load_config(config_path: str) -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def get_file_ids(images_dir: str) -> list:
    """Liste les identifiants de tuiles disponibles à partir des fichiers image."""
    files = [f for f in os.listdir(images_dir) if f.endswith(".tif")]
    return sorted([f.replace(".tif", "") for f in files])


def split_dataset(file_ids: list, train_split: float, val_split: float, seed: int = 42):
    import random
    rng = random.Random(seed)
    shuffled = file_ids.copy()
    rng.shuffle(shuffled)

    n = len(shuffled)
    n_train = int(n * train_split)
    n_val = int(n * val_split)

    return {
        "train": shuffled[:n_train],
        "val": shuffled[n_train:n_train + n_val],
        "test": shuffled[n_train + n_val:],
    }


def train_one_epoch(model, loader, optimizer, loss_fn, device):
    model.train()
    total_loss = 0.0

    for images, masks in tqdm(loader, desc="Training"):
        images, masks = images.to(device), masks.to(device)

        optimizer.zero_grad()
        preds = model(images)
        loss = loss_fn(preds, masks)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)


@torch.no_grad()
def validate(model, loader, loss_fn, device):
    model.eval()
    total_loss, total_iou, total_dice = 0.0, 0.0, 0.0

    for images, masks in tqdm(loader, desc="Validation"):
        images, masks = images.to(device), masks.to(device)
        preds = model(images)
        loss = loss_fn(preds, masks)

        total_loss += loss.item()
        total_iou += iou_score(preds, masks)
        total_dice += dice_score(preds, masks)

    n = len(loader)
    return total_loss / n, total_iou / n, total_dice / n


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    set_seed(config["training"]["seed"])

    device = torch.device(
        config["training"]["device"] if torch.cuda.is_available() else "cpu"
    )
    print(f"Device utilisé : {device}")

    # Préparation des données
    images_dir = os.path.join(config["data"]["processed_dir"], "images")
    masks_dir = os.path.join(config["data"]["processed_dir"], "masks")
    file_ids = get_file_ids(images_dir)
    splits = split_dataset(
        file_ids,
        config["data"]["train_split"],
        config["data"]["val_split"],
        config["training"]["seed"],
    )

    train_dataset = FieldBoundaryDataset(
        images_dir, masks_dir, splits["train"],
        transform=get_train_transform(config["data"]["image_size"]),
    )
    val_dataset = FieldBoundaryDataset(
        images_dir, masks_dir, splits["val"],
        transform=get_val_transform(config["data"]["image_size"]),
    )

    train_loader = DataLoader(
        train_dataset, batch_size=config["training"]["batch_size"], shuffle=True, num_workers=2
    )
    val_loader = DataLoader(
        val_dataset, batch_size=config["training"]["batch_size"], shuffle=False, num_workers=2
    )

    # Modèle
    if config["model"]["architecture"] == "unet":
        model = UNet(
            in_channels=config["model"]["in_channels"],
            num_classes=config["model"]["num_classes"],
        )
    elif config["model"]["architecture"] == "unet_resnet34":
        model = get_pretrained_unet(
            in_channels=config["model"]["in_channels"],
            num_classes=config["model"]["num_classes"],
        )
    else:
        raise ValueError(f"Architecture inconnue : {config['model']['architecture']}")

    model = model.to(device)

    loss_fn = get_loss_function(config["training"]["loss"])
    optimizer = torch.optim.Adam(model.parameters(), lr=config["training"]["learning_rate"])

    os.makedirs(config["training"]["checkpoint_dir"], exist_ok=True)
    best_val_iou = 0.0
    patience_counter = 0

    for epoch in range(config["training"]["num_epochs"]):
        print(f"\n--- Époque {epoch + 1}/{config['training']['num_epochs']} ---")

        train_loss = train_one_epoch(model, train_loader, optimizer, loss_fn, device)
        val_loss, val_iou, val_dice = validate(model, val_loader, loss_fn, device)

        print(
            f"Train loss: {train_loss:.4f} | Val loss: {val_loss:.4f} | "
            f"Val IoU: {val_iou:.4f} | Val Dice: {val_dice:.4f}"
        )

        if val_iou > best_val_iou:
            best_val_iou = val_iou
            patience_counter = 0
            checkpoint_path = os.path.join(config["training"]["checkpoint_dir"], "best_model.pt")
            torch.save(model.state_dict(), checkpoint_path)
            print(f"✅ Meilleur modèle sauvegardé (IoU: {best_val_iou:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= config["training"]["early_stopping_patience"]:
                print("Early stopping déclenché.")
                break

    print(f"\nEntraînement terminé. Meilleur IoU validation : {best_val_iou:.4f}")


if __name__ == "__main__":
    main()
