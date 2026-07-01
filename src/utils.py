"""Fonctions utilitaires : métriques de segmentation, fonctions de perte, reproductibilité."""
import random

import numpy as np
import torch
import torch.nn as nn


def set_seed(seed: int = 42):
    """Fixe les graines aléatoires pour la reproductibilité des expériences."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def iou_score(preds: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5, eps: float = 1e-7) -> float:
    """Intersection over Union pour segmentation binaire."""
    preds = (torch.sigmoid(preds) > threshold).float()
    intersection = (preds * targets).sum()
    union = preds.sum() + targets.sum() - intersection
    return ((intersection + eps) / (union + eps)).item()


def dice_score(preds: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5, eps: float = 1e-7) -> float:
    """Dice coefficient pour segmentation binaire."""
    preds = (torch.sigmoid(preds) > threshold).float()
    intersection = (preds * targets).sum()
    return ((2 * intersection + eps) / (preds.sum() + targets.sum() + eps)).item()


class DiceBCELoss(nn.Module):
    """
    Combinaison de Dice Loss et Binary Cross-Entropy.
    Efficace pour la segmentation, notamment en cas de déséquilibre de classes
    (ce qui est fréquent : les frontières de parcelles occupent peu de pixels).
    """

    def __init__(self, weight_bce: float = 0.5, weight_dice: float = 0.5):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.weight_bce = weight_bce
        self.weight_dice = weight_dice

    def forward(self, preds: torch.Tensor, targets: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
        bce_loss = self.bce(preds, targets)

        preds_sigmoid = torch.sigmoid(preds)
        intersection = (preds_sigmoid * targets).sum()
        dice_loss = 1 - (2 * intersection + eps) / (preds_sigmoid.sum() + targets.sum() + eps)

        return self.weight_bce * bce_loss + self.weight_dice * dice_loss


def get_loss_function(loss_name: str = "dice_bce"):
    """Renvoie la fonction de perte correspondant au nom fourni dans la config."""
    if loss_name == "dice_bce":
        return DiceBCELoss()
    elif loss_name == "bce":
        return nn.BCEWithLogitsLoss()
    else:
        raise ValueError(f"Loss inconnue : {loss_name}")
