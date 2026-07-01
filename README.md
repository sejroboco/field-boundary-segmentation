# 🌾 Field Boundary Segmentation — Délimitation automatique de parcelles agricoles

## Contexte

Les frontières de parcelles agricoles sont une donnée clé pour le suivi de la production
agricole, la Politique Agricole Commune (PAC) et la sécurité alimentaire. Ce projet vise à
entraîner un modèle de deep learning capable de segmenter automatiquement les parcelles
agricoles à partir d'images satellite Sentinel-2, en s'appuyant sur le dataset
[AI4Boundaries](https://essd.copernicus.org/articles/15/317/2023/) (JRC, Commission Européenne).

## Objectif

Segmentation binaire pixel par pixel : distinguer les zones de parcelle des frontières/fond,
à partir de composites mensuels Sentinel-2 (10m de résolution).

## Données

- **Source** : AI4Boundaries (JRC)
- **Format** : tuiles 256×256 pixels, composites Sentinel-2 (RGB + NIR + NDVI, mars-août 2019)
- **Zone d'étude** : France (sous-ensemble du dataset complet qui couvre 7 pays européens)
- **Labels** : masques d'étendue de parcelle + masques de frontière (dérivés de données GSAA)

## Structure du projet

```
field-boundary-segmentation/
├── README.md
├── requirements.txt
├── config.yaml
├── .gitignore
├── data/
│   ├── raw/              # Données brutes téléchargées (non versionné)
│   └── processed/        # Données prétraitées (non versionné)
├── src/
│   ├── download_data.py  # Téléchargement du dataset AI4Boundaries
│   ├── dataset.py        # Classe PyTorch Dataset + transforms
│   ├── model.py           # Architecture U-Net
│   ├── train.py           # Boucle d'entraînement
│   ├── evaluate.py        # Évaluation (IoU, Dice) + visualisation
│   └── utils.py            # Fonctions utilitaires (metrics, seed, etc.)
├── notebooks/
│   └── 01_exploration.ipynb  # Exploration des données (à créer dans Colab)
├── models/                # Poids de modèles entraînés (non versionné, voir .gitignore)
└── app/
    └── streamlit_app.py   # Démo interactive (à venir en fin de projet)
```

## Installation

```bash
git clone <ton-repo>
cd field-boundary-segmentation
pip install -r requirements.txt
```

## Utilisation

```bash
# 1. Télécharger les données
python src/download_data.py --country FR --output data/raw

# 2. Entraîner le modèle
python src/train.py --config config.yaml

# 3. Évaluer
python src/evaluate.py --checkpoint models/best_model.pt
```

## Méthodologie

1. **Baseline** : U-Net simple (encoder-decoder from scratch)
2. **Amélioration** : backbone pré-entraîné (ResNet34), augmentation de données (Albumentations)
3. **Évaluation** : IoU, Dice coefficient, analyse qualitative des prédictions

## Résultats

*(à compléter au fur et à mesure de l'entraînement)*

| Modèle | IoU | Dice |
|---|---|---|
| U-Net baseline | - | - |
| U-Net + ResNet34 | - | - |

## Limites et pistes d'amélioration

*(à compléter en fin de projet)*

## Références

- d'Andrimont, R. et al. (2023). *AI4Boundaries: an open AI-ready dataset to map field
  boundaries with Sentinel-2 and aerial photography*. Earth System Science Data.
- Ronneberger, O. et al. (2015). *U-Net: Convolutional Networks for Biomedical Image
  Segmentation*.

## Auteur

Toussaint Sèjro Boco — Élève Ingénieur Data Scientist, ENSAI
