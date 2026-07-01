# Guide : entraîner ce projet sur Google Colab

## Étape 1 — Pousser le projet sur GitHub

```bash
cd field-boundary-segmentation
git init
git add .
git commit -m "Initial commit: structure du projet"
git branch -M main
git remote add origin https://github.com/<ton-user>/field-boundary-segmentation.git
git push -u origin main
```

## Étape 2 — Dans un notebook Colab

```python
# Cloner le repo
!git clone https://github.com/<ton-user>/field-boundary-segmentation.git
%cd field-boundary-segmentation

# Installer les dépendances
!pip install -r requirements.txt -q

# Activer le GPU : Exécution > Modifier le type d'exécution > GPU (T4 gratuit)
import torch
print("GPU disponible :", torch.cuda.is_available())
```

## Étape 3 — Télécharger et prétraiter les données

```python
!python src/download_data.py --country FR --output data/raw
# (le prétraitement vers data/processed/ sera à ajouter selon le format exact
#  récupéré — les rasters bruts nécessitent souvent un découpage en tuiles
#  alignées image/masque)
```

## Étape 4 — Entraîner

```python
%cd src
!python train.py --config ../config.yaml
```

## Étape 5 — Rapatrier les résultats vers ton repo

```python
# Depuis Colab, télécharge le modèle entraîné sur ta machine
from google.colab import files
files.download('models/best_model.pt')
```

Puis en local, ajoute-le à `models/` (attention : les gros fichiers `.pt` ne doivent pas
être commités directement sur GitHub au-delà de 100 Mo — utilise Git LFS si besoin, ou
héberge le modèle ailleurs et documente le lien dans le README).

## Astuce productivité

Colab se déconnecte après une période d'inactivité. Pour un entraînement long,
sauvegarde les checkpoints régulièrement (déjà fait dans `train.py`) et envisage de
monter ton Google Drive pour persister les résultats entre les sessions :

```python
from google.colab import drive
drive.mount('/content/drive')
```
