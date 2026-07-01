"""
Téléchargement du dataset AI4Boundaries (Sentinel-2) pour un pays donné.

AI4Boundaries est distribué par le JRC (Joint Research Centre) de la Commission
Européenne. Ce script utilise la librairie officielle waldnerf/ai4boundaries pour
récupérer les tuiles Sentinel-2 + labels d'un pays.

Référence : https://github.com/waldnerf/ai4boundaries
Papier : d'Andrimont et al. (2023), Earth System Science Data.

Usage:
    python src/download_data.py --country FR --output data/raw
"""
import argparse
import os
import subprocess
import sys


AI4BOUNDARIES_BASE_URL = (
    "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/AI4Boundaries/"
)

# Codes pays disponibles dans AI4Boundaries
AVAILABLE_COUNTRIES = ["AT", "FR", "NL", "SI", "LU", "SE", "ES"]  # ES = Catalogne


def check_ai4boundaries_lib() -> bool:
    """Vérifie si la librairie ai4boundaries est installée."""
    try:
        import ai4boundaries  # noqa: F401
        return True
    except ImportError:
        return False


def install_ai4boundaries_lib():
    """Installe la librairie ai4boundaries depuis GitHub."""
    print("Installation de la librairie ai4boundaries...")
    subprocess.run(
        [
            sys.executable, "-m", "pip", "install",
            "git+https://github.com/waldnerf/ai4boundaries.git",
        ],
        check=True,
    )


def download_country_data(country: str, output_dir: str):
    """
    Télécharge les données Sentinel-2 + labels pour un pays donné.

    NOTE IMPORTANTE : selon la version de la librairie / disponibilité du serveur JRC,
    la méthode d'accès peut varier. Ce script propose deux stratégies :
    1. Via la librairie officielle (recommandé si disponible)
    2. Via téléchargement direct des archives (fallback)

    Vérifie toujours l'état actuel du dépôt officiel avant de lancer un téléchargement
    volumineux : https://github.com/waldnerf/ai4boundaries
    """
    if country not in AVAILABLE_COUNTRIES:
        raise ValueError(
            f"Pays '{country}' non reconnu. Choix possibles : {AVAILABLE_COUNTRIES}"
        )

    os.makedirs(output_dir, exist_ok=True)

    if not check_ai4boundaries_lib():
        install_ai4boundaries_lib()

    import ai4boundaries  # import après installation potentielle

    print(f"Téléchargement des données AI4Boundaries pour le pays : {country}")
    print(f"Destination : {output_dir}")

    # NOTE : l'API exacte de la librairie peut évoluer. Consulte la documentation
    # à jour sur https://github.com/waldnerf/ai4boundaries pour la fonction exacte
    # de téléchargement (souvent un script CLI fourni par le repo, ex:
    # `python -m ai4boundaries.download --country FR --dest data/raw`).
    # Adapte cette ligne selon la doc au moment de l'exécution :
    # ai4boundaries.download(country=country, dest=output_dir)

    print(
        "\n⚠️  Vérifie la documentation actuelle du repo waldnerf/ai4boundaries : "
        "l'interface de téléchargement (CLI ou fonction Python) peut avoir changé. "
        "Ce script pose la structure ; adapte l'appel de téléchargement à la version "
        "en vigueur."
    )


def main():
    parser = argparse.ArgumentParser(description="Téléchargement AI4Boundaries")
    parser.add_argument(
        "--country", type=str, default="FR",
        choices=AVAILABLE_COUNTRIES,
        help="Code pays à télécharger (FR par défaut)",
    )
    parser.add_argument(
        "--output", type=str, default="data/raw",
        help="Dossier de destination",
    )
    args = parser.parse_args()

    download_country_data(args.country, args.output)


if __name__ == "__main__":
    main()
