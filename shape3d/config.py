"""Configuration commune de la recherche de modèles 3D.

Les valeurs ci-dessous suivent CONTRAT_3D.md. Ce fichier est partagé par les trois
membres : on ne le modifie pas sans l'accord de tous. Aucun autre module ne doit
écrire "21", "64" ou un numéro de colonne en dur.
"""
import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

# --- Dossiers de données (section 6) ----------------------------------------
# Modifiables par des variables d'environnement du même nom.
FEATURES_3D_FOLDER = os.environ.get(
    "FEATURES_3D_FOLDER", str(ROOT_DIR / "features" / "3d")
)
MODELS_3D_FOLDER = os.environ.get(
    "MODELS_3D_FOLDER", str(ROOT_DIR / "image_storage" / "models3d")
)

# --- Base d'exemples (section 1) --------------------------------------------
CLASSES = ("Alabastron", "Amphora", "Hydria", "Lekythos", "Psykter")

# --- Voxelisation et squelette (sections 4 et 5) : choix du groupe ----------
GRID_SIZE = 64            # N : la grille contient N x N x N voxels
MIN_BRANCH_LENGTH = 5     # en voxels ; une branche morte plus courte est supprimée
LINE_THRESHOLD = 0.9      # "line" si distance entre extrémités / longueur >= seuil
N_EIGENVALUES = 10        # K : nombre de valeurs propres du graphe conservées

# --- Matrice d'adjacence du graphe (section 5) : choix du groupe ------------
# ADJACENCY_VALUES[type_a][type_b], symétrique. La diagonale de la matrice et les
# paires de branches non reliées valent 0.
ADJACENCY_VALUES = {
    "line": {"line": 1.0, "curve": 1.5, "loop": 2.5},
    "curve": {"line": 1.5, "curve": 2.0, "loop": 3.0},
    "loop": {"line": 2.5, "curve": 3.0, "loop": 4.0},
}

# --- Vecteur de descripteurs (section 5) ------------------------------------
# Blocs de descripteurs : clé -> (colonne de début, colonne de fin exclue)
BLOCKS = {
    "principal_moments": (0, 3),
    "geometric_parameters": (3, 8),
    "graph_eigenvalues": (8, 18),
    "moment_invariants": (18, 21),
}
N_DIMS = max(end for _, end in BLOCKS.values())  # 21

# moment_invariants sert de comparaison : il n'est pas activé par défaut.
DEFAULT_DESCRIPTORS = (
    "principal_moments",
    "geometric_parameters",
    "graph_eigenvalues",
)

# --- Recherche (sections 7 et 8) --------------------------------------------
LOG10_COLUMNS = (6, 7)    # facteur d'échelle et volume, passés en log10
SCOPE = 10                # nombre de résultats par défaut
MAX_SCOPE = 100           # nombre maximal de résultats par requête
