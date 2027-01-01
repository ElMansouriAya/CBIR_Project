"""Descripteurs de moments d'un modèle 3D, calculés sur ses voxels.

    V      = nombre de voxels pleins * pitch^3
    mu_lmn = sum (x - xc)^l (y - yc)^m (z - zc)^n * pitch^3

Les calculs se font sur les voxels et non sur le maillage : un fichier .obj peut
avoir des trous, et son volume serait alors faux. Les équations citées sont celles
de l'article suivi par CONTRAT_3D.md.
"""
from collections import namedtuple

import numpy as np

# volume : V ; center : centre de masse (3,) ; matrix : moments centrés d'ordre 2 (3, 3)
GridMoments = namedtuple("GridMoments", "volume center matrix")


def grid_moments(grid):
    """Calcule le volume, le centre de masse et les moments d'ordre 2 d'un VoxelGrid.

    La matrice retournée est symétrique :

        | mu_200  mu_110  mu_101 |
        | mu_110  mu_020  mu_011 |
        | mu_101  mu_011  mu_002 |

    Lève ValueError si la grille ne contient aucun voxel plein.
    """
    indices = np.argwhere(grid.matrix)
    if len(indices) == 0:
        raise ValueError("La grille de voxels est vide")

    voxel_volume = grid.pitch ** 3
    points = grid.origin + (indices + 0.5) * grid.pitch  # centres des voxels pleins
    center = points.mean(axis=0)
    centered = points - center
    return GridMoments(
        volume=len(indices) * voxel_volume,
        center=center,
        matrix=centered.T @ centered * voxel_volume,
    )


def principal_moments(grid):
    """Moments principaux (équation 3.10), en ordre décroissant : tableau (3,).

    Ce sont les valeurs propres de la matrice des moments d'ordre 2. `grid` est la
    grille du modèle NORMALISÉ : ces valeurs dépendent de la taille du modèle.
    """
    return np.linalg.eigvalsh(grid_moments(grid).matrix)[::-1]


def moment_invariants(grid):
    """Invariants de moments F1, F2, F3 (équations 3.7 à 3.9) : tableau (3,).

    `grid` est la grille du modèle ORIGINAL : la division par V^(5/3) enlève l'effet
    de la taille, et F1, F2, F3 ne dépendent pas de l'orientation.
    """
    volume, _, matrix = grid_moments(grid)
    I = matrix / volume ** (5 / 3)
    I200, I020, I002 = I[0, 0], I[1, 1], I[2, 2]
    I110, I101, I011 = I[0, 1], I[0, 2], I[1, 2]

    F1 = I200 + I020 + I002
    F2 = (I200 * I020 + I020 * I002 + I200 * I002
          - I110 ** 2 - I101 ** 2 - I011 ** 2)
    F3 = (I200 * I020 * I002 + 2 * I110 * I101 * I011
          - I200 * I011 ** 2 - I020 * I101 ** 2 - I002 * I110 ** 2)
    return np.array([F1, F2, F3])
