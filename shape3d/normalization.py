"""Normalisation d'un modèle 3D : position, orientation, taille et sens des axes.

Deux passages sont nécessaires : la grille de voxels dépend de l'orientation du
modèle. Le premier passage aligne le modèle à peu près, le second recalcule le
volume et les axes sur le modèle déjà aligné (CONTRAT_3D.md, section 4).
"""
from collections import namedtuple

import numpy as np

from shape3d import config
from shape3d.moments import grid_moments
from shape3d.voxelization import voxelize

# mesh   : maillage normalisé
# scale  : facteur d'échelle appliqué
# volume : volume du modèle AVANT mise à l'échelle
NormalizedModel = namedtuple("NormalizedModel", "mesh scale volume")


def normalize(mesh):
    """Normalise `mesh` et retourne un NormalizedModel(mesh, scale, volume).

    Le modèle normalisé a son centre de masse à l'origine, ses axes principaux
    alignés (m_xx >= m_yy >= m_zz) et un volume de 1. Le maillage reçu n'est pas
    modifié. Aucune image miroir n'est créée.
    """
    aligned = mesh.copy()
    _align(aligned)           # passage 1 : alignement approché
    volume = _align(aligned)  # passage 2 : volume et axes définitifs

    scale = volume ** (-1 / 3)
    aligned.apply_scale(scale)
    return NormalizedModel(aligned, scale, volume)


def _align(mesh):
    """Centre et tourne `mesh` sur place. Retourne son volume, mesuré avant rotation."""
    moments = grid_moments(voxelize(mesh, config.GRID_SIZE))

    # eigh trie les valeurs propres en ordre croissant : on inverse les colonnes.
    _, vectors = np.linalg.eigh(moments.matrix)
    x_axis, y_axis = vectors[:, 2], vectors[:, 1]

    centered = mesh.vertices[np.unique(mesh.faces)] - moments.center
    x_axis = _orient(x_axis, centered)
    y_axis = _orient(y_axis, centered)
    # Z vient de X et Y : le déterminant vaut +1, donc jamais d'image miroir.
    rotation = np.array([x_axis, y_axis, np.cross(x_axis, y_axis)])

    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = -rotation @ moments.center
    mesh.apply_transform(transform)
    return moments.volume


def _orient(axis, centered):
    """Choisit le sens de `axis` : la plus grande étendue va du côté positif."""
    positions = centered @ axis
    return axis if positions.max() >= -positions.min() else -axis
