"""Voxelisation d'un maillage 3D.

Version de départ de la section 4 de CONTRAT_3D.md, sauf pour le remplissage :
binary_fill_holes est remplacé par _fill_interior, car il laissait creux les modèles
dont la surface a un trou ou une ouverture. Ce fichier appartient au MEMBRE 2, qui le
reprend, le teste et l'améliore sans changer la signature de voxelize.
"""
from collections import namedtuple
import numpy as np
import trimesh

VoxelGrid = namedtuple("VoxelGrid", "matrix pitch origin")


def _fill_interior(matrix):
    """Remplit l'intérieur d'une grille booléenne de surface (n, n, n).

    Un voxel vide est intérieur s'il rencontre un voxel plein dans au moins 5 des
    6 directions (+x, -x, +y, -y, +z, -z). Une seule direction libre est tolérée :
    une forme ouverte d'un côté est donc remplie comme une forme fermée, y compris
    le creux d'un vase. Le trou d'un anneau, libre de deux côtés, reste vide.

    Retourne une nouvelle grille ; `matrix` n'est pas modifiée.
    """
    blocked = np.zeros(matrix.shape, dtype=np.uint8)  # directions bloquées, 0 à 6
    for axis in range(3):
        blocked += np.logical_or.accumulate(matrix, axis=axis)
        reverse = np.flip(matrix, axis=axis)
        blocked += np.flip(np.logical_or.accumulate(reverse, axis=axis), axis=axis)
    return matrix | (blocked >= 5)


def voxelize(mesh, n=64):
    """Convertit `mesh` en une grille de n x n x n voxels cubiques.

    Un voxel vaut True si la surface du modèle le touche ; l'intérieur est
    ensuite rempli par _fill_interior, que la surface soit fermée ou non.

    Retourne VoxelGrid(matrix, pitch, origin) :
        matrix : tableau booléen (n, n, n)
        pitch  : côté d'un voxel
        origin : coin de la grille (x, y, z)
    """
    low, high = mesh.bounds
    pitch = float((high - low).max()) / (n - 2)        # marge d'un voxel
    origin = (low + high) / 2 - pitch * n / 2
    # Triangles découpés plus petits qu'un demi-voxel, puis points -> voxels
    v, f = trimesh.remesh.subdivide_to_size(
        mesh.vertices, mesh.faces, max_edge=pitch / 2, max_iter=20)
    points = np.vstack([v, v[f].mean(axis=1)])
    index = np.floor((points - origin) / pitch).astype(int).clip(0, n - 1)
    matrix = np.zeros((n, n, n), dtype=bool)
    matrix[tuple(index.T)] = True
    return VoxelGrid(_fill_interior(matrix), pitch, origin)
