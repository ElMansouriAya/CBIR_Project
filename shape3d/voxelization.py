"""Voxelisation d'un maillage 3D.

VERSION DE DÉPART, recopiée de la section 4 de CONTRAT_3D.md. Ce fichier appartient
au MEMBRE 2, qui la reprend, la teste et l'améliore sans changer sa signature.
"""
from collections import namedtuple
import numpy as np
import trimesh
from scipy.ndimage import binary_fill_holes

VoxelGrid = namedtuple("VoxelGrid", "matrix pitch origin")


def voxelize(mesh, n=64):
    """Convertit `mesh` en une grille de n x n x n voxels cubiques.

    Un voxel vaut True si la surface du modèle le touche ; les cavités fermées sont
    ensuite remplies.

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
    return VoxelGrid(binary_fill_holes(matrix), pitch, origin)
