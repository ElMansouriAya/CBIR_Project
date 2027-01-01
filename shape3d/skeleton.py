"""Squelette d'un modèle 3D voxelisé (CONTRAT_3D.md, section 4, membre 3).

Le squelette est une version très fine de la forme, large d'un voxel, qui garde sa
structure : un anneau donne un cercle, un cylindre donne un segment.

Étapes :
    1. boucher les poches vides enfermées dans la forme ;
    2. amincir la forme jusqu'à obtenir des lignes d'un voxel d'épaisseur ;
    3. supprimer les branches mortes trop courtes, qui sont du bruit.
"""
from itertools import product

import networkx as nx
import numpy as np
from scipy import ndimage
from skimage.morphology import skeletonize

from shape3d import config

# Les 26 déplacements vers les voxels voisins : faces, arêtes et coins du cube.
_OFFSETS = [offset for offset in product((-1, 0, 1), repeat=3) if any(offset)]


def skeletonize_grid(grid):
    """Retourne le squelette d'un VoxelGrid : tableau booléen (n, n, n).

    `grid` est le résultat de voxelize ; seul grid.matrix est utilisé, et il n'est
    pas modifié. Un squelette vide (aucun voxel à True) est un résultat normal.
    """
    filled = ndimage.binary_fill_holes(grid.matrix)
    skeleton = skeletonize(filled).astype(bool)
    return _prune(skeleton, config.MIN_BRANCH_LENGTH)


def voxel_graph(skeleton):
    """Transforme un squelette en graphe : un sommet par voxel, relié à ses voisins.

    Deux voxels voisins ne sont PAS reliés directement s'il existe un troisième voxel
    plus proche de chacun des deux. Sans cette règle, un simple coude formerait un
    triangle et serait pris pour un croisement. La forme reste d'un seul tenant,
    car on peut toujours passer par le troisième voxel.
    """
    voxels = {tuple(int(i) for i in index) for index in np.argwhere(skeleton)}
    graph = nx.Graph()
    graph.add_nodes_from(sorted(voxels))  # tri : résultat identique à chaque fois
    for voxel in sorted(voxels):
        for offset in _OFFSETS:
            other = tuple(v + o for v, o in zip(voxel, offset))
            if other in voxels and not _has_shortcut(voxel, other, voxels):
                graph.add_edge(voxel, other)
    return graph


def _squared_distance(a, b):
    """Carré de la distance entre deux voxels (1, 2 ou 3 pour des voisins)."""
    return sum((x - y) ** 2 for x, y in zip(a, b))


def _has_shortcut(a, b, voxels):
    """Vrai si un voxel est plus près de `a` et de `b` qu'ils ne le sont entre eux."""
    limit = _squared_distance(a, b)
    for offset in _OFFSETS:
        c = tuple(v + o for v, o in zip(a, offset))
        if c in voxels and c != b:
            if _squared_distance(a, c) < limit and _squared_distance(c, b) < limit:
                return True
    return False


def _prune(skeleton, min_length):
    """Supprime les branches mortes de moins de `min_length` voxels.

    On enlève la plus courte, puis on recommence : après une suppression, un
    croisement peut disparaître et deux morceaux n'en forment plus qu'un.
    """
    result = skeleton.copy()
    while True:
        branches = _dead_branches(voxel_graph(result))
        shortest = min(branches, key=len, default=None)
        if shortest is None or len(shortest) >= min_length:
            return result
        result[tuple(np.array(shortest).T)] = False


def _dead_branches(graph):
    """Liste des branches mortes, chacune étant une liste de voxels.

    Une branche morte part d'une extrémité (au plus un voisin) et avance jusqu'à un
    croisement (3 voisins ou plus), qui n'en fait pas partie, ou jusqu'à une autre
    extrémité. Une boucle n'a pas d'extrémité : elle n'est donc jamais supprimée.
    """
    branches = []
    for end in (node for node in graph if graph.degree(node) <= 1):
        branch = [end]
        previous, current = None, end
        while True:
            neighbours = [n for n in graph[current] if n != previous]
            if not neighbours or graph.degree(neighbours[0]) >= 3:
                break
            previous, current = current, neighbours[0]
            branch.append(current)
        branches.append(branch)
    return branches
