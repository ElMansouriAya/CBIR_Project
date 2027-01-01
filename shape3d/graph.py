"""Graphe des branches d'un squelette et ses valeurs propres (CONTRAT_3D.md, section 5).

Dans ce graphe, un noeud est une BRANCHE du squelette. Deux noeuds sont reliés si les
deux branches arrivent au même croisement. La valeur mise dans la matrice dépend du
type des deux branches :

    loop  : la branche fait partie d'un cycle ;
    line  : branche presque droite (distance entre extrémités / longueur >= 0,9) ;
    curve : toutes les autres.

Les valeurs propres de cette matrice résument la structure de la forme. Elles ne
dépendent pas de l'ordre dans lequel les branches sont numérotées.
"""
from collections import namedtuple
from itertools import combinations

import networkx as nx
import numpy as np

from shape3d import config
from shape3d.skeleton import voxel_graph

# kind : "loop", "line" ou "curve" ; points : voxels de la branche, dans l'ordre (L, 3) ;
# ends : les deux croisements ou bouts où la branche arrive (égaux pour une boucle).
Branch = namedtuple("Branch", "kind points ends")

SMOOTHING_PASSES = 5  # nombre de passages du lissage avant de mesurer la longueur
MAX_ARTIFACT = 2      # boucle de 2 voxels ou moins sur un croisement : simple bruit


def graph_eigenvalues(skeleton):
    """Valeurs propres de la matrice d'adjacence des branches : tableau (10,).

    `skeleton` est le tableau booléen retourné par skeletonize_grid. Les valeurs sont
    triées par valeur absolue décroissante (la positive d'abord en cas d'égalité),
    puis complétées par des 0. Un squelette vide ou à une seule branche donne 10 zéros.
    """
    result = np.zeros(config.N_EIGENVALUES)
    matrix = adjacency_matrix(skeleton_branches(skeleton))
    if len(matrix) < 2:
        return result

    # L'arrondi efface le bruit de calcul (1e-15), qui fausserait le tri des égalités.
    values = np.round(np.linalg.eigvalsh(matrix), 8) + 0.0  # + 0.0 : pas de "-0"
    order = np.lexsort((-values, -np.abs(values)))  # dernier critère = critère principal
    values = values[order][:config.N_EIGENVALUES]
    result[:len(values)] = values
    return result


def adjacency_matrix(branches):
    """Matrice symétrique (nombre de branches)² ; diagonale nulle."""
    matrix = np.zeros((len(branches), len(branches)))
    for (i, a), (j, b) in combinations(enumerate(branches), 2):
        if set(a.ends) & set(b.ends):  # au moins un croisement en commun
            matrix[i, j] = matrix[j, i] = config.ADJACENCY_VALUES[a.kind][b.kind]
    return matrix


def skeleton_branches(skeleton):
    """Découpe le squelette en branches typées : liste de Branch."""
    graph = _branch_graph(voxel_graph(skeleton))
    _merge_false_crossings(graph)

    branches = []
    for u, v, key, path in list(graph.edges(keys=True, data="path")):
        points = np.array(path, dtype=float)
        branches.append(Branch(_kind(graph, u, v, key, points), points, (u, v)))
    return branches


def _branch_graph(voxels):
    """Passe du graphe des voxels au graphe des branches.

    Les noeuds de ce graphe intermédiaire sont les croisements et les bouts ; les
    arêtes sont les branches, avec la liste de leurs voxels ("path") et le noeud d'où
    part cette liste ("start").
    """
    # 1. Les voxels de croisement voisins (26 directions) forment un seul croisement.
    crossing = [voxel for voxel in voxels if voxels.degree(voxel) >= 3]
    touching = nx.Graph()
    touching.add_nodes_from(crossing)
    touching.add_edges_from(
        (a, b) for a, b in combinations(crossing, 2)
        if max(abs(x - y) for x, y in zip(a, b)) == 1
    )
    labels = {}  # voxel -> numéro de son croisement ou de son bout
    for number, group in enumerate(nx.connected_components(touching)):
        labels.update(dict.fromkeys(group, number))
    next_label = len(set(labels.values()))
    for voxel in voxels:
        if voxels.degree(voxel) == 1:  # un bout
            labels[voxel] = next_label
            next_label += 1

    graph = nx.MultiGraph()  # "Multi" : plusieurs branches entre les mêmes noeuds
    used = set()             # voxels ordinaires déjà parcourus

    def follow(start):
        """Suit toutes les branches qui partent du voxel étiqueté `start`."""
        for first in voxels[start]:
            if first in labels:
                # Deux voxels étiquetés qui se touchent : branche très courte.
                if labels[first] != labels[start] and start < first:
                    graph.add_edge(labels[start], labels[first],
                                   path=[start, first], start=labels[start])
                continue
            if first in used:
                continue
            path, previous, current = [start], start, first
            while current not in labels:
                used.add(current)
                path.append(current)
                previous, current = current, next(n for n in voxels[current] if n != previous)
            path.append(current)
            a, b = labels[start], labels[current]
            if a != b or len(path) - 2 > MAX_ARTIFACT:
                graph.add_edge(a, b, path=path, start=a)

    # 2. Les branches partent des croisements et des bouts.
    for start in list(labels):
        follow(start)

    # 3. Reste les boucles isolées (un anneau) : aucun croisement, aucun bout.
    for voxel in voxels:
        if voxels.degree(voxel) == 2 and voxel not in used and voxel not in labels:
            labels[voxel] = next_label
            next_label += 1
            follow(voxel)
    return graph


def _merge_false_crossings(graph):
    """Un "croisement" où n'arrivent que deux branches n'en est pas un : on les recolle."""
    for node in list(graph.nodes):
        if graph.degree(node) != 2 or graph.has_edge(node, node):
            continue
        (_, a, first), (_, b, second) = graph.edges(node, data=True)
        # Premier chemin orienté de a vers le croisement, second du croisement vers b.
        first = first["path"] if first["start"] == a else first["path"][::-1]
        second = second["path"] if second["start"] == node else second["path"][::-1]
        graph.remove_node(node)
        skip = first[-1] == second[0]  # voxel commun aux deux : compté une fois
        graph.add_edge(a, b, path=first + second[skip:], start=a)


def _kind(graph, u, v, key, points):
    """Type d'une branche : "loop", "line" ou "curve"."""
    # Dans un cycle : les deux extrémités restent reliées si on retire la branche.
    data = graph[u][v][key]
    graph.remove_edge(u, v, key)
    in_cycle = nx.has_path(graph, u, v)
    graph.add_edge(u, v, key, **data)
    if in_cycle:
        return "loop"

    smooth = _smooth(points)
    length = np.linalg.norm(np.diff(smooth, axis=0), axis=1).sum()
    chord = np.linalg.norm(smooth[-1] - smooth[0])
    return "line" if chord / length >= config.LINE_THRESHOLD else "curve"


def _smooth(points):
    """Lisse une branche : chaque voxel intérieur devient la moyenne de lui-même et de
    ses deux voisins. Les extrémités ne bougent pas. Cela réduit l'effet d'escalier,
    qui allonge artificiellement une droite oblique.
    """
    smooth = points.copy()
    for _ in range(SMOOTHING_PASSES):
        smooth[1:-1] = (smooth[:-2] + smooth[1:-1] + smooth[2:]) / 3
    return smooth
