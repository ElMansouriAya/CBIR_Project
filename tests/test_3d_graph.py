"""Tests de la partie 3D du membre 3 : squelette et graphe des branches.

Les formes sont soit des maillages simples (anneau, cylindre, boîte) voxelisés comme
dans `extract_all`, soit des lignes de voxels dessinées à la main, pour lesquelles les
valeurs propres se calculent sur papier.
"""
import numpy as np
import pytest
import trimesh

from shape3d import config
from shape3d.graph import adjacency_matrix, graph_eigenvalues, skeleton_branches
from shape3d.normalization import normalize
from shape3d.skeleton import skeletonize_grid
from shape3d.voxelization import VoxelGrid, voxelize

SIZE = 32


def empty():
    return np.zeros((SIZE, SIZE, SIZE), dtype=bool)


def draw(*polylines, z=10):
    """Dessine dans le plan z des lignes brisées données par leurs sommets (x, y)."""
    matrix = empty()
    for polyline in polylines:
        for start, end in zip(polyline, polyline[1:]):
            start, end = np.array(start), np.array(end)
            steps = max(int(np.abs(end - start).max()), 1)  # 1 : points répétés
            for t in range(steps + 1):
                x, y = np.round(start + (end - start) * t / steps).astype(int)
                matrix[x, y, z] = True
    return matrix


def grid_of(matrix):
    return VoxelGrid(matrix, 1.0, np.zeros(3))


def mesh_skeleton(mesh):
    """Squelette d'un maillage, comme dans extract_all."""
    return skeletonize_grid(voxelize(normalize(mesh).mesh, config.GRID_SIZE))


def kinds(skeleton):
    return sorted(branch.kind for branch in skeleton_branches(skeleton))


def expected(*values):
    """Les valeurs données, complétées par des 0 jusqu'à 10."""
    return np.pad(np.array(values, dtype=float), (0, 10 - len(values)))


def y_shape():
    """Trois longues branches droites qui se rejoignent."""
    return draw([(15, 15), (15, 27)], [(15, 15), (4, 4)], [(15, 15), (26, 4)])


def ring_with_tail():
    """Un carré (boucle) avec une longue queue droite."""
    square = [(5, 5), (17, 5), (17, 17), (5, 17), (5, 5)]
    return draw(square, [(17, 11), (29, 11)])


def theta():
    """Un rectangle coupé par une barre : deux croisements, trois chemins."""
    rectangle = [(5, 5), (25, 5), (25, 25), (5, 25), (5, 5)]
    return draw(rectangle, [(15, 5), (15, 25)])


def comb():
    """Une ligne avec 7 dents : plus de 10 branches."""
    teeth = [[(x, 5), (x, 13)] for x in range(4, 29, 4)]
    return draw([(1, 5), (31, 5)], *teeth)


# ---------- Formes venant de maillages ----------

def test_ring_gives_one_loop():
    """Contrôle du contrat (section 10) : un anneau = une seule branche loop."""
    skeleton = mesh_skeleton(trimesh.creation.torus(major_radius=2, minor_radius=0.6))

    assert kinds(skeleton) == ["loop"]
    np.testing.assert_array_equal(graph_eigenvalues(skeleton), np.zeros(10))


@pytest.mark.parametrize("mesh", [
    pytest.param(trimesh.creation.cylinder(radius=1, height=5), id="cylindre"),
    pytest.param(trimesh.creation.box(extents=[3, 2, 1]), id="boite"),
])
def test_solid_shapes_give_zeros(mesh):
    skeleton = mesh_skeleton(mesh)

    assert skeleton.shape == (64, 64, 64) and skeleton.dtype == bool
    np.testing.assert_array_equal(graph_eigenvalues(skeleton), np.zeros(10))


# ---------- Squelettisation ----------

def test_empty_grid_and_empty_skeleton():
    skeleton = skeletonize_grid(grid_of(empty()))

    assert skeleton.dtype == bool and not skeleton.any()
    assert skeleton_branches(skeleton) == []
    np.testing.assert_array_equal(graph_eigenvalues(skeleton), np.zeros(10))


def test_input_grid_is_not_modified():
    matrix = ring_with_tail()
    grid = grid_of(matrix.copy())
    skeletonize_grid(grid)
    np.testing.assert_array_equal(grid.matrix, matrix)


@pytest.mark.parametrize("length, is_kept", [
    (2, False), (3, False), (5, False), (6, True), (8, True), (12, True),
])
def test_short_dead_branches_are_removed(length, is_kept):
    """Une branche de `length` voxels dessinée au milieu d'une longue ligne.

    L'amincissement fait passer la ligne par le premier voxel de la branche (y = 11) :
    la branche morte mesure donc `length - 1` voxels, à partir de y = 12. La limite
    de 5 voxels tombe entre length = 5 (supprimée) et length = 6 (gardée).
    """
    line = [(4, 10), (26, 10)]
    matrix = draw(line, [(15, 11), (15, 10 + length)])

    skeleton = skeletonize_grid(grid_of(matrix))

    assert len(skeleton_branches(skeleton)) == (3 if is_kept else 1)
    assert skeleton[:, 12:, :].any() == is_kept
    assert skeleton[5, 10, 10] and skeleton[25, 10, 10]  # la ligne reste


def test_tiny_isolated_piece_is_removed():
    skeleton = skeletonize_grid(grid_of(draw([(3, 3), (5, 3)])))
    assert not skeleton.any()


# ---------- Branches et types ----------

@pytest.mark.parametrize("end", [(28, 4), (28, 16), (28, 28), (28, 10)])
def test_straight_segment_is_a_line(end):
    """Droite le long d'un axe ou oblique : l'effet d'escalier ne trompe pas."""
    assert kinds(draw([(4, 4), end])) == ["line"]


def test_half_circle_is_a_curve():
    angles = np.linspace(0, np.pi, 40)
    points = [(16 + 12 * np.cos(a), 5 + 12 * np.sin(a)) for a in angles]
    assert kinds(draw(np.round(points).astype(int).tolist())) == ["curve"]


def test_right_angle_is_one_curve():
    assert kinds(draw([(5, 5), (25, 5), (25, 25)])) == ["curve"]


@pytest.mark.parametrize("matrix, types", [
    (y_shape(), ["line", "line", "line"]),
    (ring_with_tail(), ["line", "loop"]),
    (theta(), ["loop", "loop", "loop"]),
])
def test_branch_types(matrix, types):
    assert kinds(matrix) == types


def test_adjacency_matrix_of_ring_with_tail():
    matrix = adjacency_matrix(skeleton_branches(ring_with_tail()))
    np.testing.assert_array_equal(matrix, [[0, 2.5], [2.5, 0]])


def test_separate_branches_are_not_linked():
    matrix = draw([(3, 3), (28, 3)], [(3, 20), (28, 20)])
    np.testing.assert_array_equal(adjacency_matrix(skeleton_branches(matrix)), np.zeros((2, 2)))


# ---------- Valeurs propres ----------

@pytest.mark.parametrize("matrix, values", [
    # 3 lignes toutes reliées par 1 : valeurs 2, -1, -1
    pytest.param(y_shape(), expected(2, -1, -1), id="y"),
    # line-loop = 2,5 : égalité en valeur absolue, la positive d'abord
    pytest.param(ring_with_tail(), expected(2.5, -2.5), id="anneau_queue"),
    # 3 boucles toutes reliées par 4 : valeurs 8, -4, -4
    pytest.param(theta(), expected(8, -4, -4), id="theta"),
])
def test_known_eigenvalues(matrix, values):
    np.testing.assert_allclose(graph_eigenvalues(matrix), values, atol=1e-6)


@pytest.mark.parametrize("matrix", [
    pytest.param(y_shape(), id="y"),
    pytest.param(theta(), id="theta"),
    pytest.param(comb(), id="peigne"),
])
def test_ten_finite_values_in_order(matrix):
    values = graph_eigenvalues(matrix)

    assert values.shape == (10,)
    assert np.isfinite(values).all()
    keys = [(-abs(v), -v) for v in values]
    assert keys == sorted(keys)


def test_only_ten_largest_values_are_kept():
    branches = skeleton_branches(comb())
    assert len(branches) > 10

    every = np.linalg.eigvalsh(adjacency_matrix(branches))
    largest = np.sort(np.abs(every))[::-1][:10]
    np.testing.assert_allclose(np.abs(graph_eigenvalues(comb())), largest, atol=1e-6)


def test_rotated_skeleton_gives_same_values():
    matrix = ring_with_tail()
    rotated = np.rot90(matrix, axes=(0, 2))
    np.testing.assert_allclose(graph_eigenvalues(rotated), graph_eigenvalues(matrix))
