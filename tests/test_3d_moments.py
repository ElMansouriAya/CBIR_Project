"""Tests de la partie 3D du membre 1 : lecture des OBJ, normalisation, moments."""
from functools import lru_cache

import numpy as np
import pytest
import trimesh
from scipy.spatial.transform import Rotation

from shape3d.loading import load_mesh
from shape3d.moments import grid_moments, moment_invariants, principal_moments
from shape3d.normalization import normalize
from shape3d.voxelization import VoxelGrid, voxelize

BOX_VERTICES = [
    (0, 0, 0), (3, 0, 0), (3, 2, 0), (0, 2, 0),
    (0, 0, 1), (3, 0, 1), (3, 2, 1), (0, 2, 1),
]
BOX_FACES = [
    (1, 3, 2), (1, 4, 3), (5, 6, 7), (5, 7, 8), (1, 2, 6), (1, 6, 5),
    (2, 3, 7), (2, 7, 6), (3, 4, 8), (3, 8, 7), (4, 1, 5), (4, 5, 8),
]


def box_lines(shift=0, first_index=1):
    """Lignes OBJ d'une boîte 3 x 2 x 1 décalée de `shift` sur X."""
    lines = [f"v {x + shift} {y} {z}" for x, y, z in BOX_VERTICES]
    lines += ["f " + " ".join(str(i + first_index - 1) for i in f) for f in BOX_FACES]
    return lines


def write_obj(path, lines):
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_load_simple_box(tmp_path):
    path = write_obj(tmp_path / "boite.obj", box_lines())
    content = path.read_bytes()

    mesh = load_mesh(path)

    assert isinstance(mesh, trimesh.Trimesh)
    assert mesh.vertices.shape == (8, 3)
    assert mesh.faces.shape == (12, 3)
    np.testing.assert_allclose(mesh.extents, [3, 2, 1])
    assert mesh.is_watertight
    assert mesh.volume == pytest.approx(6)
    assert path.read_bytes() == content  # le fichier n'est pas modifié


def test_load_two_parts_with_missing_mtl(tmp_path):
    lines = ["mtllib absent.mtl", "o partie1", "usemtl rouge", *box_lines()]
    lines += ["o partie2", "usemtl bleu", *box_lines(shift=10, first_index=9)]

    mesh = load_mesh(write_obj(tmp_path / "deux.obj", lines))

    assert isinstance(mesh, trimesh.Trimesh)
    assert mesh.faces.shape == (24, 3)
    np.testing.assert_allclose(mesh.bounds, [[0, 0, 0], [13, 2, 1]])
    assert mesh.volume == pytest.approx(12)


def test_normals_do_not_open_the_mesh(tmp_path):
    """Un sommet partagé avec plusieurs normales reste un seul sommet."""
    lines = [f"v {x} {y} {z}" for x, y, z in BOX_VERTICES]
    lines += ["vn 1 0 0"] * len(BOX_FACES)
    lines += [
        "f " + " ".join(f"{i}//{n}" for i in face)
        for n, face in enumerate(BOX_FACES, start=1)
    ]

    mesh = load_mesh(write_obj(tmp_path / "normales.obj", lines))

    assert len(mesh.vertices) == 8
    assert mesh.is_watertight


def test_load_path_with_spaces(tmp_path):
    folder = tmp_path / "dossier avec espaces"
    folder.mkdir()
    path = write_obj(folder / "mon vase 1.obj", box_lines())

    assert len(load_mesh(path).faces) == 12
    assert len(load_mesh(str(path)).faces) == 12


def test_missing_file(tmp_path):
    with pytest.raises(ValueError, match="absent.obj"):
        load_mesh(tmp_path / "absent.obj")


@pytest.mark.parametrize("lines", [
    pytest.param([], id="vide"),
    pytest.param(["# commentaire seul"], id="commentaire"),
    pytest.param(["v 0 0 0", "v 1 0 0", "v 0 1 0"], id="sans_triangle"),
    pytest.param(["v 0 0 0", "v 1 0 0", "v 0 1 0", "f 1 2 9"], id="indice_inconnu"),
    pytest.param(["v 0 0 nan", "v 1 0 0", "v 0 1 0", "f 1 2 3"], id="nan"),
    pytest.param(["v 0 0 inf", "v 1 0 0", "v 0 1 0", "f 1 2 3"], id="infini"),
    pytest.param(["v a b c", "v 1 0 0", "v 0 1 0", "f 1 2 3"], id="texte"),
])
def test_invalid_file(tmp_path, lines):
    path = write_obj(tmp_path / "invalide.obj", lines)
    with pytest.raises(ValueError, match="invalide.obj"):
        load_mesh(path)


def test_zero_byte_file(tmp_path):
    path = tmp_path / "zero.obj"
    path.touch()
    with pytest.raises(ValueError, match="zero.obj"):
        load_mesh(path)


# ---------- Normalisation et moments ----------

TOLERANCE = 0.10  # contrat, section 10

# Boîte 3 x 2 x 1 ramenée au volume 1 : L^2 / 12 pour chaque dimension L
BOX_MOMENTS = np.array([3.0, 2.0, 1.0]) ** 2 * 6 ** (-2 / 3) / 12


def make_box():
    return trimesh.creation.box(extents=[3, 2, 1])


def make_ring():
    return trimesh.creation.torus(major_radius=2, minor_radius=0.6)


def make_asymmetric():
    """Trois boîtes accolées : aucune symétrie, l'image miroir est différente."""
    parts = []
    for extents, center in [
        ((4, 1.5, 1), (0, 0, 0)),
        ((1, 2, 1), (1.5, 1.75, 0)),
        ((0.8, 0.8, 1), (1, 0, 1)),
    ]:
        part = trimesh.creation.box(extents=extents)
        part.apply_translation(center)
        parts.append(part)
    return trimesh.util.concatenate(parts)


def make_open_vase():
    """Vase sans anse : fond, panse, col et lèvre, ouvert en haut (surface seule)."""
    profile = [(0, 0), (0.6, 0), (1.2, 1), (1.3, 1.8), (0.7, 2.8), (0.6, 3.4), (0.9, 3.8)]
    return trimesh.creation.revolve(profile, sections=12)


SHAPES = {
    "boite": make_box,
    "anneau": make_ring,
    "cylindre": lambda: trimesh.creation.cylinder(radius=1, height=5, sections=12),
    "asymetrique": make_asymmetric,
    "vase_ouvert": make_open_vase,
}
SEEDS = [0, 1, 2, 3]


def transformed(mesh, seed):
    """Copie de `mesh` tournée, déplacée et mise à une autre échelle."""
    rng = np.random.default_rng(seed)
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.random(random_state=seed).as_matrix() * rng.uniform(2, 20)
    matrix[:3, 3] = rng.uniform(-100, 100, size=3)
    return mesh.copy().apply_transform(matrix)


def descriptors(mesh):
    """(moments principaux, invariants), calculés comme dans `extract_all`."""
    return (
        principal_moments(voxelize(normalize(mesh).mesh)),
        moment_invariants(voxelize(mesh)),
    )


@lru_cache(maxsize=None)
def reference_descriptors(shape):
    """Descripteurs de la forme de départ, calculés une seule fois."""
    return descriptors(SHAPES[shape]())


@lru_cache(maxsize=None)
def transformed_descriptors(shape, seed):
    """Descripteurs de la forme transformée, partagés par les deux tests d'invariance."""
    return descriptors(transformed(SHAPES[shape](), seed))


def test_grid_moments_of_known_grid():
    """Deux voxels voisins sur X, de côté 2 : valeurs calculées à la main."""
    matrix = np.zeros((4, 4, 4), dtype=bool)
    matrix[1:3, 0, 0] = True

    moments = grid_moments(VoxelGrid(matrix, 2.0, np.array([10.0, 0.0, 0.0])))

    assert moments.volume == 16
    np.testing.assert_allclose(moments.center, [14, 1, 1])
    np.testing.assert_allclose(moments.matrix, np.diag([16, 0, 0]))


def test_box_principal_moments():
    np.testing.assert_allclose(BOX_MOMENTS, [0.227, 0.101, 0.025], atol=5e-4)
    moments, _ = descriptors(make_box())
    np.testing.assert_allclose(moments, BOX_MOMENTS, rtol=TOLERANCE)


def test_box_moment_invariants():
    a, b, c = BOX_MOMENTS
    expected = [a + b + c, a * b + b * c + a * c, a * b * c]
    _, invariants = descriptors(make_box())
    np.testing.assert_allclose(invariants, expected, rtol=TOLERANCE)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("shape", SHAPES)
def test_principal_moments_are_invariant(shape, seed):
    moments, _ = reference_descriptors(shape)
    new_moments, _ = transformed_descriptors(shape, seed)
    np.testing.assert_allclose(new_moments, moments, rtol=TOLERANCE)


RING_LIMIT = pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="_fill_interior remplit une partie du creux autour du trou selon "
           "l'orientation (limite connue, contrat section 4)",
)


@pytest.mark.parametrize("shape, seed", [
    pytest.param(shape, seed, marks=RING_LIMIT if shape == "anneau" else ())
    for shape in SHAPES for seed in SEEDS
])
def test_moment_invariants_are_invariant(shape, seed):
    _, invariants = reference_descriptors(shape)
    _, new_invariants = transformed_descriptors(shape, seed)
    np.testing.assert_allclose(new_invariants, invariants, rtol=TOLERANCE)


@pytest.mark.parametrize("shape", SHAPES)
def test_normalized_model(shape):
    mesh = transformed(SHAPES[shape](), seed=5)
    vertices, faces = mesh.vertices.copy(), mesh.faces.copy()

    model = normalize(mesh)
    moments = grid_moments(voxelize(model.mesh))

    np.testing.assert_allclose(moments.center, 0, atol=0.02)
    assert moments.volume == pytest.approx(1, rel=TOLERANCE)
    assert model.scale == pytest.approx(model.volume ** (-1 / 3))

    # Axes : m_xx >= m_yy >= m_zz. La marge couvre les moments égaux (anneau, cylindre).
    m_xx, m_yy, m_zz = np.diag(moments.matrix)
    assert m_xx >= m_yy * 0.98
    assert m_yy >= m_zz * 0.98

    # Sens des axes : la plus grande étendue est du côté positif sur X et Y.
    low, high = model.mesh.bounds
    assert (high[:2] >= -low[:2] - 1e-9).all()

    # Transformation retrouvée à partir des sommets : rotation pure x échelle.
    source = np.column_stack([vertices, np.ones(len(vertices))])
    solution, *_ = np.linalg.lstsq(source, model.mesh.vertices, rcond=None)
    rotation = solution[:3].T / model.scale
    np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-6)
    assert np.linalg.det(rotation) == pytest.approx(1)

    np.testing.assert_array_equal(mesh.vertices, vertices)
    np.testing.assert_array_equal(mesh.faces, faces)


def make_open_box():
    """Boîte 3 x 2 x 1 sans sa face du haut."""
    box = make_box()
    keep = box.face_normals[:, 2] < 0.5
    return trimesh.Trimesh(box.vertices, box.faces[keep], process=False)


def test_vase_shape_is_open():
    """Le vase des tests représente bien le cas courant de la base : un maillage ouvert."""
    assert not make_open_vase().is_watertight


def test_open_mesh():
    """Boîte sans une face : pas d'erreur, valeurs finies."""
    mesh = make_open_box()
    assert not mesh.is_watertight

    for values in descriptors(mesh):
        assert values.shape == (3,)
        assert np.isfinite(values).all()


@pytest.mark.parametrize("function", [grid_moments, principal_moments, moment_invariants])
def test_empty_grid(function):
    grid = VoxelGrid(np.zeros((4, 4, 4), dtype=bool), 1.0, np.zeros(3))
    with pytest.raises(ValueError, match="vide"):
        function(grid)


# ---------- Remplissage de l'intérieur ----------

def test_open_and_closed_box_have_same_moments():
    """Une face absente ne change pas le résultat : les deux boîtes sont pleines."""
    closed_moments, closed_invariants = reference_descriptors("boite")
    open_moments, open_invariants = descriptors(make_open_box())

    np.testing.assert_allclose(open_moments, closed_moments, rtol=TOLERANCE)
    np.testing.assert_allclose(open_invariants, closed_invariants, rtol=TOLERANCE)


@pytest.mark.parametrize("seed", [None, 0, 1])
def test_ring_hole_is_not_filled(seed):
    """Le centre de l'anneau reste vide, mais l'intérieur du tube est plein."""
    ring = make_ring()
    tube = np.array([[2.0, 0.0, 0.0]])  # point au milieu du tube
    center = np.zeros((1, 3))
    if seed is not None:
        # Mêmes rotation, échelle et déplacement pour l'anneau et les deux points.
        points = transformed(trimesh.Trimesh(np.vstack([center, tube])), seed).vertices
        ring, center, tube = transformed(ring, seed), points[:1], points[1:]

    grid = voxelize(ring)

    def is_full(point):
        index = np.floor((point[0] - grid.origin) / grid.pitch).astype(int)
        return grid.matrix[tuple(index)]

    assert not is_full(center)
    assert is_full(tube)
