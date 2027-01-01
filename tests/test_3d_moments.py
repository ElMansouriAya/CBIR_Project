"""Tests de la partie 3D du membre 1 : lecture des fichiers OBJ."""
import numpy as np
import pytest
import trimesh

from shape3d.loading import load_mesh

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
