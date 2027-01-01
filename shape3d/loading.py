"""Lecture des modèles 3D au format OBJ.

Seule la géométrie est lue : les matériaux et les textures sont ignorés. Le fichier
n'est jamais modifié et la forme du modèle n'est pas réparée (les trous restent).
"""
from pathlib import Path

import numpy as np
import trimesh


def load_mesh(path):
    """Lit le fichier .obj `path` et réunit ses parties en un seul maillage.

    Retourne un trimesh.Trimesh. Les faces de plus de trois côtés sont découpées en
    triangles par trimesh.

    Lève ValueError si le fichier est absent, illisible, vide, sans triangle, ou si
    ses coordonnées contiennent des NaN ou des infinis.
    """
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"Fichier 3D introuvable : {path}")

    # process=False : sinon trimesh supprime les sommets NaN ou infinis sans prévenir.
    try:
        with path.open("rb") as file:
            scene = trimesh.load_scene(
                file, file_type="obj", skip_materials=True, process=False
            )
    except Exception as error:  # trimesh lève des types d'erreur très variés
        raise ValueError(f"Fichier 3D illisible : {path} ({error})") from error

    # Un fichier sans face donne un nuage de points, qui est écarté ici.
    parts = [
        part for part in scene.geometry.values()
        if isinstance(part, trimesh.Trimesh) and len(part.faces) > 0
    ]
    if not parts:
        raise ValueError(f"Fichier 3D vide ou sans triangle : {path}")

    # Réunion des parties : les indices des faces sont décalés du nombre de sommets
    # des parties précédentes.
    offsets = np.cumsum([0] + [len(part.vertices) for part in parts[:-1]])
    vertices = np.vstack([part.vertices for part in parts])
    faces = np.vstack([part.faces + offset for part, offset in zip(parts, offsets)])
    if not np.isfinite(vertices).all():
        raise ValueError(f"Coordonnées NaN ou infinies dans le fichier 3D : {path}")

    # trimesh dédouble un sommet qui porte plusieurs normales ou coordonnées de
    # texture. On réunit ces copies : aucun point ne bouge, la surface est la même.
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    mesh.merge_vertices()
    return mesh
