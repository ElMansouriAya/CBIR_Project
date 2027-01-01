"""Recherche de modèles 3D par le contenu (CONTRAT_3D.md, sections 6 et 7).

Préparation de la matrice, une seule fois au chargement :
    1. log10 sur le facteur d'échelle et le volume ;
    2. z-score par colonne (voir normalization.py).

Distance entre la requête q et un modèle x (équation 4.3 de l'article) :

    d(q, x) = sqrt( sum_i w_i (q_i - x_i)^2 / sum_i w_i )

avec w_i = 1 / (nombre de colonnes du bloc) si le descripteur est activé, sinon 0.
Chaque descripteur activé a ainsi la même importance, quel que soit son nombre de
colonnes.

Similarité affichée (équation 4.4) : s = 1 - d / d_max, où d_max est la plus grande
distance entre deux modèles de la base pour les mêmes descripteurs.
"""
import json
from pathlib import Path

import numpy as np

from backend.services.normalization import fit_normalizer, transform
from backend.services.search import search, weighted_distances
from shape3d import config

MATRIX_FILE = "descriptors_3d_raw.npy"
MAPPING_FILE = "mapping_3d.json"
TEXT_FIELDS = ("filename", "category", "path")
MAPPING_FIELDS = ("index", "model_id", *TEXT_FIELDS, "thumbnail")
TIE_SEED = 42  # départage les modèles à égale distance, toujours de la même façon


class SearchEngine3D:
    """Index en mémoire : matrice normalisée, parcourue entièrement à chaque requête."""

    def __init__(self, raw_matrix, mapping):
        """`raw_matrix` : (M, 21) valeurs brutes ; `mapping` : une entrée par ligne.

        Lève ValueError si les données ne respectent pas le contrat.
        """
        raw_matrix = _check_matrix(raw_matrix)
        _check_mapping(mapping, len(raw_matrix))

        prepared = raw_matrix.copy()  # la matrice brute n'est pas modifiée
        columns = list(config.LOG10_COLUMNS)
        prepared[:, columns] = np.log10(prepared[:, columns])

        self.X = transform(prepared, fit_normalizer(prepared))
        self.mapping = mapping
        self._rows = {entry["model_id"]: row for row, entry in enumerate(mapping)}
        self._max_distances = {}  # descripteurs activés -> d_max

    def search(self, model_id, descriptors=None, scope=config.SCOPE, exclude_query=True):
        """Retourne les `scope` modèles les plus proches de `model_id`.

        Paramètres
        ----------
        model_id : identifiant d'un modèle de la base
        descriptors : clés de config.BLOCKS ; None = config.DEFAULT_DESCRIPTORS
        scope : nombre de résultats demandés, de 1 à config.MAX_SCOPE
        exclude_query : retire la requête de ses propres résultats

        Retourne une liste de dictionnaires, du plus proche au plus éloigné. Elle est
        plus courte que `scope` si la base ne contient pas assez de modèles. Les modèles
        à égale distance sont départagés au hasard, mais toujours de la même façon pour
        une même requête.

        Lève ValueError si `scope` ou `descriptors` est invalide, KeyError si
        `model_id` est inconnu.
        """
        if not _is_int(scope) or not 1 <= scope <= config.MAX_SCOPE:
            raise ValueError(f"scope doit être un entier entre 1 et {config.MAX_SCOPE}")
        descriptors = check_descriptors(descriptors)
        if model_id not in self._rows:
            raise KeyError(f"Modèle inconnu : {model_id}")

        row = self._rows[model_id]
        weights = block_weights(descriptors)
        # Les ex æquo sont départagés au hasard, avec une graine fixe par requête.
        # Sinon ils suivraient l'ordre du mapping, qui est rangé par classe.
        shuffled = np.random.default_rng([TIE_SEED, row]).permutation(len(self.X))
        position = int(np.flatnonzero(shuffled == row)[0])
        order, distances = search(
            self.X[row], self.X[shuffled], scope=scope,
            exclude_index=position if exclude_query else None, weights=weights,
        )
        order = shuffled[order]
        d_max = self._max_distance(descriptors, weights)

        results = []
        for rank, (index, distance) in enumerate(zip(order, distances), start=1):
            entry = self.mapping[index]
            similarity = 1.0 - float(distance) / d_max if d_max > 0 else 1.0
            results.append({
                "rank": rank,
                "model_id": entry["model_id"],
                "filename": entry["filename"],
                "category": entry["category"],
                "distance": float(distance),
                "similarity": max(0.0, similarity),  # arrondis : jamais sous 0
            })
        return results

    def _max_distance(self, descriptors, weights):
        """d_max pour ces descripteurs, gardé en mémoire (leur ordre ne compte pas)."""
        key = frozenset(descriptors)
        if key not in self._max_distances:
            self._max_distances[key] = max(
                float(weighted_distances(x, self.X, weights).max()) for x in self.X
            )
        return self._max_distances[key]


def load_engine_3d(features_dir):
    """Charge la matrice et le mapping de `features_dir` et retourne le moteur.

    Lève FileNotFoundError si un fichier manque, ValueError si son contenu ne respecte
    pas le contrat.
    """
    matrix_path = Path(features_dir) / MATRIX_FILE
    mapping_path = Path(features_dir) / MAPPING_FILE
    for path in (matrix_path, mapping_path):
        if not path.is_file():
            raise FileNotFoundError(f"Fichier 3D introuvable : {path}")

    try:
        raw_matrix = np.load(matrix_path)
    except (ValueError, EOFError) as error:
        raise ValueError(f"Matrice illisible : {matrix_path} ({error})") from error
    try:
        mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
    except ValueError as error:  # JSON ou encodage invalide
        raise ValueError(f"Mapping illisible : {mapping_path} ({error})") from error
    return SearchEngine3D(raw_matrix, mapping)


def check_descriptors(descriptors):
    """Vérifie les noms et retourne une liste ; None donne les descripteurs par défaut."""
    if descriptors is None:
        return list(config.DEFAULT_DESCRIPTORS)
    if not isinstance(descriptors, (list, tuple)) or len(descriptors) == 0:
        raise ValueError("descriptors doit être une liste non vide")
    for name in descriptors:
        if not isinstance(name, str) or name not in config.BLOCKS:
            raise ValueError(
                f"Descripteur inconnu : {name!r}. Valeurs possibles : {list(config.BLOCKS)}"
            )
    if len(set(descriptors)) != len(descriptors):
        raise ValueError("descriptors contient un doublon")
    return list(descriptors)


def block_weights(descriptors):
    """Poids (21,) : 1 / nombre de colonnes du bloc si activé, sinon 0."""
    weights = np.zeros(config.N_DIMS)
    for name in descriptors:
        start, end = config.BLOCKS[name]
        weights[start:end] = 1.0 / (end - start)
    return weights


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _check_matrix(raw_matrix):
    """Convertit en float64 et vérifie la forme (M, 21) et les valeurs."""
    raw_matrix = np.asarray(raw_matrix, dtype=np.float64)
    if raw_matrix.ndim != 2 or raw_matrix.shape[1] != config.N_DIMS or len(raw_matrix) == 0:
        raise ValueError(
            f"La matrice doit avoir la forme (M, {config.N_DIMS}), reçu {raw_matrix.shape}"
        )
    if not np.isfinite(raw_matrix).all():
        raise ValueError("La matrice contient des NaN ou des inf")
    for column in config.LOG10_COLUMNS:
        rows = np.flatnonzero(raw_matrix[:, column] <= 0)
        if len(rows):
            raise ValueError(
                f"Colonne {column}, ligne {rows[0]} : valeur strictement positive attendue"
            )
    return raw_matrix


def _check_mapping(mapping, n_rows):
    """Vérifie que le mapping décrit les lignes de la matrice, dans le même ordre."""
    if not isinstance(mapping, list):
        raise ValueError("Le mapping doit être une liste")
    if len(mapping) != n_rows:
        raise ValueError(f"Le mapping a {len(mapping)} entrées pour {n_rows} lignes")

    seen = set()
    for row, entry in enumerate(mapping):
        where = f"Mapping, entrée {row}"
        if not isinstance(entry, dict):
            raise ValueError(f"{where} : objet attendu")
        missing = [field for field in MAPPING_FIELDS if field not in entry]
        if missing:
            raise ValueError(f"{where} : champ manquant {missing}")
        if not _is_int(entry["index"]) or entry["index"] != row:
            raise ValueError(f"{where} : index {entry['index']!r} au lieu de {row}")
        model_id = entry["model_id"]
        if not _is_int(model_id) or model_id < 1:
            raise ValueError(f"{where} : model_id doit être un entier >= 1, reçu {model_id!r}")
        if model_id in seen:
            raise ValueError(f"{where} : model_id {model_id} en double")
        seen.add(model_id)
        for field in TEXT_FIELDS:
            if not isinstance(entry[field], str) or not entry[field]:
                raise ValueError(f"{where} : {field} doit être un texte non vide")
