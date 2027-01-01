"""Tests de la recherche 3D : chargement, moteur et route (membre 1)."""
import json
import math

import numpy as np
import pytest
from flask import Flask
from flask_login import LoginManager, login_required

from backend.routes.search_3d_routes import create_search_3d_blueprint
from backend.services.search_3d import load_engine_3d
from shape3d import config

N_MODELS = 60
ALL_DESCRIPTORS = list(config.BLOCKS)


def make_matrix(seed=0):
    """Matrice brute aléatoire (60, 21), strictement positive."""
    matrix = np.random.default_rng(seed).uniform(0.1, 5, size=(N_MODELS, config.N_DIMS))
    matrix[:, 7] = 10 ** matrix[:, 7]  # volumes d'ordres de grandeur très différents
    return matrix


def make_mapping(n=N_MODELS):
    """Faux mapping de 5 classes. model_id ne suit volontairement pas index + 1."""
    mapping = []
    for index in range(n):
        category = config.CLASSES[index % len(config.CLASSES)]
        mapping.append({
            "index": index, "model_id": 1000 - index, "filename": f"m{index}.obj",
            "category": category, "path": f"{category}/m{index}.obj", "thumbnail": None,
        })
    return mapping


def write_features(folder, matrix=None, mapping=None):
    np.save(folder / "descriptors_3d_raw.npy", make_matrix() if matrix is None else matrix)
    content = make_mapping() if mapping is None else mapping
    (folder / "mapping_3d.json").write_text(json.dumps(content), encoding="utf-8")
    return folder


@pytest.fixture
def engine(tmp_path):
    return load_engine_3d(write_features(tmp_path))


# --- Chargement ---------------------------------------------------------------
@pytest.mark.parametrize("name", ["descriptors_3d_raw.npy", "mapping_3d.json"])
def test_missing_file(tmp_path, name):
    write_features(tmp_path)
    (tmp_path / name).unlink()
    with pytest.raises(FileNotFoundError, match=name):
        load_engine_3d(tmp_path)


@pytest.mark.parametrize("name, content, message", [
    ("descriptors_3d_raw.npy", b"", "Matrice illisible"),
    ("descriptors_3d_raw.npy", b"pas une matrice", "Matrice illisible"),
    ("mapping_3d.json", b"{pas du json", "Mapping illisible"),
])
def test_unreadable_file(tmp_path, name, content, message):
    write_features(tmp_path)
    (tmp_path / name).write_bytes(content)
    with pytest.raises(ValueError, match=message):
        load_engine_3d(tmp_path)


@pytest.mark.parametrize("matrix, message", [
    (np.ones((N_MODELS, 20)), "forme"),
    (np.ones(21), "forme"),
    (np.ones((0, 21)), "forme"),
    (np.ones((N_MODELS - 1, 21)), "60 entrées pour 59 lignes"),
])
def test_wrong_matrix_shape(tmp_path, matrix, message):
    with pytest.raises(ValueError, match=message):
        load_engine_3d(write_features(tmp_path, matrix=matrix))


@pytest.mark.parametrize("column, value, message", [
    (0, np.nan, "NaN"),
    (12, np.inf, "NaN"),
    (6, 0, "Colonne 6, ligne 4"),
    (7, -1, "Colonne 7, ligne 4"),
])
def test_wrong_matrix_value(tmp_path, column, value, message):
    matrix = make_matrix()
    matrix[4, column] = value
    with pytest.raises(ValueError, match=message):
        load_engine_3d(write_features(tmp_path, matrix=matrix))


@pytest.mark.parametrize("field, value, message", [
    ("index", 5, "index 5 au lieu de 4"),
    ("index", "4", "index '4'"),
    ("model_id", 0, "model_id"),
    ("model_id", 1.5, "model_id"),
    ("model_id", True, "model_id"),
    ("model_id", "12", "model_id"),
    ("model_id", 1000, "double"),
    ("category", "", "category"),
    ("filename", None, "filename"),
])
def test_wrong_mapping_value(tmp_path, field, value, message):
    mapping = make_mapping()
    mapping[4][field] = value
    with pytest.raises(ValueError, match=message):
        load_engine_3d(write_features(tmp_path, mapping=mapping))


@pytest.mark.parametrize(
    "field", ["index", "model_id", "filename", "category", "path", "thumbnail"]
)
def test_missing_mapping_field(tmp_path, field):
    mapping = make_mapping()
    del mapping[4][field]
    with pytest.raises(ValueError, match=f"entrée 4 : champ manquant.*{field}"):
        load_engine_3d(write_features(tmp_path, mapping=mapping))


@pytest.mark.parametrize("mapping", [{"0": {}}, ["texte"] * N_MODELS])
def test_wrong_mapping_type(tmp_path, mapping):
    with pytest.raises(ValueError, match="liste|objet"):
        load_engine_3d(write_features(tmp_path, mapping=mapping))


# --- Distance, poids et similarité --------------------------------------------
def expected_distances(matrix, query_row, descriptors):
    """Distances calculées à la main (section 7), sans le code du projet."""
    n, d = matrix.shape
    columns = []
    for j in range(d):
        values = [math.log10(v) if j in (6, 7) else v for v in matrix[:, j]]
        mean = sum(values) / n
        std = math.sqrt(sum((v - mean) ** 2 for v in values) / n)
        columns.append([(v - mean) / std for v in values])

    blocks = {"principal_moments": range(0, 3), "geometric_parameters": range(3, 8),
              "graph_eigenvalues": range(8, 18), "moment_invariants": range(18, 21)}
    distances = []
    for row in range(n):
        total = 0
        for name in descriptors:
            block = blocks[name]
            # Poids 1/taille : la moyenne des écarts au carré du bloc.
            total += sum((columns[j][query_row] - columns[j][row]) ** 2 for j in block) / len(block)
        distances.append(math.sqrt(total / len(descriptors)))  # somme des poids = nb de blocs
    return distances


@pytest.mark.parametrize("descriptors", [
    None, ["principal_moments"], ["graph_eigenvalues", "moment_invariants"], ALL_DESCRIPTORS,
])
def test_distance_and_similarity_match_manual_computation(engine, descriptors):
    used = descriptors or ["principal_moments", "geometric_parameters", "graph_eigenvalues"]
    all_distances = [expected_distances(make_matrix(), q, used) for q in range(N_MODELS)]
    d_max = max(map(max, all_distances))
    query = 7
    expected = sorted(
        (d, 1000 - row) for row, d in enumerate(all_distances[query]) if row != query
    )[:10]

    results = engine.search(1000 - query, descriptors=descriptors)

    assert [r["model_id"] for r in results] == [model_id for _, model_id in expected]
    for result, (distance, _) in zip(results, expected):
        assert result["distance"] == pytest.approx(distance)
        assert result["similarity"] == pytest.approx(1 - distance / d_max)


@pytest.mark.parametrize("disabled", ALL_DESCRIPTORS)
def test_disabled_descriptor_has_no_effect(tmp_path, engine, disabled):
    """On remplace les colonnes du bloc désactivé : les résultats ne bougent pas."""
    start, end = config.BLOCKS[disabled]
    matrix = make_matrix()
    matrix[:, start:end] = make_matrix(seed=99)[:, start:end]
    other = load_engine_3d(write_features(tmp_path, matrix=matrix))
    enabled = [name for name in ALL_DESCRIPTORS if name != disabled]

    assert other.search(1000, enabled) == engine.search(1000, enabled)
    assert other.search(1000, [disabled]) != engine.search(1000, [disabled])


def test_raw_matrix_is_not_modified(tmp_path):
    write_features(tmp_path)
    load_engine_3d(tmp_path).search(1000)
    np.testing.assert_array_equal(np.load(tmp_path / "descriptors_3d_raw.npy"), make_matrix())


# --- Résultats ----------------------------------------------------------------
def test_results_are_sorted_and_exclude_the_query(engine):
    results = engine.search(990, scope=100)  # plus grand que la base

    assert len(results) == N_MODELS - 1
    assert 990 not in [r["model_id"] for r in results]
    assert [r["rank"] for r in results] == list(range(1, N_MODELS))
    distances = [r["distance"] for r in results]
    assert distances == sorted(distances)


def test_query_can_be_included(engine):
    first = engine.search(990, exclude_query=False)[0]
    assert first["model_id"] == 990
    assert first["distance"] == 0
    assert first["similarity"] == 1


def test_similarity_is_between_0_and_1(engine):
    similarities = [
        r["similarity"] for entry in make_mapping()
        for r in engine.search(entry["model_id"], scope=100)
    ]
    assert min(similarities) == pytest.approx(0, abs=1e-12)  # la paire la plus éloignée
    assert all(0 <= s <= 1 for s in similarities)


def test_identical_models_have_similarity_1(tmp_path):
    engine = load_engine_3d(write_features(tmp_path, matrix=np.ones((N_MODELS, 21))))
    assert all(r["distance"] == 0 and r["similarity"] == 1 for r in engine.search(1000))


def test_result_fields_are_plain_json_types(engine):
    result = engine.search(1000)[0]
    assert {key: type(value) for key, value in result.items()} == {
        "rank": int, "model_id": int, "filename": str, "category": str,
        "distance": float, "similarity": float,
    }


def test_unknown_model(engine):
    with pytest.raises(KeyError):
        engine.search(5)


INVALID_SCOPES = [0, -1, 101, "10", 2.5, True]
INVALID_DESCRIPTORS = [
    [], ["inconnu"], ["principal_moments", "principal_moments"], "principal_moments",
    [3], [["principal_moments"]], {},
]


@pytest.mark.parametrize("scope", INVALID_SCOPES + [None])
def test_invalid_scope(engine, scope):
    with pytest.raises(ValueError, match="scope"):
        engine.search(1000, scope=scope)


@pytest.mark.parametrize("descriptors", INVALID_DESCRIPTORS)
def test_invalid_descriptors(engine, descriptors):
    with pytest.raises(ValueError, match="[Dd]escript"):
        engine.search(1000, descriptors=descriptors)


# --- Ex æquo ------------------------------------------------------------------
N_NULL = 40  # les 40 premiers modèles ont un vecteur de graphe nul


def make_tied_matrix():
    matrix = make_matrix()
    matrix[:N_NULL, slice(*config.BLOCKS["graph_eigenvalues"])] = 0
    return matrix


@pytest.fixture
def tied_engine(tmp_path):
    return load_engine_3d(write_features(tmp_path, matrix=make_tied_matrix()))


def test_ties_do_not_follow_the_mapping_order(tied_engine):
    for query in range(N_NULL):
        results = tied_engine.search(1000 - query, ["graph_eigenvalues"])
        rows = [1000 - r["model_id"] for r in results]

        assert all(r["distance"] == 0 for r in results)
        assert all(row < N_NULL for row in rows)
        assert rows != sorted(rows)
        assert rows != [row for row in range(N_NULL) if row != query][:10]


def test_ties_are_always_broken_the_same_way(tmp_path, tied_engine):
    new_engine = load_engine_3d(tmp_path)  # mêmes fichiers que tied_engine
    for query in (0, 17, N_MODELS - 1):  # la dernière n'a pas un vecteur nul
        first = tied_engine.search(1000 - query, ["graph_eigenvalues"])
        assert tied_engine.search(1000 - query, ["graph_eigenvalues"]) == first
        assert new_engine.search(1000 - query, ["graph_eigenvalues"]) == first


@pytest.mark.parametrize("descriptors", [["graph_eigenvalues"], ALL_DESCRIPTORS])
@pytest.mark.parametrize("query", [0, 17, N_MODELS - 1])
def test_shuffling_keeps_distances_and_excludes_the_query(tied_engine, descriptors, query):
    expected = expected_distances(make_tied_matrix(), query, descriptors)

    results = tied_engine.search(1000 - query, descriptors, scope=100)
    rows = [1000 - r["model_id"] for r in results]

    assert sorted(rows) == [row for row in range(N_MODELS) if row != query]
    distances = [r["distance"] for r in results]
    assert distances == sorted(distances)
    assert distances == pytest.approx([expected[row] for row in rows])


# --- Route --------------------------------------------------------------------
def make_client(engine, **kwargs):
    app = Flask(__name__)
    app.config.update(TESTING=True, SECRET_KEY="test")
    LoginManager(app).user_loader(lambda user_id: None)
    app.register_blueprint(create_search_3d_blueprint(engine, **kwargs), url_prefix="/api/3d")
    return app.test_client()


@pytest.fixture
def client(engine):
    return make_client(engine)


def test_route_follows_the_contract(client, engine):
    descriptors = ["graph_eigenvalues", "moment_invariants"]
    response = client.post("/api/3d/search", json={
        "query_model_id": 998, "scope": 5, "descriptors": descriptors,
    })

    assert response.status_code == 200
    body = response.get_json()
    assert set(body) == {"query_model_id", "descriptors", "results"}
    assert body["query_model_id"] == 998
    assert body["descriptors"] == descriptors
    assert body["results"] == engine.search(998, descriptors, scope=5)
    assert len(body["results"]) == 5
    assert set(body["results"][0]) == {
        "rank", "model_id", "filename", "category", "distance", "similarity",
    }


@pytest.mark.parametrize("options", [{}, {"scope": None, "descriptors": None}])
def test_route_defaults(client, options):
    body = client.post("/api/3d/search", json={"query_model_id": 1000, **options}).get_json()
    assert body["descriptors"] == list(config.DEFAULT_DESCRIPTORS)
    assert len(body["results"]) == 10


def test_route_never_returns_the_query(client):
    for model_id in range(1000 - N_MODELS + 1, 1001):
        body = client.post(
            "/api/3d/search", json={"query_model_id": model_id, "scope": 100}
        ).get_json()
        assert model_id not in [r["model_id"] for r in body["results"]]


@pytest.mark.parametrize("body", [
    {}, {"query_model_id": None}, {"query_model_id": "1000"}, {"query_model_id": 1000.0},
    {"query_model_id": True},
    *[{"query_model_id": 1000, "scope": scope} for scope in INVALID_SCOPES],
    *[{"query_model_id": 1000, "descriptors": value} for value in INVALID_DESCRIPTORS],
])
def test_route_returns_400(client, body):
    response = client.post("/api/3d/search", json=body)
    assert response.status_code == 400
    assert set(response.get_json()) == {"error"}


def test_route_rejects_invalid_json(client):
    assert client.post("/api/3d/search", data="pas du json").status_code == 400
    assert client.post("/api/3d/search", json=[1, 2]).status_code == 400
    broken = client.post("/api/3d/search", data="{", content_type="application/json")
    assert broken.status_code == 400


def test_route_returns_404_for_unknown_model(client):
    response = client.post("/api/3d/search", json={"query_model_id": 5})
    assert response.status_code == 404
    assert set(response.get_json()) == {"error"}


def test_route_requires_login(engine):
    client = make_client(engine, auth_decorators=[login_required])
    response = client.post("/api/3d/search", json={"query_model_id": 1000})
    assert response.status_code == 401
    assert "results" not in response.get_data(as_text=True)


def test_blueprint_name_differs_from_image_search(engine):
    assert create_search_3d_blueprint(engine).name != "cbir_search"
