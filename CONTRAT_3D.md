# Contrat de données et API : recherche de modèles 3D (version 2)

**Projet** : VisualVault, mini-projet 2. Master IASD, groupe 4.
**Rôle** : ce fichier fixe ce que chaque membre livre aux autres (fonctions, fichiers, route). Il complète `CONTRAT.md`, qui reste valable pour la partie images.

**Règle principale** : chacun code librement à l'intérieur de ses fichiers, mais personne ne change un nom de fonction, un ordre de colonnes ou un format de ce contrat sans l'accord des deux autres.

**Changements de la version 2** (à valider par les trois membres) : nouvelle règle de remplissage dans `voxelize` (section 4), contrôle d'invariance précisé (section 10). Aucun nom de fonction, aucune colonne et aucun format ne change.

---

## 1. Décisions communes

| Sujet | Décision |
|---|---|
| Langage | Python, dans le dépôt existant `CBIR_Project` |
| Base d'exemples | 3D Pottery Benchmark, fichiers `.obj`, 5 à 7 classes |
| Classes proposées | Alabastron, Amphora, Hydria, Lekythos, Psykter (**à valider par les trois membres**) |
| Descripteurs retenus (par défaut) | Moments principaux, paramètres géométriques, valeurs propres du graphe |
| Descripteur de comparaison | Invariants de moments (testé, mais pas activé par défaut) |
| Grille de voxels | N = 64 (64 × 64 × 64), voxels cubiques |
| Requête | Un modèle choisi dans la base |
| Distance | Euclidienne pondérée, après z-score (section 7) |

**Pourquoi ces 5 classes**

- L'énoncé demande entre 5 et 7 sous-dossiers de modèles 3D pour le test.
- Ce sont les cinq classes que les auteurs de la base utilisent comme requêtes dans leur propre évaluation (<http://www.ipet.gr/~akoutsou/benchmark/>). Le choix est donc facile à justifier dans le rapport.

**Nombre de modèles par classe** (base téléchargée, 241 modèles au total)

| Alabastron | Amphora | Hydria | Lekythos | Psykter |
|---|---|---|---|---|
| 55 | 96 | 26 | 16 | 48 |

Toutes les classes ont plus de 10 modèles. Elles ne sont pas équilibrées : les résultats doivent toujours être donnés aussi **par classe**, sinon Amphora domine la moyenne générale.

**Hors périmètre** : retour de pertinence en 3D, recherche multi-étapes, clustering, R-tree, envoi d'un modèle par l'utilisateur. L'énoncé ne les demande pas.

**À ajouter à `requirements.txt`** : `trimesh`, `scipy`, `networkx`.

## 2. Qui possède quel fichier

Chaque fichier a un seul propriétaire. On ne modifie pas le fichier d'un autre, on lui demande.

| Membre 1 | Membre 2 | Membre 3 |
|---|---|---|
| `shape3d/loading.py` | `shape3d/voxelization.py` | `shape3d/skeleton.py` |
| `shape3d/normalization.py` | `shape3d/geometry.py` | `shape3d/graph.py` |
| `shape3d/moments.py` | `shape3d/pipeline.py` | `scripts/evaluate_3d.py` |
| `backend/services/search_3d.py` | `scripts/extract_features_3d.py` | `tests/test_3d_graph.py` |
| `backend/routes/search_3d_routes.py` | `backend/routes/models_3d.py` | |
| `tests/test_3d_moments.py` | `frontend/templates/` et `static/js/` (pages 3D) | |
| `tests/test_3d_search.py` | `tests/test_3d_pipeline.py` | |

- `shape3d/config.py` est écrit ensemble au début, puis n'est plus modifié sans accord.
- `backend/app.py`, `backend/config.py` et le menu (`site_navigation.html`) sont modifiés **par le membre 2 seulement**.
- On ne modifie pas `backend/cbir_config.py` : ses 172 dimensions concernent les images.

## 3. Fonctions à livrer

Les noms, les entrées et les sorties sont fixes.

```python
# ---------- Membre 1 ----------
load_mesh(path) -> trimesh.Trimesh
    # Réunit les parties du fichier en un seul maillage.
    # Lève ValueError si le fichier est vide ou illisible.

normalize(mesh) -> NormalizedModel(mesh, scale, volume)
    # mesh   : maillage normalisé (section 4)
    # scale  : facteur d'échelle appliqué
    # volume : volume du modèle AVANT mise à l'échelle

principal_moments(grid) -> ndarray (3,)      # grille du modèle NORMALISÉ
moment_invariants(grid) -> ndarray (3,)      # grille du modèle ORIGINAL

# ---------- Membre 2 ----------
voxelize(mesh, n=64) -> VoxelGrid(matrix, pitch, origin)
    # matrix : tableau booléen (n, n, n)
    # pitch  : côté d'un voxel
    # origin : coin de la grille (x, y, z)

geometric_parameters(model: NormalizedModel) -> ndarray (5,)

extract_all(path) -> ndarray (21,)           # appelle toutes les fonctions, dans l'ordre

# ---------- Membre 3 ----------
skeletonize_grid(grid) -> ndarray booléen (n, n, n)
graph_eigenvalues(skeleton) -> ndarray (10,)
```

**Ordre des appels dans `extract_all`** :

```python
mesh     = load_mesh(path)
model    = normalize(mesh)
grid_raw = voxelize(mesh)          # modèle original
grid     = voxelize(model.mesh)    # modèle normalisé

vector = np.concatenate([
    principal_moments(grid),
    geometric_parameters(model),
    graph_eigenvalues(skeletonize_grid(grid)),
    moment_invariants(grid_raw),
])
```

## 4. Étapes de préparation

### Voxelisation

Un voxel vaut 1 si la surface du modèle le touche. L'intérieur du modèle est ensuite rempli, **même si le vase est ouvert**.

**Règle** : un voxel vide est intérieur s'il rencontre un voxel plein dans au moins 5 des 6 directions (+x, −x, +y, −y, +z, −z).

**Pourquoi** : sur 241 modèles, 13 seulement sont des maillages fermés. Avec l'ancien remplissage (`binary_fill_holes`), 40 modèles devenaient pleins et 201 restaient creux, parfois dans la même classe. Les descripteurs mesuraient alors la qualité du fichier, pas la forme. Avec cette règle, les 241 modèles sont pleins.

`normalize` a besoin de `voxelize`. Pour que personne n'attende, cette **version de départ** est mise dans le dépôt dès le premier jour. Le membre 2 la reprend, la commente, la teste et l'améliore sans changer sa signature.

```python
from collections import namedtuple
import numpy as np
import trimesh

VoxelGrid = namedtuple("VoxelGrid", "matrix pitch origin")

def _fill_interior(matrix):
    blocked = np.zeros(matrix.shape, dtype=np.uint8)
    for axis in range(3):
        blocked += np.logical_or.accumulate(matrix, axis=axis)
        reverse = np.flip(matrix, axis=axis)
        blocked += np.flip(np.logical_or.accumulate(reverse, axis=axis), axis=axis)
    return matrix | (blocked >= 5)

def voxelize(mesh, n=64):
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
```

**Limite connue** : la règle dépend un peu de l'orientation pour les formes creusées, comme un anneau. Elle remplit une partie du creux autour du trou, mais pas le trou lui-même.

### Moments

Tous les moments sont calculés **sur les voxels**, pas sur le maillage : un fichier `.obj` peut avoir des trous, et son volume serait alors faux.

- Volume : `V = nombre de voxels pleins × pitch³`
- Moment centré : `μ_lmn = Σ (x − x̄)^l (y − ȳ)^m (z − z̄)^n × pitch³`

### Normalisation

1. **Position** : le centre de masse va à l'origine.
2. **Orientation** : les axes principaux sont alignés, avec `m_xx ≥ m_yy ≥ m_zz`.
3. **Taille** : le modèle est mis à l'échelle pour que son volume soit égal à 1, donc `scale = V^(-1/3)`.
4. **Sens des axes** : sur X puis Y, la plus grande étendue va du côté positif. Z est déduit par produit vectoriel, pour ne jamais créer une image miroir.

**Faire deux passages** : voxeliser et tourner une première fois, puis revoxeliser le modèle aligné pour calculer le volume et les axes définitifs. Avec un seul passage, nos essais donnent des écarts d'environ 11 % entre un vase et le même vase tourné, contre environ 5 % avec deux.

### Squelettisation

- Amincissement 3D avec `skimage.morphology.skeletonize` sur la grille normalisée.
- Les branches mortes de moins de 5 voxels sont supprimées (bruit).
- **Un squelette vide est un cas normal** : il arrive pour des formes simples et pleines, comme un cube, une sphère ou un vase sans anse. Il ne doit pas provoquer d'erreur.

## 5. Le vecteur : 21 colonnes, ordre fixe

| Bloc | Clé | Colonnes | Dim. | Responsable |
|---|---|---|---|---|
| Moments principaux | `principal_moments` | 0 à 2 | 3 | Membre 1 |
| Paramètres géométriques | `geometric_parameters` | 3 à 7 | 5 | Membre 2 |
| Valeurs propres du graphe | `graph_eigenvalues` | 8 à 17 | 10 | Membre 3 |
| Invariants de moments | `moment_invariants` | 18 à 20 | 3 | Membre 1 |

**Détail des colonnes**

- **0 à 2** : valeurs propres de la matrice des moments d'ordre 2 du modèle normalisé, en ordre décroissant.
- **3, 4** : rapports d'aspect `L1/L2` et `L2/L3`, avec `L1 ≥ L2 ≥ L3` les dimensions de la boîte du modèle normalisé.
- **5** : surface / volume du modèle normalisé. **6** : facteur d'échelle. **7** : volume d'origine.
- **8 à 17** : valeurs propres de la matrice d'adjacence, triées par valeur absolue décroissante (la positive d'abord en cas d'égalité). On garde les 10 premières et on complète avec des 0.
- **18 à 20** : `F1`, `F2`, `F3` (équations 3.7 à 3.9 de l'article), avec `I_lmn = μ_lmn / V^(5/3)`.

**Matrice d'adjacence du graphe**

Un nœud est une branche du squelette. Deux nœuds sont reliés si leurs branches se touchent.

- **loop** : branche qui fait partie d'un cycle.
- **line** : branche ouverte presque droite (distance entre ses extrémités / longueur ≥ 0,9).
- **curve** : les autres branches.

L'article dit que la valeur dépend du type de connexion, mais ne donne pas les nombres. **Notre choix** :

| | line | curve | loop |
|---|---|---|---|
| **line** | 1 | 1,5 | 2,5 |
| **curve** | 1,5 | 2 | 3 |
| **loop** | 2,5 | 3 | 4 |

La diagonale et les paires non reliées valent 0. Un graphe vide ou à un seul nœud donne donc un vecteur de zéros, ce qui est accepté. Ce cas peut être fréquent pour les classes sans anse : le compter et le dire dans le rapport.

Ces choix (N = 64, règle de remplissage, deux passages, 5 voxels, seuil 0,9, valeurs du tableau, K = 10) sont **les nôtres** et doivent être signalés comme tels dans le rapport.

## 6. Fichiers de données

```text
features/3d/
├── descriptors_3d_raw.npy     matrice (M, 21), float64, valeurs BRUTES
└── mapping_3d.json            une entrée par ligne, dans le même ordre

image_storage/models3d/
├── Amphora/                   un dossier par classe : .obj et miniature .jpg
└── ...
```

Exemple d'une entrée de `mapping_3d.json` :

```json
{"index": 0, "model_id": 1, "filename": "exemple.obj", "category": "Amphora",
 "path": "Amphora/exemple.obj", "thumbnail": "Amphora/exemple.jpg"}
```

- `index` est la ligne dans la matrice. `model_id` commence à 1, est unique et ne change pas.
- Les chemins sont relatifs à `image_storage/models3d/`. `thumbnail` vaut `null` s'il n'y a pas de miniature.
- Jamais de NaN ni d'infini. Si un modèle est illisible, il est **exclu** de la matrice et du mapping, et noté dans `features/3d/errors.log`.
- Ces deux dossiers sont déjà ignorés par Git. Le membre 2 partage les fichiers par Drive. Tout le monde utilise le même lot.
- Variables de configuration : `FEATURES_3D_FOLDER` et `MODELS_3D_FOLDER`, avec les deux dossiers ci-dessus par défaut.

## 7. Distance et recherche (membre 1)

**Préparation de la matrice, dans cet ordre**

1. `log10` sur les colonnes 6 et 7 (facteur d'échelle et volume), car leurs valeurs peuvent varier énormément d'un modèle à l'autre.
2. z-score par colonne, avec `fit_normalizer` et `transform` de `backend/services/normalization.py`.

**Distance** : équation 4.3 de l'article. Comme `weighted_distances` de `backend/services/search.py`, on divise par la somme des poids, ce qui ne change pas le classement :

```
d(q, x) = sqrt( Σ w_i (q_i − x_i)² / Σ w_i )
```

**Poids** : `w_i = 1 / (nombre de colonnes du bloc)` si le descripteur est activé, sinon 0.

**Justification à mettre dans le rapport** : le z-score donne la même échelle à toutes les colonnes. Le poids par bloc donne la même importance à chaque descripteur. Sans lui, les 10 valeurs propres pèseraient plus que les 3 moments.

**Similarité affichée** : équation 4.4, `s = 1 − d / d_max`, avec `d_max` la plus grande distance entre deux modèles de la base pour les mêmes descripteurs.

**Index** : la matrice normalisée est chargée en mémoire au démarrage, puis parcourue entièrement. C'est une indexation simple, suffisante pour environ mille modèles.

**Fonction partagée avec le membre 3** :

```python
engine = load_engine_3d(features_dir)
engine.search(model_id, descriptors=None, scope=10, exclude_query=True)
    # -> liste de dictionnaires, du plus proche au plus éloigné
    # descriptors=None utilise les 3 descripteurs par défaut
```

## 8. API

### `POST /api/3d/search` (connexion obligatoire)

```json
{"query_model_id": 1, "scope": 10,
 "descriptors": ["principal_moments", "geometric_parameters", "graph_eigenvalues"]}
```

| Champ | Type | Obligatoire | Détail |
|---|---|---|---|
| `query_model_id` | entier | oui | un `model_id` du mapping |
| `scope` | entier | non | de 1 à 100, défaut 10 |
| `descriptors` | liste | non | clés de la section 5, défaut : les 3 retenus |

La requête n'apparaît jamais dans ses propres résultats.

Réponse 200 (valeurs d'illustration) :

```json
{"query_model_id": 1,
 "descriptors": ["principal_moments", "geometric_parameters", "graph_eigenvalues"],
 "results": [{"rank": 1, "model_id": 12, "filename": "autre.obj", "category": "Amphora",
              "distance": 0.31, "similarity": 0.94}]}
```

Erreurs, au format `{"error": "message"}` :

| Code | Cas |
|---|---|
| 400 | JSON invalide, `scope` hors limites, liste de descripteurs vide ou nom inconnu |
| 404 | `query_model_id` inconnu |

### Intégration (membre 2, dans `app.py`)

```python
engine_3d = load_engine_3d(app.config["FEATURES_3D_FOLDER"])
app.register_blueprint(create_search_3d_blueprint(engine_3d, auth_decorators=[login_required]),
                       url_prefix="/api/3d")
```

Si les fichiers 3D sont absents, l'application démarre quand même et la partie images continue de marcher.

### Pages (membre 2)

| Page | Contenu |
|---|---|
| `/modeles-3d/` | Liste des modèles, avec filtre par classe |
| `/modeles-3d/<model_id>` | Les 4 descripteurs du modèle, en valeurs brutes |
| `/modeles-3d/recherche/<model_id>` | Choix des descripteurs, puis résultats : miniature, classe, distance |

## 9. Évaluation (membre 3)

- **Requêtes** : chaque modèle des classes retenues, à tour de rôle.
- **Pertinent** : un modèle de la **même classe** que la requête. La requête est exclue.
- **Mesures** : Precision@10, Recall@10, courbe précision-rappel et mAP, en moyenne générale et par classe.

| Test | Descripteurs |
|---|---|
| 1 à 4 | Chaque descripteur seul |
| 5 | Les 3 retenus |
| 6 | Les 4 ensemble |

Sorties dans `results_3d/` : `metrics.csv` et les courbes en `.png`.

## 10. Contrôles avant de livrer

| Contrôle | Responsable |
|---|---|
| Un modèle tourné, déplacé ou agrandi garde ses moments principaux et ses invariants à moins de 10 % près. Exception connue : les invariants d'un anneau | Membre 1 |
| Une boîte 3 × 2 × 1 donne les rapports d'aspect 1,5 et 2 | Membre 2 |
| Un anneau donne une seule branche de type `loop` | Membre 3 |
| La matrice a 21 colonnes, aucun NaN, et autant de lignes que le mapping | Membre 2 |
| Les tests de la partie images passent toujours (`python -m pytest -q`) | Tous, avant chaque fusion |

**Mesures sur la vraie base** (50 modèles transformés au hasard, écart en %)

| | Médiane | 95e centile | Maximum | Modèles à plus de 10 % |
|---|---|---|---|---|
| Moments principaux | 0,26 | 1,24 | 6,9 | 0 |
| F1 | 0,57 | 4,59 | 12,5 | 1 |
| F2 | 0,70 | 3,95 | 23,9 | 2 |
| F3 | 0,85 | 4,24 | 33,9 | 2 |

## 11. Travailler sans s'attendre

| En attendant… | Utiliser |
|---|---|
| la vraie matrice (membres 1 et 3) | une matrice aléatoire (60, 21) et un faux mapping de 5 classes |
| la route de recherche (membre 2) | l'exemple de réponse JSON de la section 8 |
| la grille normalisée (membre 3) | des formes simples : `trimesh.creation.torus`, `cylinder`, `box` |

**Git** : une branche par membre (`3d/membre1`, `3d/membre2`, `3d/membre3`), puis une pull request relue par un autre membre.

**Modifier ce contrat** : proposer le changement au groupe, obtenir l'accord des trois, mettre à jour ce fichier le jour même et augmenter le numéro de version.
