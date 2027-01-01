"""Évalue la recherche de modèles 3D (CONTRAT_3D.md, sections 7 et 9).

Chaque modèle de la base sert de requête, et il est exclu de ses résultats. Un
résultat est pertinent s'il est de la même classe que la requête.

Produit dans le dossier de sortie (par défaut results_3d/) :
    metrics.csv                      Precision@10, Recall@10 et mAP par test et par classe
    precision_rappel_generale.png    courbes précision-rappel, toutes requêtes
    precision_rappel_<classe>.png    les mêmes courbes pour chaque classe

Usage :
    python scripts/evaluate_3d.py
    python scripts/evaluate_3d.py --features features/3d --out results_3d
"""
import argparse
import csv
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # dessine dans des fichiers, sans ouvrir de fenêtre
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.services.evaluation import average_precision  # noqa: E402
from backend.services.search import search  # noqa: E402
from backend.services.search_3d import block_weights, load_engine_3d  # noqa: E402
from shape3d import config  # noqa: E402

K = 10                                        # Precision@10 et Recall@10
RECALL_LEVELS = np.linspace(0, 1, 11)         # 0 %, 10 %, ... 100 % de rappel
SEED = 42                                     # pour départager les ex æquo
GENERAL = "GENERALE"

# Les 6 tests de la section 9 : (numéro, nom, descripteurs activés)
TESTS = (
    (1, "Moments principaux", ("principal_moments",)),
    (2, "Paramètres géométriques", ("geometric_parameters",)),
    (3, "Valeurs propres du graphe", ("graph_eigenvalues",)),
    (4, "Invariants de moments", ("moment_invariants",)),
    (5, "Les 3 retenus", config.DEFAULT_DESCRIPTORS),
    (6, "Les 4 ensemble", tuple(config.BLOCKS)),
)


# ---------- Mesures sur un classement ----------
# `rel` : un booléen par résultat du classement COMPLET, du plus proche au plus
# éloigné ; True si le résultat est de la même classe que la requête.

def precision_at(rel, k=K):
    """Part de résultats pertinents parmi les k premiers."""
    return float(np.sum(rel[:k]) / k)


def recall_at(rel, k=K):
    """Part des modèles pertinents de la base retrouvés dans les k premiers."""
    return float(np.sum(rel[:k]) / np.sum(rel))


def interpolated_precision(rel):
    """Précision à chacun des 11 niveaux de rappel (interpolation classique).

    À un niveau de rappel r, on garde la meilleure précision obtenue à un rappel
    d'au moins r. Cela permet de faire la moyenne de requêtes dont les classes
    n'ont pas la même taille.
    """
    hits = np.cumsum(rel)
    precision = hits / np.arange(1, len(rel) + 1)
    recall = hits / hits[-1]
    return np.array([precision[recall >= level - 1e-12].max() for level in RECALL_LEVELS])


# ---------- Classement et évaluation ----------

def rank_all(engine, row, descriptors, rng):
    """Lignes de toute la base, de la plus proche à la plus éloignée de `row`.

    La requête est exclue. Même distance que engine.search, mais sans limite de
    100 résultats. Les modèles à égale distance sont départagés au hasard : sinon
    l'ordre du mapping, rangé par classe, fausserait les mesures.
    """
    shuffled = rng.permutation(len(engine.X))
    position = int(np.flatnonzero(shuffled == row)[0])
    order, _ = search(
        engine.X[row], engine.X[shuffled], scope=len(engine.X) - 1,
        exclude_index=position, weights=block_weights(descriptors),
    )
    return shuffled[order]


def evaluate(engine, seed=SEED):
    """Lance les 6 tests. Retourne (lignes du CSV, courbes).

    courbes[classe][numéro du test] = précision aux 11 niveaux de rappel.
    La moyenne GENERALE porte sur toutes les requêtes : une grande classe y pèse
    donc plus qu'une petite, d'où le détail par classe.
    """
    labels = np.array([entry["category"] for entry in engine.mapping])
    names, counts = np.unique(labels, return_counts=True)
    sizes = {str(name): int(count) for name, count in zip(names, counts)}
    alone = [name for name, count in sizes.items() if count < 2]
    if alone:
        raise ValueError(f"Il faut au moins 2 modèles par classe, pas assez pour : {alone}")

    # Précision attendue d'un classement au hasard, pour chaque requête
    chance = np.array([(sizes[label] - 1) / (len(labels) - 1) for label in labels])

    rows, curves = [], {}
    for number, name, descriptors in TESTS:
        rng = np.random.default_rng(seed)
        measures, curve = [], []
        for row in range(len(labels)):
            rel = labels[rank_all(engine, row, descriptors, rng)] == labels[row]
            measures.append((precision_at(rel), recall_at(rel), average_precision(rel)))
            curve.append(interpolated_precision(rel))
        measures, curve = np.array(measures), np.array(curve)

        for category in (GENERAL, *sizes):
            mask = np.ones(len(labels), bool) if category == GENERAL else labels == category
            precision, recall, mean_ap = measures[mask].mean(axis=0)
            rows.append({
                "test": number, "descripteurs": name, "classe": category,
                "n_requetes": int(mask.sum()), "precision_10": round(float(precision), 4),
                "recall_10": round(float(recall), 4), "map": round(float(mean_ap), 4),
                "precision_hasard": round(float(chance[mask].mean()), 4),
            })
            curves.setdefault(category, {})[number] = curve[mask].mean(axis=0)
    return rows, curves


# ---------- Sorties ----------

# Une couleur et un style de trait par test : lisible aussi en noir et blanc.
STYLES = (("#257de0", "-"), ("#f47230", "--"), ("#00b894", "-."),
          ("#f2a600", ":"), ("#ee7fac", "-"), ("#008a17", "--"))
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def plot_curves(category, curves, rows, path, note=""):
    """Dessine les 6 courbes précision-rappel d'une classe (ou la moyenne générale)."""
    fig, ax = plt.subplots(figsize=(8, 6), dpi=150)
    own_rows = {row["test"]: row for row in rows if row["classe"] == category}
    for (number, name, _), (color, style) in zip(TESTS, STYLES):
        ax.plot(RECALL_LEVELS, curves[number], color=color, linestyle=style, linewidth=2,
                marker="o", markersize=4,
                label=f"{number}. {name} (mAP {own_rows[number]['map']:.2f})")
    chance = own_rows[1]["precision_hasard"]
    ax.axhline(chance, color=INK2, linewidth=1, linestyle=(0, (1, 3)),
               label=f"Hasard ({chance:.2f})")

    title = "toutes les requêtes" if category == GENERAL else f"classe {category}"
    title = f"Précision-rappel, {title} ({own_rows[1]['n_requetes']} requêtes)"
    ax.set_title(f"{note}\n{title}" if note else title, loc="left", color=INK, fontsize=11)
    ax.set_xlabel("Rappel", color=INK2)
    ax.set_ylabel("Précision (interpolée)", color=INK2)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(0, 1.02)
    ax.grid(color=GRID)
    ax.tick_params(colors=INK2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False,
              fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def run(features_dir, out_dir, note=""):
    """Évalue la base de `features_dir` et écrit les fichiers dans `out_dir`."""
    rows, curves = evaluate(load_engine_3d(features_dir))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with (out_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]) + (["note"] if note else []))
        writer.writeheader()
        writer.writerows(dict(row, note=note) if note else row for row in rows)

    for category, by_test in curves.items():
        name = "generale" if category == GENERAL else re.sub(r"[^\w-]+", "_", category)
        plot_curves(category, by_test, rows, out_dir / f"precision_rappel_{name}.png", note)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--features", type=Path, default=config.FEATURES_3D_FOLDER,
                        help="dossier de descriptors_3d_raw.npy et mapping_3d.json")
    parser.add_argument("--out", type=Path, default=config.ROOT_DIR / "results_3d",
                        help="dossier des résultats")
    parser.add_argument("--note", default="",
                        help="texte ajouté au CSV et aux figures, par ex. RÉSULTATS FICTIFS")
    args = parser.parse_args(argv)

    rows = run(args.features, args.out, args.note)
    print(f"{'test':4s} {'descripteurs':27s} {'P@10':>6s} {'R@10':>6s} {'mAP':>6s}")
    for row in rows:
        if row["classe"] == GENERAL:
            print(f"{row['test']:<4d} {row['descripteurs']:27s} {row['precision_10']:6.3f} "
                  f"{row['recall_10']:6.3f} {row['map']:6.3f}")
    print(f"Résultats écrits dans {args.out}")


if __name__ == "__main__":
    main()
