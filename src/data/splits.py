"""Species-grouped folds for unseen-species evaluation.

Run from the project root, after src.data.visual_review:
    .venv\\Scripts\\python.exe -m src.data.splits

Reads  dataset/labels/reviewed_index.csv (eligible rows: proposed_include = True)
Writes dataset/splits/species_folds.csv  (image_id, species_folder, species, final_shape, fold)

Design (see docs/dataset/evaluation_design.md):
- A species is a group: all its images go to one fold, whatever their label.
  In Indic-Leaf each species folder is one capture session (one date, one
  background), so splitting a species would leak session cues into the test.
- K = 3 folds, because the minority classes have 3 species each: each fold
  holds out exactly one Lanceolate and one strong Cordate species.
- The assignment is written out by hand below (not random) so it can be read and
  checked; `check_assignment` enforces the rules.
- Species with only a few eligible images (Mirabilis, Epipremnum) are tested in
  the fold that would otherwise have the fewest images of their classes.
"""
from __future__ import annotations

import csv
from collections import Counter, defaultdict
from pathlib import Path

INDEX_CSV = Path("dataset/labels/reviewed_index.csv")
FINAL_CSV = Path("dataset/labels/final_labels.csv")   # written by src.data.apply_review
FOLDS_CSV = Path("dataset/splits/species_folds.csv")
CLASSES = ("Ovate", "Lanceolate", "Cordate")
K = 3

FOLD_OF_SPECIES = {
    # Lanceolate: one species per fold
    "15_ashokachettu": 0,
    "110_bamboo": 1,
    "41_mango": 2,
    # Cordate (strong): one species per fold
    "85_lipstic": 0,
    "106_indian_tulip": 1,
    "9_mandaram": 2,
    # Ovate: balanced by image count; fold 2 also takes the two partial species
    "42_acalypa": 0,
    "86_jasmine_arabian": 0,
    "53_paper_leaf": 1,
    "89_pink_paper": 1,
    "107_lantana": 2,
    "72_four_o_clock": 2,   # mostly Ovate, 3 Cordate
    "100_money_plant": 2,   # 5 Cordate, 2 Ovate
}


def labels_csv() -> Path:
    """The label file in force: final_labels.csv (AI labels + human review) once it exists,
    otherwise the AI-only reviewed_index.csv."""
    return FINAL_CSV if FINAL_CSV.exists() else INDEX_CSV


def eligible_rows(index_csv: Path | None = None) -> list[dict]:
    index_csv = Path(index_csv) if index_csv is not None else labels_csv()
    with index_csv.open(encoding="utf-8", newline="") as f:
        return [r for r in csv.DictReader(f) if r["proposed_include"] == "True"]


def check_assignment(rows: list[dict], fold_of: dict[str, int] = FOLD_OF_SPECIES, k: int = K) -> None:
    species = {r["species_folder"] for r in rows}
    missing = species - set(fold_of)
    if missing:
        raise ValueError(f"eligible species without a fold: {sorted(missing)}")
    if any(not 0 <= f < k for f in fold_of.values()):
        raise ValueError("fold number out of range")
    per_fold = defaultdict(Counter)
    for r in rows:
        per_fold[fold_of[r["species_folder"]]][r["final_shape"]] += 1
    for f in range(k):
        absent = [c for c in CLASSES if per_fold[f][c] == 0]
        if absent:
            raise ValueError(f"fold {f} has no test images for {absent}")


def build(rows: list[dict]) -> list[dict]:
    check_assignment(rows)
    return [{"image_id": r["image_id"], "species_folder": r["species_folder"], "species": r["species"],
             "final_shape": r["final_shape"], "confidence_level": r["confidence_level"],
             "mask_ok": r["mask_ok"], "fold": FOLD_OF_SPECIES[r["species_folder"]]} for r in rows]


def outer_split(folds: list[dict], test_fold: int) -> tuple[list[dict], list[dict]]:
    """Train on the other folds, test on `test_fold`."""
    train = [r for r in folds if int(r["fold"]) != test_fold]
    test = [r for r in folds if int(r["fold"]) == test_fold]
    return train, test


def inner_splits(train: list[dict]) -> list[tuple[list[dict], list[dict]]]:
    """Species-disjoint validation inside a training set: each remaining fold is the
    validation set once. Used only to choose the number of epochs/hyperparameters."""
    folds = sorted({int(r["fold"]) for r in train})
    return [([r for r in train if int(r["fold"]) != v], [r for r in train if int(r["fold"]) == v])
            for v in folds]


def main() -> None:
    folds = build(eligible_rows())
    FOLDS_CSV.parent.mkdir(parents=True, exist_ok=True)
    with FOLDS_CSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(folds[0]))
        w.writeheader()
        w.writerows(folds)
    table = defaultdict(Counter)
    for r in folds:
        table[int(r["fold"])][r["final_shape"]] += 1
    print(f"labels from {labels_csv()}")
    print(f"{len(folds)} eligible images -> {FOLDS_CSV}")
    for f in range(K):
        sp = sorted({r["species_folder"] for r in folds if int(r["fold"]) == f})
        print(f"fold {f}: " + ", ".join(f"{c} {table[f][c]}" for c in CLASSES)
              + f" | total {sum(table[f].values())} | {', '.join(sp)}")


if __name__ == "__main__":
    main()
