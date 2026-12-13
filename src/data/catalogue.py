"""One list of every local Indic-Leaf image, from all download batches.

Sources (both read-only):
- dataset/interim/image_review.csv        the 825 Stage 1A images (human review sheet,
                                           never modified by code)
- dataset/raw/indic_leaf_manifest_phase2.csv   the 66 Phase 2 images

Image IDs follow the same rule in both batches: IL + 3-digit folder number +
"-" + position of the file in the sorted file names of its folder (01, 02, ...).

`write_combined_manifest` also writes dataset/raw/indic_leaf_manifest_all.csv:
the original manifest rows copied unchanged, then the Phase 2 rows, with a
`batch` and `source_url` column for every row. The original
indic_leaf_manifest.csv file itself is never rewritten.
"""
from __future__ import annotations

import csv
from pathlib import Path

REVIEW_CSV = Path("dataset/interim/image_review.csv")
MANIFEST_ORIGINAL = Path("dataset/raw/indic_leaf_manifest.csv")
MANIFEST_PHASE2 = Path("dataset/raw/indic_leaf_manifest_phase2.csv")
MANIFEST_ALL = Path("dataset/raw/indic_leaf_manifest_all.csv")
RAW_DIR = Path("dataset/raw/indic_leaf")
SOURCE_BASE = ("https://raw.githubusercontent.com/vamsidharmuthireddy/Indic-Leaf-Dataset/master/"
               "indic_leaf_dataset/")

# Scientific names for Phase 2 folders (from leaf_attributes.json).
PHASE2_SPECIES = {
    "41_mango": "Mangifera indica",
    "67_golden_trumphet": "Allamanda cathartica",
}

COLUMNS = ["image_id", "image_path", "species", "species_folder", "original_shape_label",
           "is_quarantined", "batch"]


def _read(path: Path, encoding: str = "utf-8") -> list[dict]:
    with path.open(encoding=encoding, newline="") as f:
        return list(csv.DictReader(f))


def load_images() -> list[dict]:
    """All images, Stage 1A first (in review-sheet order), then Phase 2."""
    rows = [{**{k: r[k] for k in COLUMNS[:-1]}, "batch": "stage1a"}
            for r in _read(REVIEW_CSV, "utf-8-sig")]
    if MANIFEST_PHASE2.exists():
        by_folder: dict[str, list[dict]] = {}
        for m in _read(MANIFEST_PHASE2):
            by_folder.setdefault(m["folder"], []).append(m)
        for folder, items in by_folder.items():
            items.sort(key=lambda m: m["path"].rsplit("/", 1)[1])
            for k, m in enumerate(items, 1):
                rows.append({
                    "image_id": f"IL{int(folder.split('_')[0]):03d}-{k:02d}",
                    "image_path": (RAW_DIR / m["path"]).as_posix(),
                    "species": PHASE2_SPECIES[folder],
                    "species_folder": folder,
                    "original_shape_label": m["class"],
                    "is_quarantined": "False",
                    "batch": m["batch"],
                })
    ids = [r["image_id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate image IDs across batches")
    return rows


def source_url(local_path: str) -> str:
    """Original repository URL; quarantined files keep their original folder in the URL."""
    rel = local_path.replace("\\", "/").split("dataset/raw/indic_leaf/", 1)[-1]
    rel = rel.removeprefix("_quarantine/")
    return SOURCE_BASE + rel


def write_combined_manifest() -> int:
    original = _read(MANIFEST_ORIGINAL)
    phase2 = _read(MANIFEST_PHASE2) if MANIFEST_PHASE2.exists() else []
    fields = list(original[0]) + ["source_url", "batch"]
    rows = [{**r, "source_url": source_url(r["path"]), "batch": "stage1a"} for r in original]
    rows += [{k: r[k] for k in fields} for r in phase2]
    with MANIFEST_ALL.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    return len(rows)


if __name__ == "__main__":
    n = write_combined_manifest()
    print(f"{len(load_images())} catalogued images; {n} rows -> {MANIFEST_ALL}")
