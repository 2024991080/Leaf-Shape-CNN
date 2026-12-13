"""Measure every Level-0 image and draw QC sheets for visual review.

Run from the project root:
    .venv\\Scripts\\python.exe -m src.data.auto_review

Reads (never writes):  every image listed by src.data.catalogue (all download batches)
Writes:                dataset/interim/auto_review/measurements.csv
                       dataset/interim/auto_review/qc_sheets/<folder>.jpg
"""
from __future__ import annotations

import csv
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .catalogue import load_images
from .leaf_mask import largest_contour, segment_leaf
from .morphometrics import measure_leaf, rule_based_shape

OUT_DIR = Path("dataset/interim/auto_review")
TILE = 220


def analyse(row: dict) -> dict:
    image = cv2.imread(row["image_path"], cv2.IMREAD_COLOR)
    if image is None:
        return {**row, "error": "unreadable"}
    seg = segment_leaf(image)
    m = measure_leaf(seg.mask)
    shape, reason = rule_based_shape(m)
    if seg.touches_border:
        reason += "; outline touches image border"
    if seg.area_fraction < 0.01:
        shape, reason = "Uncertain", f"leaf covers only {seg.area_fraction:.1%} of the frame"
    out = {
        "image_id": row["image_id"], "species_folder": row["species_folder"],
        "original_shape_label": row["original_shape_label"], "is_quarantined": row["is_quarantined"],
        "area_fraction": round(seg.area_fraction, 4), "touches_border": seg.touches_border,
        "components": seg.components, "rule_shape": shape, "rule_reason": reason, "error": "",
    }
    if m is not None:
        out.update({k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.as_dict().items()})
    return out


def draw_tile(row: dict, result: dict) -> np.ndarray:
    """Thumbnail with the detected outline (green) and the key measurements underneath."""
    image = cv2.imread(row["image_path"], cv2.IMREAD_COLOR)
    seg = segment_leaf(image)
    small = cv2.resize(image, (seg.mask.shape[1], seg.mask.shape[0]), interpolation=cv2.INTER_AREA)
    contour = largest_contour(seg.mask)
    if contour is not None:
        cv2.drawContours(small, [contour], -1, (0, 220, 0), 2)
    h, w = small.shape[:2]
    s = (TILE - 4) / max(h, w)
    thumb = cv2.resize(small, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    tile = np.full((TILE + 44, TILE, 3), 255, np.uint8)
    y0, x0 = (TILE - thumb.shape[0]) // 2, (TILE - thumb.shape[1]) // 2
    tile[y0:y0 + thumb.shape[0], x0:x0 + thumb.shape[1]] = thumb
    font = cv2.FONT_HERSHEY_SIMPLEX
    ar = result.get("aspect_ratio", float("nan"))
    pos = result.get("widest_offset", float("nan"))
    notch = result.get("end_notch_ratio", 0.0)
    cv2.putText(tile, f"{row['image_id']}  {result['rule_shape']}", (3, TILE + 14), font, 0.42, (0, 0, 0), 1)
    cv2.putText(tile, f"AR {ar:.1f} off {pos:.2f} notch {notch:.2f}",
                (3, TILE + 32), font, 0.38, (60, 60, 60), 1)
    return tile


def make_sheet(folder: str, rows: list[dict], results: dict) -> None:
    tiles = [draw_tile(r, results[r["image_id"]]) for r in rows]
    cols = 6
    th, tw = tiles[0].shape[:2]
    nrows = math.ceil(len(tiles) / cols)
    sheet = np.full((30 + nrows * th, cols * tw, 3), 255, np.uint8)
    title = (f"{folder} | {rows[0]['species']} | original label {rows[0]['original_shape_label']}"
             f"{' | QUARANTINE' if rows[0]['is_quarantined'] == 'True' else ''} | green = detected outline")
    cv2.putText(sheet, title, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        sheet[30 + r * th:30 + (r + 1) * th, c * tw:(c + 1) * tw] = t
    cv2.imwrite(str(OUT_DIR / "qc_sheets" / f"{folder}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])


def main() -> None:
    start = time.time()
    rows = load_images()
    (OUT_DIR / "qc_sheets").mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=8) as pool:
        results_list = list(pool.map(analyse, rows, chunksize=8))
    results = {r["image_id"]: r for r in results_list}

    fields = list(dict.fromkeys(k for r in results_list for k in r))
    with (OUT_DIR / "measurements.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results_list)

    by_folder: dict[str, list[dict]] = {}
    for r in rows:
        by_folder.setdefault(r["species_folder"], []).append(r)
    with ProcessPoolExecutor(max_workers=8) as pool:
        list(pool.map(make_sheet, by_folder.keys(), by_folder.values(), [results] * len(by_folder)))
    print(f"measured {len(results_list)} images, {len(by_folder)} QC sheets, {time.time() - start:.1f} s")


if __name__ == "__main__":
    main()
