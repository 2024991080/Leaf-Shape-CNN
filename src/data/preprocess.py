"""Turn raw leaf photos into square network inputs without distorting leaf proportions.

Run from the project root:
    .venv\\Scripts\\python.exe -m src.data.preprocess            (default 128 px, all variants)
    .venv\\Scripts\\python.exe -m src.data.preprocess --size 96

Steps for each image (raw files are only read):
1. Load with OpenCV, which applies the EXIF orientation tag (26 Phase 2 photos carry one).
2. Segment the leaf (src.data.leaf_mask) and take the bounding box of the leaf outline.
3. Enlarge the box by a margin of 15 % of its long side on every side, so a mask
   that misses part of the blade does not crop the leaf itself.
4. Grow the short side of the box to make it square, taking real paper from the
   photo. (Padding a narrow crop instead leaves a visible seam whose position
   depends on the leaf's aspect ratio: a shortcut a CNN could learn instead of shape.)
5. Only where the square runs past the photo edge, continue the paper by mirroring
   the photo at its edge (colour, grayscale) or pad with black (silhouette).
6. Resize the square to size x size: one scale factor for both axes, so the
   leaf keeps its proportions.

Variants written to dataset/processed/<variant>_<size>/<image_id>.png:
    color       3 channels, RGB order in the PNG
    gray        1 channel
    silhouette  1 channel, leaf = 255, background = 0 (from the mask; only
                trustworthy where reviewed_index says mask_ok = True)

dataset/processed/ is ignored by Git: processed images are derived from the
unlicensed raw photos and stay local, like the raw photos themselves.
"""
from __future__ import annotations

import argparse
import csv
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .leaf_mask import largest_contour, segment_leaf

INDEX_CSV = Path("dataset/labels/reviewed_index.csv")
OUT_ROOT = Path("dataset/processed")
VARIANTS = ("color", "gray", "silhouette")
MARGIN = 0.15


def load_image(path: str | Path) -> np.ndarray:
    """BGR image, upright (OpenCV applies the EXIF orientation by default)."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return image


def full_res_mask(image: np.ndarray) -> np.ndarray:
    seg = segment_leaf(image)
    mask = np.zeros_like(seg.mask)
    contour = largest_contour(seg.mask)
    if contour is not None:
        cv2.drawContours(mask, [contour], -1, 255, cv2.FILLED)
    return cv2.resize(mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)


def crop_box(mask: np.ndarray, margin: float = MARGIN) -> tuple[int, int, int, int]:
    """(x0, y0, x1, y1) around the leaf, enlarged by `margin` of the long side; whole image if empty."""
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return 0, 0, w, h
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    pad = int(round(margin * max(x1 - x0, y1 - y0)))
    return max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad)


def square_box(box: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    """Grow the short side of (x0, y0, x1, y1) symmetrically to make it square (may leave the image)."""
    x0, y0, x1, y1 = box
    side = max(x1 - x0, y1 - y0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    nx0, ny0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    return nx0, ny0, nx0 + side, ny0 + side


def cut_square(image: np.ndarray, box: tuple[int, int, int, int], fill=None) -> np.ndarray:
    """Crop a square box. Parts outside the image are filled with `fill`, or, when
    fill is None, by mirroring the image at its edge so the paper continues without a seam."""
    x0, y0, x1, y1 = box
    h, w = image.shape[:2]
    top, left = max(0, -y0), max(0, -x0)
    bottom, right = max(0, y1 - h), max(0, x1 - w)
    if fill is None:
        # Mirroring cannot reach further than the image itself; fall back to replicate beyond that.
        border = cv2.BORDER_REFLECT_101 if max(top, bottom) < h and max(left, right) < w else cv2.BORDER_REPLICATE
        padded = cv2.copyMakeBorder(image, top, bottom, left, right, border)
    else:
        value = fill if isinstance(fill, (tuple, list)) else (fill,)
        padded = cv2.copyMakeBorder(image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=value)
    return padded[y0 + top:y1 + top, x0 + left:x1 + left]


def background_colour(image: np.ndarray, mask: np.ndarray) -> tuple[int, ...]:
    """Median colour of the pixels outside the leaf (the paper)."""
    outside = image[mask == 0]
    if len(outside) == 0:
        return tuple(int(v) for v in np.median(image.reshape(-1, image.shape[-1]), axis=0))
    return tuple(int(v) for v in np.median(outside, axis=0))


def letterbox(image: np.ndarray, size: int, fill) -> np.ndarray:
    """Scale the long side to `size` with one factor for both axes, then pad to size x size."""
    h, w = image.shape[:2]
    scale = size / max(h, w)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(image, (nw, nh), interpolation=interp)
    shape = (size, size) + image.shape[2:]
    canvas = np.empty(shape, image.dtype)
    canvas[...] = fill
    y0, x0 = (size - nh) // 2, (size - nw) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = resized
    return canvas


def process(image: np.ndarray, size: int) -> dict[str, np.ndarray]:
    mask = full_res_mask(image)
    box = square_box(crop_box(mask))
    bg = background_colour(image, mask)
    crop = cut_square(image, box)          # mirrored paper beyond the photo edge
    crop_mask = cut_square(mask, box, 0)   # silhouette: background stays black
    color = letterbox(crop, size, bg)
    gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
    sil = letterbox(crop_mask, size, 0)
    sil = np.where(sil >= 128, 255, 0).astype(np.uint8)
    return {"color": color, "gray": gray, "silhouette": sil}


def _work(args: tuple[dict, int]) -> dict:
    row, size = args
    out = process(load_image(row["image_path"]), size)
    for name, img in out.items():
        path = OUT_ROOT / f"{name}_{size}" / f"{row['image_id']}.png"
        cv2.imwrite(str(path), img)   # BGR array -> PNG stored as RGB, as OpenCV does
    return {"image_id": row["image_id"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=128)
    args = ap.parse_args()
    with INDEX_CSV.open(encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["is_quarantined"] == "False"]
    for v in VARIANTS:
        (OUT_ROOT / f"{v}_{args.size}").mkdir(parents=True, exist_ok=True)
    start = time.time()
    with ProcessPoolExecutor(max_workers=8) as pool:
        done = list(pool.map(_work, [(r, args.size) for r in rows], chunksize=8))
    print(f"{len(done)} images x {len(VARIANTS)} variants at {args.size} px -> {OUT_ROOT} "
          f"({time.time() - start:.1f} s)")


if __name__ == "__main__":
    main()
