"""Download approved Indic-Leaf Level-0 species folders and write a manifest for them.

Run from the project root, for example:
    .venv\\Scripts\\python.exe -m src.data.fetch_level0 --index PATH\\leaf_names_relative.txt ^
        --manifest dataset\\raw\\indic_leaf_manifest_phase2.csv 41_mango 67_golden_trumphet

Safety rules built in:
- Only folders on APPROVED are accepted (each approval is recorded with its date).
- An existing file is never overwritten; the run stops instead.
- Each file is written to a .part file, fully decoded, and only then renamed.
- The manifest records source URL, bytes, SHA-256, format, mode, size and EXIF orientation.

Indic-Leaf declares no license: the images stay local and are never committed.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import re
import time
import urllib.request
from pathlib import Path

from PIL import Image

BASE_URL = "https://raw.githubusercontent.com/vamsidharmuthireddy/Indic-Leaf-Dataset/master/indic_leaf_dataset/"
RAW_DIR = Path("dataset/raw/indic_leaf")

# folder -> (metadata Leaf_Shape from leaf_attributes.json, approval note)
APPROVED = {
    "41_mango": ("Elliptical", "Phase 2, approved by the project owner on 2026-12-12"),
    "67_golden_trumphet": ("Elliptical", "Phase 2, approved by the project owner on 2026-12-12"),
}

FIELDS = ["path", "folder", "class", "bytes", "sha256", "format", "mode", "width", "height",
          "exif_orientation", "capture_date", "source_url", "batch"]


def level0_files(index: Path, folder: str) -> list[str]:
    names = []
    for line in index.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split("/")
        if len(parts) >= 4 and parts[1] == folder and parts[2] == "level_0":
            names.append(parts[3])
    return sorted(names)


def fetch(url: str, attempts: int = 3) -> bytes:
    for k in range(attempts):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except OSError:
            if k == attempts - 1:
                raise
            time.sleep(2 * (k + 1))
    raise AssertionError("unreachable")


def describe(data: bytes) -> dict:
    with Image.open(io.BytesIO(data)) as im:
        im.verify()
    with Image.open(io.BytesIO(data)) as im:
        im.load()
        return {"format": im.format, "mode": im.mode, "width": im.width, "height": im.height,
                "exif_orientation": im.getexif().get(0x0112, 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=Path, required=True, help="leaf_names_relative.txt from the Indic-Leaf repo")
    ap.add_argument("--manifest", type=Path, required=True, help="new manifest CSV to write (must not exist)")
    ap.add_argument("--batch", default="phase2")
    ap.add_argument("folders", nargs="+")
    args = ap.parse_args()

    bad = [f for f in args.folders if f not in APPROVED]
    if bad:
        raise SystemExit(f"not approved for download: {bad}")
    if args.manifest.exists():
        raise SystemExit(f"manifest already exists, refusing to overwrite: {args.manifest}")

    rows = []
    for folder in args.folders:
        names = level0_files(args.index, folder)
        if not names:
            raise SystemExit(f"no Level-0 files listed for {folder}")
        out_dir = RAW_DIR / folder / "level_0"
        clashes = [n for n in names if (out_dir / n).exists()]
        if clashes:
            raise SystemExit(f"{folder}: {len(clashes)} files already exist, refusing to overwrite")
        out_dir.mkdir(parents=True, exist_ok=True)
        for name in names:
            url = f"{BASE_URL}{folder}/level_0/{name}"
            data = fetch(url)
            info = describe(data)                      # raises if the image is corrupt
            target = out_dir / name
            part = target.with_suffix(target.suffix + ".part")
            part.write_bytes(data)
            part.rename(target)
            if hashlib.sha256(target.read_bytes()).digest() != hashlib.sha256(data).digest():
                raise SystemExit(f"write verification failed: {target}")
            m = re.match(r"IMG_(\d{8})_(\d{6})", name)
            rows.append({"path": f"{folder}/level_0/{name}", "folder": folder, "class": APPROVED[folder][0],
                         "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(), **info,
                         "capture_date": m.group(1) if m else "", "source_url": url, "batch": args.batch})
        print(f"{folder}: {len(names)} files", flush=True)

    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    with args.manifest.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} files, {sum(r['bytes'] for r in rows) / 1e6:.1f} MB -> {args.manifest}")


if __name__ == "__main__":
    main()
