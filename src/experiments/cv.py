"""Part 5: species-grouped cross-validation of both architectures.

Follows docs/dataset/evaluation_design.md exactly. For every architecture, every outer
test fold k (0, 1, 2) and every seed:

    1. Inner runs: for each of the two training folds v, train on the other training
       fold and validate on v for `max_epochs` epochs.
    2. Choose the number of epochs from the inner validation curves only: the epoch with
       the highest mean validation balanced accuracy (averaged over both inner runs and
       all seeds, smoothed over 3 epochs; ties -> fewer epochs).
    3. Final run: train on both training folds for that many epochs.
    4. Test once on fold k, whose species the model has never seen.

The test fold's images are in memory with the rest, but they are first touched in step 4,
after every training decision has been made. `run_outer_fold` is written so this can be
read off the code: the test indices are used in exactly one line.

Several seeds are run because a single training run on ~230 images is noisy; results are
reported as mean and spread over seeds and folds.

Label safety: the runner checks `human_verified` in the label file in force
(dataset/labels/final_labels.csv after src.data.apply_review, else reviewed_index.csv) for
every image it uses. If any are unverified it stops, unless --allow-unverified is given,
in which case summary.json records the run as provisional.

Command line (from the project root):
    .venv\\Scripts\\python.exe -m src.experiments.cv --name main_color --variant color
Outputs in results/<name>/:
    summary.json      settings, label status, chosen epochs, metrics per arch/fold/seed
    predictions.csv   one row per test image per arch and seed (probabilities included)
    histories.json    every inner and final training curve (for learning curves)
    models/           final weights per arch/fold/seed (*.pt, ignored by Git)
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from src.data.splits import CLASSES, labels_csv
from src.evaluation import metrics
from src.models import cnns
from src.training import data, train


def smooth(curve: np.ndarray, width: int = 3) -> np.ndarray:
    """Centred moving average; at the ends, the average of the points that exist."""
    if width <= 1:
        return curve.astype(float)
    kernel = np.ones(width)
    num = np.convolve(curve, kernel, mode="same")
    den = np.convolve(np.ones_like(curve, dtype=float), kernel, mode="same")
    return num / den


def choose_epochs(inner_histories: list[list[dict]], width: int = 3) -> int:
    """Epoch (1-based) with the best smoothed mean validation balanced accuracy.
    np.argmax returns the first maximum, so ties go to the smaller epoch count."""
    curves = np.array([[row["val_bal_acc"] for row in h] for h in inner_histories])
    # round first: 2.1/3 and 1.4/2 differ in the last bit, which must not break a tie
    return int(np.argmax(np.round(smooth(curves.mean(axis=0), width), 9))) + 1


def label_status(rows: list[dict], index_csv: Path | None = None) -> dict:
    """Count how many of `rows` are human-verified in the label file in force."""
    index_csv = Path(index_csv) if index_csv is not None else labels_csv()
    with index_csv.open(encoding="utf-8", newline="") as f:
        verified = {r["image_id"]: r["human_verified"] == "True" for r in csv.DictReader(f)}
    n_ok = sum(verified.get(r["image_id"], False) for r in rows)
    return {"images": len(rows), "human_verified": n_ok, "all_verified": n_ok == len(rows)}


def run_outer_fold(arch, x, y, rows, test_fold, seeds, max_epochs, *, in_channels, jitter,
                   train_kw=None, log=print):
    train_kw = train_kw or {}
    folds = np.array([int(r["fold"]) for r in rows])
    train_idx = np.flatnonzero(folds != test_fold)
    test_idx = np.flatnonzero(folds == test_fold)
    train_folds = sorted(set(folds[train_idx].tolist()))
    quiet = lambda *_: None
    fit = lambda tr, va, epochs, seed: train.fit(
        arch, x[tr], y[tr], *((x[va], y[va]) if va is not None else (None, None)),
        in_channels=in_channels, jitter=jitter, epochs=epochs, seed=seed, log=quiet, **train_kw)

    # 1. inner runs (training folds only)
    inner = []
    for seed in seeds:
        for v in train_folds:
            tr = train_idx[folds[train_idx] != v]
            va = train_idx[folds[train_idx] == v]
            hist = fit(tr, va, max_epochs, seed)[2]
            inner.append({"seed": seed, "val_fold": v, "history": hist})
            log(f"  {arch} test {test_fold} seed {seed} inner val {v}: "
                f"best val bal_acc {max(h['val_bal_acc'] for h in hist):.3f}")

    # 2. choose epochs from the inner validation curves only
    epochs = choose_epochs([r["history"] for r in inner])
    log(f"  {arch} test {test_fold}: chosen epochs = {epochs}")

    # 3. final runs on both training folds, 4. one test evaluation each
    finals, predictions, models = [], [], {}
    for seed in seeds:
        model, norm, hist = fit(train_idx, None, epochs, seed)
        _, cm, probs = train.evaluate(model, x[test_idx], y[test_idx], norm)  # the only use of the test fold
        finals.append({"seed": seed, "history": hist, "test": train.summary(cm), "test_cm": cm.tolist()})
        models[seed] = {"state_dict": model.state_dict(), "normaliser": norm.state()}
        for i, p in zip(test_idx, probs.numpy()):
            r = rows[i]
            predictions.append({
                "arch": arch, "seed": seed, "test_fold": test_fold, "image_id": r["image_id"],
                "species_folder": r["species_folder"], "species": r["species"],
                "mask_ok": r.get("mask_ok", ""), "confidence_level": r.get("confidence_level", ""),
                "true": CLASSES[int(y[i])], "pred": CLASSES[int(p.argmax())],
                **{f"p_{c}": round(float(v), 6) for c, v in zip(CLASSES, p)}})
        log(f"  {arch} test {test_fold} seed {seed}: test bal_acc {finals[-1]['test']['bal_acc']:.3f}")
    return {"arch": arch, "test_fold": test_fold, "chosen_epochs": epochs, "inner": inner,
            "finals": finals, "predictions": predictions, "models": models}


def run(archs, x, y, rows, seeds, max_epochs, *, in_channels, jitter, train_kw=None, log=print):
    out = []
    for arch in archs:
        for k in sorted({int(r["fold"]) for r in rows}):
            t0 = time.perf_counter()
            out.append(run_outer_fold(arch, x, y, rows, k, seeds, max_epochs, in_channels=in_channels,
                                      jitter=jitter, train_kw=train_kw, log=log))
            log(f"{arch} fold {k} done in {time.perf_counter() - t0:.0f} s")
    return out


def save(results: list[dict], out_dir: Path, settings: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    preds = [p for r in results for p in r["predictions"]]
    with (out_dir / "predictions.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(preds[0]))
        w.writeheader()
        w.writerows(preds)
    summary = {**settings, "folds": [
        {"arch": r["arch"], "test_fold": r["test_fold"], "chosen_epochs": r["chosen_epochs"],
         "per_seed": [{"seed": f["seed"], **f["test"], "test_cm": f["test_cm"]} for f in r["finals"]]}
        for r in results]}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    histories = [{"arch": r["arch"], "test_fold": r["test_fold"], "chosen_epochs": r["chosen_epochs"],
                  "inner": r["inner"],
                  "finals": [{"seed": f["seed"], "history": f["history"]} for f in r["finals"]]}
                 for r in results]
    (out_dir / "histories.json").write_text(json.dumps(histories), encoding="utf-8")
    model_dir = out_dir / "models"
    model_dir.mkdir(exist_ok=True)
    for r in results:
        for seed, m in r["models"].items():
            torch.save({**m, "arch": r["arch"], "test_fold": r["test_fold"], "seed": seed,
                        "variant": settings.get("variant"), "chosen_epochs": r["chosen_epochs"]},
                       model_dir / f"{r['arch']}_fold{r['test_fold']}_seed{seed}.pt")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="experiment name -> results/<name>/")
    ap.add_argument("--archs", nargs="+", choices=cnns.ARCHS, default=list(cnns.ARCHS))
    ap.add_argument("--variant", choices=list(data.VARIANTS), default="color")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--max-epochs", type=int, default=60)
    ap.add_argument("--out-root", type=Path, default=Path("results"))
    ap.add_argument("--allow-unverified", action="store_true",
                    help="run even if labels are not human-verified (marked provisional)")
    a = ap.parse_args(argv)

    rows = data.load_rows()
    status = label_status(rows)
    if not status["all_verified"] and not a.allow_unverified:
        raise SystemExit(f"Only {status['human_verified']} of {status['images']} labels are human-verified. "
                         "Finish the label review first, or pass --allow-unverified for a provisional run.")
    x, y = data.load_images(rows, a.variant)
    settings = {"name": a.name, "variant": a.variant, "archs": a.archs, "seeds": a.seeds,
                "max_epochs": a.max_epochs, "train_defaults": train.DEFAULTS, "classes": CLASSES,
                "labels": status, "provisional": not status["all_verified"],
                "torch": torch.__version__}
    print(f"{len(rows)} images, labels human-verified: {status['human_verified']}/{status['images']}"
          + ("  ** PROVISIONAL RUN **" if settings["provisional"] else ""))
    results = run(a.archs, x, y, rows, a.seeds, a.max_epochs, in_channels=data.VARIANTS[a.variant],
                  jitter=a.variant != "silhouette")
    save(results, a.out_root / a.name, settings)
    print(f"saved to {a.out_root / a.name}")


if __name__ == "__main__":
    main()
