"""Summarise a cross-validation run (results/<name>/predictions.csv) into tables.

What is reported (docs/dataset/evaluation_design.md, "What will be reported"):
- per fold and seed: balanced accuracy and macro-F1 on the unseen test species;
- per architecture: mean and standard deviation over the 3 folds (each fold first
  averaged over seeds), plus the spread over seeds;
- a paired comparison: for every (fold, seed) the two architectures saw exactly the same
  data, so their difference is computed pair by pair;
- the pooled confusion matrix over all test images (averaged over seeds);
- per species: how its images were classified (fraction per class, averaged over seeds);
- the same metrics on mask_ok = True images only (relevant for the silhouette variant).

Run:  .venv\\Scripts\\python.exe -m src.evaluation.report results/<name>
Writes results/<name>/report.md and prints it.
"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.data.splits import CLASSES
from src.evaluation import metrics


def load_predictions(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _cm(preds: list[dict]) -> np.ndarray:
    return metrics.confusion_matrix([CLASSES.index(p["true"]) for p in preds],
                                    [CLASSES.index(p["pred"]) for p in preds], len(CLASSES))


def fold_seed_scores(preds: list[dict]) -> dict:
    """{(arch, fold, seed): {"bal_acc", "macro_f1", "n"}}"""
    groups = defaultdict(list)
    for p in preds:
        groups[(p["arch"], int(p["test_fold"]), int(p["seed"]))].append(p)
    return {k: {"bal_acc": metrics.balanced_accuracy(_cm(v)), "macro_f1": metrics.macro_f1(_cm(v)),
                "n": len(v)} for k, v in sorted(groups.items())}


def arch_summary(scores: dict) -> dict:
    """Per arch: per-fold means over seeds, then mean/std over folds; and the seed spread."""
    out = {}
    for arch in sorted({k[0] for k in scores}):
        folds = sorted({k[1] for k in scores if k[0] == arch})
        res = {}
        for m in ("bal_acc", "macro_f1"):
            per_fold = [np.mean([v[m] for k, v in scores.items() if k[0] == arch and k[1] == f])
                        for f in folds]
            per_seed = [np.mean([v[m] for k, v in scores.items() if k[0] == arch and k[2] == s])
                        for s in sorted({k[2] for k in scores if k[0] == arch})]
            res[m] = {"per_fold": per_fold, "mean": float(np.mean(per_fold)),
                      "std_over_folds": float(np.std(per_fold, ddof=1)) if len(per_fold) > 1 else 0.0,
                      "std_over_seeds": float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else 0.0}
        out[arch] = res
    return out


def paired_difference(scores: dict, a: str, b: str, metric: str = "bal_acc") -> dict:
    """b minus a for every (fold, seed) both were run on."""
    pairs = sorted({(k[1], k[2]) for k in scores if k[0] == a} & {(k[1], k[2]) for k in scores if k[0] == b})
    d = np.array([scores[(b, f, s)][metric] - scores[(a, f, s)][metric] for f, s in pairs])
    return {"pairs": len(d), "mean": float(d.mean()) if len(d) else float("nan"),
            "b_better": int((d > 0).sum()), "a_better": int((d < 0).sum()), "ties": int((d == 0).sum())}


def pooled_cm(preds: list[dict], arch: str) -> np.ndarray:
    """Confusion matrix over all test images, averaged over seeds (may be fractional)."""
    seeds = sorted({p["seed"] for p in preds if p["arch"] == arch})
    return np.mean([_cm([p for p in preds if p["arch"] == arch and p["seed"] == s]) for s in seeds], axis=0)


def species_table(preds: list[dict], arch: str) -> list[dict]:
    rows = []
    by_species = defaultdict(list)
    for p in preds:
        if p["arch"] == arch:
            by_species[(p["species_folder"], p["species"], p["true"], p["test_fold"])].append(p)
    n_seeds = len({p["seed"] for p in preds if p["arch"] == arch})
    for (folder, species, true, fold), ps in sorted(by_species.items(), key=lambda kv: (kv[0][3], kv[0][2], kv[0][0])):
        frac = {c: sum(p["pred"] == c for p in ps) / len(ps) for c in CLASSES}
        rows.append({"species_folder": folder, "species": species, "true": true, "fold": int(fold),
                     "images": len(ps) // n_seeds, **frac, "correct": frac[true]})
    return rows


def markdown(run_dir: Path) -> str:
    run_dir = Path(run_dir)
    preds = load_predictions(run_dir / "predictions.csv")
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    scores = fold_seed_scores(preds)
    archs = sorted({p["arch"] for p in preds})
    lines = [f"# Cross-validation report: {summary.get('name', run_dir.name)}", ""]
    lab = summary.get("labels", {})
    if summary.get("provisional", True):
        lines += [f"> **PROVISIONAL:** only {lab.get('human_verified', '?')} of {lab.get('images', '?')} labels "
                  "were human-verified when this ran. These numbers are not final results.", ""]
    lines += [f"Variant `{summary.get('variant')}`, seeds {summary.get('seeds')}, max epochs "
              f"{summary.get('max_epochs')}. Every test image belongs to a species its model never saw.", ""]

    lines += ["## Chosen epochs (from inner validation only)", "", "| arch | fold 0 | fold 1 | fold 2 |", "|---|---|---|---|"]
    ep = {(f["arch"], f["test_fold"]): f["chosen_epochs"] for f in summary["folds"]}
    for a in archs:
        lines.append(f"| {a} | " + " | ".join(str(ep.get((a, k), "")) for k in range(3)) + " |")

    lines += ["", "## Test scores per fold (mean over seeds)", "",
              "| arch | metric | fold 0 | fold 1 | fold 2 | mean ± sd over folds | sd over seeds |",
              "|---|---|---|---|---|---|---|"]
    summ = arch_summary(scores)
    for a in archs:
        for m in ("bal_acc", "macro_f1"):
            s = summ[a][m]
            lines.append(f"| {a} | {m} | " + " | ".join(f"{v:.3f}" for v in s["per_fold"])
                         + f" | {s['mean']:.3f} ± {s['std_over_folds']:.3f} | {s['std_over_seeds']:.3f} |")
    lines += ["", "Chance level for balanced accuracy is 0.333."]

    if len(archs) == 2:
        d = paired_difference(scores, archs[0], archs[1])
        lines += ["", "## Paired comparison", "",
                  f"Balanced accuracy, {archs[1]} minus {archs[0]}, over {d['pairs']} (fold, seed) pairs: "
                  f"mean {d['mean']:+.3f}; {archs[1]} better in {d['b_better']}, {archs[0]} better in "
                  f"{d['a_better']}, ties {d['ties']}. With 3 folds this is a description, not a significance test."]

    for a in archs:
        cm = pooled_cm(preds, a)
        lines += ["", f"## {a}: pooled confusion matrix (rows true, columns predicted; mean over seeds)", "",
                  "| true \\ pred | " + " | ".join(CLASSES) + " |", "|---|" + "---|" * len(CLASSES)]
        for i, c in enumerate(CLASSES):
            lines.append(f"| {c} | " + " | ".join(f"{v:.1f}" for v in cm[i]) + " |")
        lines += ["", f"## {a}: per species (fraction of its images predicted as each class)", "",
                  "| fold | species | true | images | " + " | ".join(CLASSES) + " |",
                  "|---|---|---|---|" + "---|" * len(CLASSES)]
        for r in species_table(preds, a):
            lines.append(f"| {r['fold']} | {r['species']} | {r['true']} | {r['images']} | "
                         + " | ".join(f"{r[c]:.2f}" for c in CLASSES) + " |")

    ok = [p for p in preds if p.get("mask_ok") == "True"]
    if ok and len(ok) < len(preds):
        s2 = arch_summary(fold_seed_scores(ok))
        lines += ["", "## mask_ok = True images only", "", "| arch | bal_acc mean ± sd over folds |", "|---|---|"]
        for a in archs:
            lines.append(f"| {a} | {s2[a]['bal_acc']['mean']:.3f} ± {s2[a]['bal_acc']['std_over_folds']:.3f} |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> None:
    run_dir = Path((argv or sys.argv[1:])[0])
    text = markdown(run_dir)
    (run_dir / "report.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
