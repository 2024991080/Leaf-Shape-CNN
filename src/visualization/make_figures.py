"""Draw every analysis figure for a finished cross-validation run.

Run:  .venv\\Scripts\\python.exe -m src.visualization.make_figures results/<name>

results/<name>/figures/          numbers and learned weights only (safe to commit)
    learning_<arch>_fold<k>.png  inner-run learning curves and the chosen epoch count
    cm_<arch>.png                pooled confusion matrix over all unseen-species test images
    arch_comparison.png          test balanced accuracy per fold, both architectures
    filters_<arch>_fold<k>.png   first-layer filters of the seed-0 final model
results/<name>/figures_private/  contain dataset photos: ignored by Git, local only
    featuremaps_<arch>_<class>.png  one test image per class through each block
    failures_<arch>.png             the most confident mistakes (seed 0)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

from src.data.splits import CLASSES
from src.evaluation import report
from src.models import cnns
from src.training import data
from src.visualization import plots


def load_model(path: Path, in_channels: int):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = cnns.build(ck["arch"], in_channels=in_channels)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    mean = torch.tensor(ck["normaliser"]["mean"]).view(-1, 1, 1)
    std = torch.tensor(ck["normaliser"]["std"]).view(-1, 1, 1)
    return model, (lambda x01: (x01 - mean) / std)


@torch.no_grad()
def block_outputs(model, x) -> list[np.ndarray]:
    """Run x (1, C, H, W) through the backbone, keeping each block's output (after pooling)."""
    outs, h = [], x
    for block in model.backbone.blocks:
        h = block(h)
        outs.append(h[0].numpy())
    return outs


def main(argv=None) -> None:
    run_dir = Path((argv or sys.argv[1:])[0])
    fig_dir, private = run_dir / "figures", run_dir / "figures_private"
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    histories = json.loads((run_dir / "histories.json").read_text(encoding="utf-8"))
    preds = report.load_predictions(run_dir / "predictions.csv")
    variant = summary["variant"]
    channels = data.VARIANTS[variant]
    tag = " (PROVISIONAL labels)" if summary.get("provisional", True) else ""

    for entry in histories:
        plots.learning_curves(entry, fig_dir / f"learning_{entry['arch']}_fold{entry['test_fold']}.png")
    scores = report.fold_seed_scores(preds)
    plots.arch_comparison(scores, fig_dir / "arch_comparison.png", note=tag)
    archs = sorted({p["arch"] for p in preds})
    for a in archs:
        plots.confusion_matrix(report.pooled_cm(preds, a), CLASSES, fig_dir / f"cm_{a}.png",
                               title=f"{plots.ARCH_NAME.get(a, a)}: all test folds{tag}")

    rows = {r["image_id"]: r for r in data.load_rows()}
    seed0 = min(int(p["seed"]) for p in preds)
    for a in archs:
        for k in sorted({int(p["test_fold"]) for p in preds}):
            model, norm = load_model(run_dir / "models" / f"{a}_fold{k}_seed{seed0}.pt", channels)
            w = model.backbone.blocks[0][0].weight.detach().numpy()
            plots.first_layer_filters(w, fig_dir / f"filters_{a}_fold{k}.png",
                                      title=f"{plots.ARCH_NAME.get(a, a)}, fold {k} model: first-layer filters")
        # one test image per class, through the model that never saw its species
        for c in CLASSES:
            p = next(p for p in preds if p["arch"] == a and int(p["seed"]) == seed0 and p["true"] == c)
            x, _ = data.load_images([rows[p["image_id"]]], variant)
            model, norm = load_model(run_dir / "models" / f"{a}_fold{p['test_fold']}_seed{seed0}.pt", channels)
            maps = block_outputs(model, norm(x.float() / 255.0))
            plots.feature_maps(x[0].permute(1, 2, 0).numpy(), maps, private / f"featuremaps_{a}_{c}.png",
                               title=f"{plots.ARCH_NAME.get(a, a)}: {p['species']} (true {c}, predicted {p['pred']})")
        # most confident mistakes
        wrong = [p for p in preds if p["arch"] == a and int(p["seed"]) == seed0 and p["pred"] != p["true"]]
        wrong.sort(key=lambda p: -float(p[f"p_{p['pred']}"]))
        items = []
        for p in wrong[:18]:
            x, _ = data.load_images([rows[p["image_id"]]], variant)
            items.append((x[0].permute(1, 2, 0).numpy(),
                          f"{p['species'][:18]}\n{p['true']} -> {p['pred']} ({float(p['p_' + p['pred']]):.2f})"))
        if items:
            plots.gallery(items, private / f"failures_{a}.png",
                          title=f"{plots.ARCH_NAME.get(a, a)}: most confident mistakes, seed {seed0}{tag}")
    print(f"figures in {fig_dir} and {private}")


if __name__ == "__main__":
    main()
