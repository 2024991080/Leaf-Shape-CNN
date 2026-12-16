"""Part 6: figures for the analysis. Static PNGs drawn with matplotlib.

Colour use (one job per colour):
- identity:  blue #257de0 and orange #f47230, the first two slots of a colour-blind-safe
             categorical palette. Train = blue, validation = orange; FlattenCNN = blue,
             GapCNN = orange, in every figure.
- magnitude: one blue ramp, light to dark (confusion matrices, feature maps).
- learned filters are shown in their own RGB colours: they are data, not an encoding.
Text stays in neutral inks; colour is never the only cue (legends and direct labels).

Figures that contain dataset photos (feature maps, failure gallery) must be saved under a
folder named figures_private/, which Git ignores: the photos are not redistributable.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator

BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
ARCH_COLOR = {"flatten": BLUE, "gap": ORANGE}
ARCH_NAME = {"flatten": "FlattenCNN", "gap": "GapCNN"}
RAMP = LinearSegmentedColormap.from_list(
    "blue_ramp", ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight", "font.size": 9,
    "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": "#bdbdbd",
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 2, "legend.frameon": False,
})


def _save(fig, out):
    if out is not None:
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out)
        plt.close(fig)
    return fig


def _band(ax, curves, color, label):
    """Mean line with a light min-max band; label written at the line's end."""
    c = np.asarray(curves, dtype=float)
    ep = np.arange(1, c.shape[1] + 1)
    ax.fill_between(ep, c.min(0), c.max(0), color=color, alpha=0.15, linewidth=0)
    ax.plot(ep, c.mean(0), color=color, label=label)
    ax.annotate(label, (ep[-1], c.mean(0)[-1]), xytext=(4, 0), textcoords="offset points",
                color=INK2, va="center", fontsize=8)


def learning_curves(entry: dict, out=None, title: str | None = None):
    """Inner-run curves for one architecture and test fold (from histories.json).

    Left: training and validation loss. Right: validation balanced accuracy. Lines are
    means over the inner runs (both validation folds, all seeds); bands show min to max.
    The dashed line marks the number of epochs chosen for the final run.
    """
    inner = entry["inner"]
    get = lambda key: [[row[key] for row in r["history"]] for r in inner]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.2))
    _band(a1, get("train_loss"), BLUE, "train")
    _band(a1, get("val_loss"), ORANGE, "validation")
    a1.set(xlabel="epoch", ylabel="cross-entropy loss", title="Loss")
    _band(a2, get("train_bal_acc"), BLUE, "train")
    _band(a2, get("val_bal_acc"), ORANGE, "validation")
    a2.axhline(1 / 3, color=INK2, linestyle=":", linewidth=1)
    a2.annotate("chance", (1, 1 / 3), xytext=(2, 3), textcoords="offset points", color=INK2, fontsize=8)
    a2.set(xlabel="epoch", ylabel="balanced accuracy", title="Balanced accuracy", ylim=(0, 1.02))
    for ax in (a1, a2):
        ax.axvline(entry["chosen_epochs"], color=INK2, linestyle="--", linewidth=1)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    a2.annotate(f"chosen: {entry['chosen_epochs']}", (entry["chosen_epochs"], 0.04), xytext=(3, 0),
                textcoords="offset points", color=INK2, fontsize=8)
    a1.legend(loc="upper right")
    fig.suptitle(title or f"{ARCH_NAME.get(entry['arch'], entry['arch'])}, test fold {entry['test_fold']}: "
                 f"inner runs ({len(inner)})", fontsize=10)
    fig.tight_layout()
    return _save(fig, out)


def confusion_matrix(cm, classes, out=None, title="Confusion matrix"):
    """Cells coloured by the row share (recall per true class); text shows count and share."""
    cm = np.asarray(cm, dtype=float)
    share = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1e-12)
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    ax.imshow(share, cmap=RAMP, vmin=0, vmax=1)
    ax.grid(False)
    for i in range(len(classes)):
        for j in range(len(classes)):
            count = f"{cm[i, j]:.0f}" if np.allclose(cm[i, j], round(cm[i, j])) else f"{cm[i, j]:.1f}"
            ax.text(j, i, f"{count}\n{share[i, j]:.0%}", ha="center", va="center", fontsize=9,
                    color="white" if share[i, j] > 0.55 else INK)
    ax.set_xticks(range(len(classes)), classes)
    ax.set_yticks(range(len(classes)), classes)
    ax.set(xlabel="predicted", ylabel="true", title=title)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    return _save(fig, out)


def arch_comparison(scores: dict, out=None, metric="bal_acc", note: str = ""):
    """Test score per fold: small dots = seeds, large dot = mean over seeds, per architecture.
    scores: {(arch, fold, seed): {metric: value}} from src.evaluation.report.fold_seed_scores."""
    archs = sorted({k[0] for k in scores})
    folds = sorted({k[1] for k in scores})
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    width = 0.18
    for n, a in enumerate(archs):
        dx = (n - (len(archs) - 1) / 2) * 2 * width
        for f in folds:
            vals = [v[metric] for k, v in scores.items() if k[0] == a and k[1] == f]
            ax.scatter([f + dx] * len(vals), vals, s=22, color=ARCH_COLOR.get(a, INK2), alpha=0.45,
                       edgecolor="white", linewidth=1, zorder=3)
            ax.scatter([f + dx], [np.mean(vals)], s=90, color=ARCH_COLOR.get(a, INK2),
                       edgecolor="white", linewidth=2, zorder=4, label=ARCH_NAME.get(a, a) if f == folds[0] else None)
    ax.axhline(1 / 3, color=INK2, linestyle=":", linewidth=1)
    ax.set_xticks(folds, [f"fold {f}" for f in folds])
    ax.set_xlim(folds[0] - 0.5, folds[-1] + 0.5)
    ax.annotate("chance", (folds[0] - 0.5, 1 / 3), xytext=(3, 3), textcoords="offset points", color=INK2, fontsize=8)
    ax.set(ylim=(0, 1.02), ylabel="balanced accuracy" if metric == "bal_acc" else metric,
           title=f"Test score on unseen species{note}\n(small dots: seeds; large dot: mean over seeds)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    return _save(fig, out)


def first_layer_filters(weight, out=None, title="First-layer filters"):
    """weight: (C_out, C_in, k, k). Each filter is rescaled to [0, 1] on its own.
    3 input channels -> shown as an RGB patch; 1 channel -> blue ramp."""
    w = np.asarray(weight, dtype=float)
    n = len(w)
    cols = min(8, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 0.9, rows * 0.95 + 0.4))
    for i, ax in enumerate(np.atleast_1d(axes).ravel()):
        ax.axis("off")
        if i >= n:
            continue
        f = w[i]
        f = (f - f.min()) / max(f.max() - f.min(), 1e-12)
        if f.shape[0] == 3:
            ax.imshow(f.transpose(1, 2, 0), interpolation="nearest")
        else:
            ax.imshow(f[0], cmap=RAMP, interpolation="nearest")
        ax.set_title(str(i), fontsize=7, color=INK2)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return _save(fig, out)


def feature_maps(image_hwc, maps: list, out=None, n=8, title="Feature maps"):
    """image_hwc: the input photo (uint8). maps: list of arrays (C, H, W), one per block.
    Row per block, first n channels, each on its own blue-ramp scale.
    CONTAINS A DATASET PHOTO: save under figures_private/."""
    fig, axes = plt.subplots(len(maps), n + 1, figsize=((n + 1) * 1.05, len(maps) * 1.15 + 0.3))
    for r, m in enumerate(maps):
        ax0 = axes[r, 0]
        ax0.axis("off")
        if r == 0:
            ax0.imshow(image_hwc.squeeze(), cmap="gray" if image_hwc.shape[-1] == 1 else None)
            ax0.set_title("input", fontsize=7, color=INK2)
        else:
            ax0.text(0.5, 0.5, f"block {r + 1}\n{m.shape[1]}x{m.shape[2]}", ha="center", va="center",
                     fontsize=8, color=INK2, transform=ax0.transAxes)
        for c in range(n):
            ax = axes[r, c + 1]
            ax.axis("off")
            if c < len(m):
                ax.imshow(m[c], cmap=RAMP)
        if r == 0:
            axes[r, 1].set_title(f"block 1 ({m.shape[1]}x{m.shape[2]})", fontsize=7, color=INK2)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return _save(fig, out)


def gallery(items: list[tuple[np.ndarray, str]], out=None, cols=6, title="Misclassified test images"):
    """items: (image HWC uint8, caption). CONTAINS DATASET PHOTOS: save under figures_private/."""
    rows = max(1, int(np.ceil(len(items) / cols)))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.7, rows * 2.0 + 0.3))
    for i, ax in enumerate(np.atleast_1d(axes).ravel()):
        ax.axis("off")
        if i < len(items):
            img, cap = items[i]
            ax.imshow(img.squeeze(), cmap="gray" if img.shape[-1] == 1 else None)
            ax.set_title(cap, fontsize=7, color=INK)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return _save(fig, out)
