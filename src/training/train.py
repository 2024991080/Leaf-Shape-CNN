"""Part B: the hand-written training loop.

No training wrappers (no Lightning, no Trainer classes, no DataLoader): every step of
an epoch is written out below so it can be explained line by line.

One training step:
    1. take a mini-batch, augment it, normalise it
    2. forward pass                    logits = model(x)
    3. loss                            class-weighted cross-entropy
    4. clear old gradients             optimizer.zero_grad()
    5. backpropagation                 loss.backward()      (autograd computes dL/dw)
    6. update the weights              optimizer.step()     (Adam)

Two kinds of run, following docs/dataset/evaluation_design.md:
    inner   train on the training folds except `val_fold`, validate on `val_fold` after
            every epoch. Used ONLY to choose the number of epochs. The test fold is not
            loaded at all.
    final   train on all folds except `test_fold` for a fixed number of epochs and save
            the weights. The test fold is still not loaded: testing is a separate step
            (Part 5), so the test set cannot influence any training decision.

Command line (from the project root):
    .venv\\Scripts\\python.exe -m src.training.train --arch gap --variant color \\
        --test-fold 0 --val-fold 1 --epochs 40 --out experiments/runs/<name>
    (omit --val-fold for a final run)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.data.splits import CLASSES, outer_split
from src.evaluation import metrics
from src.models import cnns
from src.training import data

DEFAULTS = dict(epochs=40, batch_size=32, lr=1e-3, weight_decay=1e-4, seed=0)


def class_weights(y: torch.Tensor, n_classes: int = len(CLASSES)) -> torch.Tensor:
    """w_c = N / (K * N_c): rarer classes count more, so each class contributes equally
    to the loss on average. With N_c = N / K for all c, every weight is 1."""
    counts = torch.bincount(y, minlength=n_classes).float()
    if (counts == 0).any():
        raise ValueError(f"a class has no training images: counts {counts.tolist()}")
    return len(y) / (n_classes * counts)


def train_one_epoch(model, x_u8, y, norm, loss_fn, optimizer, gen, batch_size, jitter):
    model.train()  # dropout on; BatchNorm uses batch statistics and updates running ones
    total, preds = 0.0, torch.empty_like(y)
    seen = torch.zeros_like(y, dtype=torch.bool)
    for idx in data.batches(len(y), batch_size, shuffle=True, gen=gen):
        if len(idx) < 2:  # BatchNorm cannot normalise a batch of one image
            continue
        xb = norm(data.augment(x_u8[idx].float() / 255.0, gen, jitter=jitter))
        yb = y[idx]

        logits = model(xb)                 # forward
        loss = loss_fn(logits, yb)         # weighted cross-entropy, mean over the batch
        optimizer.zero_grad()              # gradients accumulate in PyTorch, so clear them
        loss.backward()                    # backpropagation
        optimizer.step()                   # w <- w - update(dL/dw)

        total += loss.item() * len(idx)
        preds[idx] = logits.argmax(dim=1).detach()
        seen[idx] = True
    cm = metrics.confusion_matrix(y[seen].numpy(), preds[seen].numpy(), len(CLASSES))
    return total / int(seen.sum()), cm


@torch.no_grad()  # no gradients needed: saves memory and time
def evaluate(model, x_u8, y, norm, batch_size=64):
    """-> (mean unweighted cross-entropy, confusion matrix, probabilities (N, K))."""
    model.eval()  # dropout off; BatchNorm uses the running statistics from training
    probs = []
    for idx in data.batches(len(y), batch_size, shuffle=False):
        probs.append(torch.softmax(model(norm(x_u8[idx].float() / 255.0)), dim=1))
    p = torch.cat(probs)
    loss = nn.functional.nll_loss(torch.log(p.clamp_min(1e-12)), y).item()
    cm = metrics.confusion_matrix(y.numpy(), p.argmax(1).numpy(), len(CLASSES))
    return loss, cm, p


def summary(cm) -> dict:
    return {"acc": metrics.accuracy(cm), "bal_acc": metrics.balanced_accuracy(cm),
            "macro_f1": metrics.macro_f1(cm)}


def fit(arch, x_train, y_train, x_val=None, y_val=None, *, in_channels=3, jitter=True,
        epochs=DEFAULTS["epochs"], batch_size=DEFAULTS["batch_size"], lr=DEFAULTS["lr"],
        weight_decay=DEFAULTS["weight_decay"], seed=DEFAULTS["seed"], log=print):
    """Train a freshly initialised model. Returns (model, normaliser, history)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    gen = torch.Generator().manual_seed(seed)

    model = cnns.build(arch, in_channels=in_channels, seed=seed, image_size=x_train.shape[-1])
    norm = data.Normaliser(x_train)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights(y_train))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    history = []
    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        train_loss, train_cm = train_one_epoch(model, x_train, y_train, norm, loss_fn,
                                               optimizer, gen, batch_size, jitter)
        row = {"epoch": epoch, "train_loss": train_loss,
               **{f"train_{k}": v for k, v in summary(train_cm).items()}}
        if x_val is not None:
            val_loss, val_cm, _ = evaluate(model, x_val, y_val, norm)
            row.update({"val_loss": val_loss, **{f"val_{k}": v for k, v in summary(val_cm).items()},
                        "val_cm": val_cm.tolist()})
        row["seconds"] = time.perf_counter() - t0
        history.append(row)
        msg = f"epoch {epoch:3d}  train loss {train_loss:.4f} bal_acc {row['train_bal_acc']:.3f}"
        if x_val is not None:
            msg += f" | val loss {row['val_loss']:.4f} bal_acc {row['val_bal_acc']:.3f}"
        log(msg + f"  ({row['seconds']:.1f} s)")
    return model, norm, history


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arch", choices=cnns.ARCHS, required=True)
    ap.add_argument("--variant", choices=list(data.VARIANTS), default="color")
    ap.add_argument("--test-fold", type=int, required=True, help="outer test fold, never loaded here")
    ap.add_argument("--val-fold", type=int, help="inner run: validate on this training fold")
    ap.add_argument("--out", type=Path, required=True, help="output folder for config/history/weights")
    for k, v in DEFAULTS.items():
        ap.add_argument(f"--{k.replace('_', '-')}", type=type(v), default=v)
    a = ap.parse_args(argv)

    rows = data.load_rows()
    train_rows, _ = outer_split(rows, a.test_fold)          # test rows are discarded here
    if a.val_fold is not None:
        if a.val_fold == a.test_fold:
            raise SystemExit("--val-fold must differ from --test-fold")
        val_rows = [r for r in train_rows if int(r["fold"]) == a.val_fold]
        train_rows = [r for r in train_rows if int(r["fold"]) != a.val_fold]
        if not val_rows:
            raise SystemExit(f"fold {a.val_fold} is not a training fold")
    else:
        val_rows = []

    x_tr, y_tr = data.load_images(train_rows, a.variant)
    x_va, y_va = data.load_images(val_rows, a.variant) if val_rows else (None, None)
    print(f"{a.arch} / {a.variant} / test fold {a.test_fold}"
          + (f" / inner, val fold {a.val_fold}" if val_rows else " / final")
          + f": {len(y_tr)} train images {torch.bincount(y_tr, minlength=3).tolist()}"
          + (f", {len(y_va)} val images {torch.bincount(y_va, minlength=3).tolist()}" if val_rows else ""))

    model, norm, history = fit(a.arch, x_tr, y_tr, x_va, y_va, in_channels=data.VARIANTS[a.variant],
                               jitter=a.variant != "silhouette", epochs=a.epochs,
                               batch_size=a.batch_size, lr=a.lr, weight_decay=a.weight_decay, seed=a.seed)

    a.out.mkdir(parents=True, exist_ok=True)
    config = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()}
    config.update(mode="inner" if val_rows else "final", classes=CLASSES,
                  n_params=cnns.count_params(model), normaliser=norm.state(),
                  train_species=sorted({r["species_folder"] for r in train_rows}),
                  val_species=sorted({r["species_folder"] for r in val_rows}))
    (a.out / "config.json").write_text(json.dumps(config, indent=1), encoding="utf-8")
    (a.out / "history.json").write_text(json.dumps(history, indent=1), encoding="utf-8")
    torch.save({"state_dict": model.state_dict(), "config": config}, a.out / "model.pt")
    print(f"saved to {a.out}")


if __name__ == "__main__":
    main()
