# Unseen-species evaluation design

**Status:** designed, not run. No model has been trained. The folds are built
from AI-reviewed labels and will be rebuilt after the human label review
(`python -m src.data.splits`).

## The question being tested

Can a CNN recognise a leaf *shape* on a plant species it has never seen? To
answer that, no species may appear in both training and test data, and none
may appear in both training and validation data.

In Indic-Leaf, each species folder was photographed in a single session: one
date, one sheet of paper, one lighting setup. If images of a species were
split across training and test, the network could recognise the session
instead of the shape. So the unit of splitting is the species.

## Eligible data

Taken from `dataset/labels/reviewed_index.csv`, rows with
`proposed_include = True`: 352 images.

| Class | Species (eligible images) | Images | Species |
|---|---|---|---|
| Lanceolate | Polyalthia longifolia (31), Bambusa bambos (32), Mangifera indica (18) | 81 | 3 |
| Cordate | Bixa orellana (30), Thespesia populnea (30), Hibiscus rosa-sinensis (31); partial: Epipremnum aureum (5), Mirabilis jalapa (3) | 99 | 3 strong + 2 partial |
| Ovate | Lantana camara (39), Acalypha wilkesiana (30), Mussaenda (30), Bougainvillea glabra (30), Jasminum sambac (28), Mirabilis jalapa (13), Epipremnum aureum (2) | 172 | 5 + 2 partial |

**Allamanda cathartica was downloaded but contributes no Lanceolate images.**
Reviewed one by one, its leaves are narrow but symmetric, broadest at the
middle. That makes them narrowly elliptic, which is Other under the strict
definition. The design therefore has three Lanceolate species, not the four
planned.

## Outer loop: 3-fold species-grouped cross-validation

`src/data/splits.py` writes `dataset/splits/species_folds.csv`. Each fold holds
out **one Lanceolate species and one strong Cordate species**, plus whole Ovate
species. The assignment is written out by hand in the code and checked
automatically:

| Fold | Lanceolate | Cordate | Ovate | Images (O / L / C) |
|---|---|---|---|---|
| 0 | Polyalthia | Bixa | Acalypha, Jasminum | 58 / 31 / 30 |
| 1 | Bambusa | Thespesia | Mussaenda, Bougainvillea | 60 / 32 / 30 |
| 2 | Mangifera | Hibiscus (+ Epipremnum, Mirabilis) | Lantana (+ Mirabilis, Epipremnum) | 54 / 18 / 39 |

For each fold k: train on the other two folds and test on fold k. Every
eligible image, and so every species, is tested exactly once, by a model that
never saw that species.

## Inner loop: species-disjoint validation

There is no validation split by images within the training species, because
that would leak species into validation. Inside each outer training set (two
folds):

1. Train on one fold and validate on the other, then swap. This makes two
   inner runs, used only to choose the number of epochs and any
   hyperparameter.
2. Retrain on both training folds with the chosen settings.
3. Evaluate once on the held-out test fold.

`splits.outer_split` and `splits.inner_splits` produce these sets, and tests
check that they are species-disjoint. The cost is 3 outer folds × (2 inner
runs + 1 final run) = 9 trainings per architecture. That is practical on the
CPU at 128 × 128 px with about 230 training images.

## What will be reported

- **Per species:** accuracy, and the confusion of its images. Example: "Mangifera: x of 18
  predicted Lanceolate, y Ovate, z Cordate". Each Lanceolate and strong Cordate
  species gets its own row, as do all Ovate species.
- **Per fold:** balanced accuracy and macro-F1.
- **Overall:** mean ± standard deviation of balanced accuracy and macro-F1
  across the 3 folds, plus one pooled confusion matrix over all 352
  out-of-species predictions.
- **The silhouette variant** is scored twice, on all images and on
  `mask_ok = True` images only, because a broken mask changes the input
  itself.

Balanced accuracy and macro-F1 are used because the classes are unequal
(Ovate 172, Cordate 99, Lanceolate 81). A class-weighted loss will also be
used during training.

## Limitations

1. **Only three species per minority class.** Each test fold contains one
   Lanceolate species. A fold score therefore says how well the model
   transfers to *that* species, and the spread across folds will be large.
   Three folds give a mean with a wide uncertainty, not a precise estimate.
2. **The Mangifera fold is smaller and harder.** It has 18 Lanceolate images,
   of which only the clearest passed review, and outlines are unreliable in
   20 of its 34 photos.
3. **Species equals session.** Background, lighting and camera settings
   differ between species folders. Species-grouped folds stop the model from
   *matching* a test session it has seen, but the model can still learn
   session-specific cues in training that happen to correlate with class.
   Grayscale and silhouette variants reduce colour and background cues; the
   comparison between variants is one way to probe this.
4. **Partial species are tested only in fold 2.** Epipremnum and Mirabilis
   contribute a few Cordate and Ovate images, so fold 2's Cordate test set
   mixes three species.
5. **Labels are AI-reviewed and not yet human-verified.** All counts and
   folds are provisional until the human review.
6. **Small data.** About 230 training images per fold limits model size. The
   architectures must stay small, with augmentation (flips, small rotations,
   brightness), to avoid overfitting.
