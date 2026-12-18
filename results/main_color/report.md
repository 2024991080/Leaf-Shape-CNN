# Cross-validation report: main_color

Variant `color`, seeds [0, 1, 2], max epochs 60. Every test image belongs to a species its model never saw.

## Chosen epochs (from inner validation only)

| arch | fold 0 | fold 1 | fold 2 |
|---|---|---|---|
| flatten | 58 | 10 | 21 |
| gap | 52 | 7 | 43 |

## Test scores per fold (mean over seeds)

| arch | metric | fold 0 | fold 1 | fold 2 | mean ± sd over folds | sd over seeds |
|---|---|---|---|---|---|---|
| flatten | bal_acc | 0.711 | 0.646 | 0.638 | 0.665 ± 0.040 | 0.027 |
| flatten | macro_f1 | 0.701 | 0.556 | 0.593 | 0.616 ± 0.075 | 0.027 |
| gap | bal_acc | 0.482 | 0.474 | 0.503 | 0.486 ± 0.015 | 0.084 |
| gap | macro_f1 | 0.443 | 0.454 | 0.483 | 0.460 ± 0.021 | 0.073 |

Chance level for balanced accuracy is 0.333.

## Paired comparison

Balanced accuracy, gap minus flatten, over 9 (fold, seed) pairs: mean -0.179; gap better in 0, flatten better in 9, ties 0. With 3 folds this is a description, not a significance test.

## flatten: pooled confusion matrix (rows true, columns predicted; mean over seeds)

| true \ pred | Ovate | Lanceolate | Cordate |
|---|---|---|---|
| Ovate | 103.7 | 1.0 | 67.3 |
| Lanceolate | 0.0 | 81.0 | 0.0 |
| Cordate | 63.7 | 0.0 | 35.3 |

## flatten: per species (fraction of its images predicted as each class)

| fold | species | true | images | Ovate | Lanceolate | Cordate |
|---|---|---|---|---|---|---|
| 0 | Bixa orellana | Cordate | 30 | 0.71 | 0.00 | 0.29 |
| 0 | Polyalthia longifolia | Lanceolate | 31 | 0.00 | 1.00 | 0.00 |
| 0 | Acalypha wilkesiana | Ovate | 30 | 0.78 | 0.00 | 0.22 |
| 0 | Jasminum sambac | Ovate | 28 | 0.92 | 0.00 | 0.08 |
| 1 | Thespesia populnea | Cordate | 30 | 0.23 | 0.00 | 0.77 |
| 1 | Bambusa bambos | Lanceolate | 32 | 0.00 | 1.00 | 0.00 |
| 1 | Mussaenda cv Marmalade | Ovate | 30 | 0.30 | 0.00 | 0.70 |
| 1 | Bougainvillea glabra | Ovate | 30 | 0.04 | 0.00 | 0.96 |
| 2 | Epipremnum aureum | Cordate | 5 | 0.80 | 0.00 | 0.20 |
| 2 | Mirabilis jalapa | Cordate | 3 | 0.11 | 0.00 | 0.89 |
| 2 | Hibiscus rosa-sinensis | Cordate | 31 | 1.00 | 0.00 | 0.00 |
| 2 | Mangifera indica | Lanceolate | 18 | 0.00 | 1.00 | 0.00 |
| 2 | Epipremnum aureum | Ovate | 2 | 0.50 | 0.50 | 0.00 |
| 2 | Lantana camara | Ovate | 39 | 1.00 | 0.00 | 0.00 |
| 2 | Mirabilis jalapa | Ovate | 13 | 0.33 | 0.00 | 0.67 |

## gap: pooled confusion matrix (rows true, columns predicted; mean over seeds)

| true \ pred | Ovate | Lanceolate | Cordate |
|---|---|---|---|
| Ovate | 94.0 | 13.0 | 65.0 |
| Lanceolate | 21.7 | 53.7 | 5.7 |
| Cordate | 73.0 | 2.7 | 23.3 |

## gap: per species (fraction of its images predicted as each class)

| fold | species | true | images | Ovate | Lanceolate | Cordate |
|---|---|---|---|---|---|---|
| 0 | Bixa orellana | Cordate | 30 | 0.79 | 0.00 | 0.21 |
| 0 | Polyalthia longifolia | Lanceolate | 31 | 0.48 | 0.52 | 0.00 |
| 0 | Acalypha wilkesiana | Ovate | 30 | 0.63 | 0.28 | 0.09 |
| 0 | Jasminum sambac | Ovate | 28 | 0.81 | 0.07 | 0.12 |
| 1 | Thespesia populnea | Cordate | 30 | 0.52 | 0.07 | 0.41 |
| 1 | Bambusa bambos | Lanceolate | 32 | 0.00 | 0.82 | 0.18 |
| 1 | Mussaenda cv Marmalade | Ovate | 30 | 0.30 | 0.02 | 0.68 |
| 1 | Bougainvillea glabra | Ovate | 30 | 0.08 | 0.02 | 0.90 |
| 2 | Epipremnum aureum | Cordate | 5 | 0.67 | 0.13 | 0.20 |
| 2 | Mirabilis jalapa | Cordate | 3 | 0.44 | 0.00 | 0.56 |
| 2 | Hibiscus rosa-sinensis | Cordate | 31 | 0.94 | 0.00 | 0.06 |
| 2 | Mangifera indica | Lanceolate | 18 | 0.37 | 0.63 | 0.00 |
| 2 | Epipremnum aureum | Ovate | 2 | 0.17 | 0.67 | 0.17 |
| 2 | Lantana camara | Ovate | 39 | 0.96 | 0.00 | 0.04 |
| 2 | Mirabilis jalapa | Ovate | 13 | 0.26 | 0.00 | 0.74 |

## mask_ok = True images only

| arch | bal_acc mean ± sd over folds |
|---|---|
| flatten | 0.667 ± 0.047 |
| gap | 0.528 ± 0.061 |
