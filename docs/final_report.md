# Leaf Shape Classification with Custom CNNs: Final Report

Khadka Pawan. Individual project, 10 days (2026-12-11 to 2026-12-20).

Every number in this report comes from the run in `results/main_color/`
(`summary.json`, `predictions.csv`, `histories.json`, `report.md`). Only one
experiment was run: the colour-image variant. The grayscale and silhouette
variants were not run.

## 1. Task

The task is to classify a photo of a single leaf into one of three botanical
shapes: **Ovate**, **Lanceolate** or **Cordate**. The models are judged on
plant species they **never saw** during training. They cannot score well by
recognising a species they have already seen; they have to use the leaf's shape.

## 2. Data

- **Source:** Indic-Leaf, Level-0 (one leaf on plain paper, phone camera):
  891 images of 29 species. The dataset declares no license, so no images are
  stored in this repository.
- **Labels:** Indic-Leaf gives one shape per species, and for several species
  that shape does not match the photos
  ([species_consistency_report.md](dataset/species_consistency_report.md)).
  Each image was therefore labelled from its own outline: first with automatic
  measurements and AI-assisted suggestions, then checked one by one by the
  author on a review page. All 352 images used were confirmed by the author
  (`dataset/labels/human_review.csv`; the final labels are in
  `dataset/labels/final_labels.csv`). The runner refuses to start while any
  label is unverified.
- **Images used:** 352. Ovate 172, Lanceolate 81 and Cordate 99. Leaves that
  match none of the three shapes are left out.
- **Preprocessing:** a square crop around the leaf, taken from the photo
  itself, so the leaf keeps its proportions. Images are resized to 128 × 128,
  and the normalisation statistics come from the training images only.

### Species-grouped folds

| Test fold | Lanceolate | Cordate | Ovate | Images |
|---|---|---|---|---|
| 0 | Polyalthia longifolia | Bixa orellana | Acalypha wilkesiana, Jasminum sambac | 119 |
| 1 | Bambusa bambos | Thespesia populnea | Mussaenda cv Marmalade, Bougainvillea glabra | 122 |
| 2 | Mangifera indica | Hibiscus rosa-sinensis (+ a few Epipremnum, Mirabilis) | Lantana camara (+ a few Epipremnum, Mirabilis) | 111 |

All images of a species are in the same fold. Epipremnum aureum and Mirabilis
jalapa have images in both Ovate and Cordate, because labels follow each
leaf's outline and not the species.

## 3. Method

### Part A: forward pass in NumPy

Convolution (as cross-correlation), ReLU, max pooling, flatten, a dense layer,
softmax (with the maximum subtracted first) and cross-entropy (computed through
log-sum-exp) are written in NumPy and checked against `torch.nn.functional`
(`tests/test_numpy_cnn.py`). Details:
[part_a_numpy_forward_pass.md](part_a_numpy_forward_pass.md).

### Part B: two CNNs trained from scratch

Both networks share the same backbone: four blocks, each a 3 × 3 convolution
(no bias) → batch normalisation → ReLU → 2 × 2 max pooling, with 16, 32, 64 and
128 channels. That is 97,680 parameters. **Only the head differs:**

| Model | Head | Parameters |
|---|---|---|
| FlattenCNN | flatten the 128 × 8 × 8 map (8,192 numbers) → dropout 0.3 → dense 8,192 → 3 | 122,259 |
| GapCNN | global average pooling to 128 numbers → dropout 0.3 → dense 128 → 3 | 98,067 |

**Training:**

- seeded He initialisation, with no pretrained weights;
- Adam (learning rate 1e-3, weight decay 1e-4), batch size 32;
- class-weighted cross-entropy, w_c = N / (K · N_c);
- augmentation: the 8 rotations and flips of the square, plus ±20 % brightness
  and contrast;
- a hand-written training loop, with no DataLoader and no training framework.

Details: [part_b_models_and_training.md](part_b_models_and_training.md).

### Evaluation protocol

For each architecture, each test fold k and each seed (0, 1, 2):

1. **Inner runs:** train on one of the two training folds and validate on the
   other, in both directions, for up to 60 epochs.
2. **Choose the number of epochs** from those inner validation curves only:
   highest mean balanced accuracy, smoothed over 3 epochs.
3. **Final run:** train on both training folds for that number of epochs.
4. **Test once** on fold k.

The test species never influence training or the choice of epochs; a test with
marked synthetic images checks this. The metrics are **balanced accuracy**
(mean per-class recall; chance is 0.333) and **macro-F1**, because the classes
are unequal in size.

In total, 2 architectures × 3 folds × 3 seeds × (2 inner runs + 1 final run) =
54 trainings, on a CPU.

## 4. Results

### 4.1 Architecture comparison

| Model | Balanced accuracy, mean ± sd over folds | Macro-F1 | sd over seeds |
|---|---|---|---|
| **FlattenCNN** | **0.665 ± 0.040** | 0.616 ± 0.075 | 0.027 |
| GapCNN | 0.486 ± 0.015 | 0.460 ± 0.021 | 0.084 |

![Test balanced accuracy per fold](../results/main_color/figures/arch_comparison.png)

| Model | Fold 0 | Fold 1 | Fold 2 |
|---|---|---|---|
| FlattenCNN | 0.711 | 0.646 | 0.638 |
| GapCNN | 0.482 | 0.474 | 0.503 |

The table shows balanced accuracy, as a mean over seeds.

FlattenCNN scored higher than GapCNN in **all 9 (fold, seed) pairs**, by 0.179
on average. With only 3 folds this is a consistent pattern, not a significance
test.

FlattenCNN is also more stable from seed to seed. All three of its seeds give
the same prediction for 265 of the 352 images (75 %); for GapCNN that is 192
(55 %).

When only the images whose automatic leaf mask passed quality checks
(`mask_ok`) are scored, the result is FlattenCNN 0.667 ± 0.047 and GapCNN
0.528 ± 0.061. The ranking is the same.

### 4.2 Per-class results (pooled over folds, mean over seeds)

| Class | FlattenCNN recall | GapCNN recall |
|---|---|---|
| Ovate (172) | 0.60 | 0.55 |
| Lanceolate (81) | **1.00** | 0.66 |
| Cordate (99) | 0.36 | 0.24 |

![FlattenCNN confusion matrix](../results/main_color/figures/cm_flatten.png)
![GapCNN confusion matrix](../results/main_color/figures/cm_gap.png)

**FlattenCNN, pooled confusion matrix.** Rows are the true class, columns the
predicted class.

| true \ pred | Ovate | Lanceolate | Cordate |
|---|---|---|---|
| Ovate | 103.7 | 1.0 | 67.3 |
| Lanceolate | 0.0 | 81.0 | 0.0 |
| Cordate | 63.7 | 0.0 | 35.3 |

### 4.3 Learning curves

![FlattenCNN learning curves, fold 1](../results/main_color/figures/learning_flatten_fold1.png)

**Both models overfit strongly.**

- **Training accuracy:** after the final runs, balanced training accuracy is
  0.91 to 0.99 for FlattenCNN and 0.83 to 0.97 for GapCNN.
- **Validation:** balanced accuracy stays far below training accuracy. At epoch
  60, its mean over the inner runs is 0.51, 0.77 and 0.60 for FlattenCNN
  (folds 0, 1, 2) and 0.47, 0.54 and 0.40 for GapCNN. The curves are noisy and
  mostly level off; only FlattenCNN on fold 1 shows a clear early peak (0.84 at
  epoch 10) followed by a drop. The mean validation loss is higher at epoch 60
  than at epoch 5 in all six cases.
- **Chosen epochs:** FlattenCNN 58, 10 and 21; GapCNN 52, 7 and 43. The
  validation curves are noisy, so on some folds the smoothed maximum lands late.

The figures are in `results/main_color/figures/learning_*.png`, one per model
and fold.

## 5. Failure analysis

### 5.1 Ovate and Cordate are the main confusion

For FlattenCNN, nearly all errors are Ovate ↔ Cordate (393 of 396 wrong
predictions over the three seeds). For GapCNN it is 414 of 543; the other 129
involve Lanceolate (section 5.4). FlattenCNN never mislabelled a
Lanceolate leaf; only one non-Lanceolate leaf (an Epipremnum) was called
Lanceolate. The two shapes differ mainly at the **base of the
leaf**: a Cordate leaf has a notch where the stalk joins, an Ovate leaf is
rounded there. The rest of the outline (broad, widest below the middle,
pointed tip) is much the same.

**Per test species** (FlattenCNN, fraction of the species' images given each
label):

| Species (true class) | Predicted Ovate | Predicted Cordate | Comment |
|---|---|---|---|
| Hibiscus rosa-sinensis (Cordate) | **1.00** | 0.00 | every image wrong |
| Bixa orellana (Cordate) | 0.71 | 0.29 | mostly wrong |
| Thespesia populnea (Cordate) | 0.23 | **0.77** | the only Cordate species mostly right |
| Bougainvillea glabra (Ovate) | 0.04 | **0.96** | almost every image wrong |
| Mussaenda cv Marmalade (Ovate) | 0.30 | 0.70 | mostly wrong |
| Lantana camara (Ovate) | **1.00** | 0.00 | correct |
| Jasminum sambac (Ovate) | **0.92** | 0.08 | correct |

The errors depend strongly on the **species**. Some species are entirely or
almost entirely right (Lantana, Jasminum) or wrong (Hibiscus, Bougainvillea);
others are split about 70/30 (Bixa, Mussaenda, Thespesia). This suggests that
the model learned features that separate the *training* species but do not
carry over reliably to new ones.

### 5.2 The errors are confident

The FlattenCNN failure gallery, `results/main_color/figures_private/failures_flatten.png`,
is not committed because it contains dataset photos. Its most confident
mistakes are Hibiscus and Bixa leaves called Ovate with probability 1.00. Many
of those leaves show a visible but **shallow** notch at the base.

Over the whole test set:

- the median confidence of FlattenCNN's wrong predictions is 0.99, and 74 % of
  them are above 0.9;
- for GapCNN the median is 0.79, and 35 % are above 0.9.

So FlattenCNN's probabilities cannot be trusted to flag its own mistakes.

### 5.3 Possible causes

These are explanations, not tested results.

1. **The notch is small at this resolution.** At 128 px the basal notch covers
   only a few pixels, and four 2 × 2 poolings reduce the image to 8 × 8. A
   shallow notch, as in Hibiscus, may not survive this.
2. **Few training species per class.** Each final training set holds only two main
   Cordate species (plus, for test folds 0 and 1, 8 images from two others). With so few, colour, texture, vein pattern or leaf
   size can separate the classes as easily as the notch can. Bougainvillea
   (Ovate) being called Cordate 96 % of the time suggests the model uses such
   non-shape features. The silhouette variant, which removes colour and
   texture, was designed to test this but was not run.
3. **Borderline labels.** Some leaves are hard to place, even for a person,
   between "rounded base" and "shallow notch". Epipremnum and Mirabilis have
   leaves of both classes. Part of the Ovate/Cordate error may reflect a
   genuinely unclear boundary.

### 5.4 Why GapCNN does worse (interpretation)

GapCNN's largest extra loss compared with FlattenCNN is on **Lanceolate**:
recall 0.66 against 1.00. It labels 48 % of *Polyalthia longifolia* and 37 % of
*Mangifera indica* as Ovate.

Lanceolate means long and narrow. The flatten head gives each of the 8 × 8
positions its own weights, so it can see *where* in the image the leaf has edges and how far it extends.
Global average pooling keeps only the average strength of each channel and
throws away the positions. That would make "long and narrow" harder to tell
apart from "broad".

This fits the results, but it was not isolated. FlattenCNN also has 24,192 more
parameters, so the comparison changes the head *and* the size.

### 5.5 Data-quality issues

- **Second leaves:** several *Mangifera indica* crops include part of a second
  leaf at the image edge.
- **Lanceolate:** each fold contains just one Lanceolate species. The perfect
  Lanceolate score therefore rests on three species, and elongation is a very
  easy cue.

## 6. What the network learned (filters and feature maps)

- **First-layer filters** (`results/main_color/figures/filters_*.png`): 16
  colour filters of 3 × 3 per model. They are hard to read: they do not look
  like clean edge or colour detectors. With 3 × 3 filters followed by batch
  normalisation, this is not unusual, and no claim is made that they detect
  specific shapes.
- **Feature maps** (`results/main_color/figures_private/featuremaps_*.png`,
  kept local because they show dataset photos): one test image per class,
  passed through each trained model.

## 7. Conclusions

1. A CNN trained from scratch on 352 images, for leaves of **unseen species**,
   reaches a balanced accuracy of **0.665** (FlattenCNN), well above chance
   (0.333).
2. **The head matters:** FlattenCNN beats GapCNN in all 9 (fold, seed) pairs
   (0.665 against 0.486).
3. **Lanceolate is solved; Ovate against Cordate is not.** The models do no
   better than chance at the basal-notch distinction on new species, and
   errors cluster by species.
4. **Overfitting is the central limitation:** high training
   accuracy, but much lower accuracy on unseen species.

## 8. Limitations

- Only 3 folds, with one Lanceolate and one main Cordate species per fold.
  The fold scores describe transfer to *those* species; the spread between
  folds is large.
- 352 images and 13 species in total. This is small for training from scratch.
- The epoch count is chosen on inner folds of about 110 to 120 images, but
  the final models train on about 230, so the choice is approximate.
- The architecture comparison changes the head and also the number of
  parameters.
- Only the colour variant was run. The causes in section 5.3 are hypotheses.

## 9. Future work

1. Run the **silhouette** variant to test whether colour and texture drive the
   Ovate/Cordate errors (the code exists: `--variant silhouette`).
2. Use a higher input resolution, or a crop around the leaf base, so the notch
   covers more pixels.
3. Add more Cordate and Ovate species: this matters more than adding more
   images per species.
4. Use stronger regularisation (more dropout, more augmentation) and calibrate the
   probabilities so that confident mistakes become rarer.
5. Compare against a GAP model with a matched number of parameters, to
   separate the effect of the head from the effect of size.

## 10. Reproducing

```powershell
.\.venv\Scripts\python.exe -m src.data.splits
.\.venv\Scripts\python.exe -m src.experiments.cv --name main_color --variant color
.\.venv\Scripts\python.exe -m src.evaluation.report results/main_color
.\.venv\Scripts\python.exe -m src.visualization.make_figures results/main_color
```

The run took about 55 minutes on this machine's CPU, with torch 2.15.0+cpu.
The images must be downloaded and preprocessed locally first (see README).
