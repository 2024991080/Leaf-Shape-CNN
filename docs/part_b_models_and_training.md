# Part B: two CNNs and a hand-written training loop

**Status:** implemented and tested; to be reviewed by the student. No experiment has been
run yet. The labels are still AI-suggested (`human_verified = False`), so no accuracy
figure from this code is a result until the label review is done and Part 5 is run.

| File | Content |
|---|---|
| `src/models/cnns.py` | the two architectures and their from-scratch initialisation |
| `src/training/data.py` | image loading, normalisation, augmentation, mini-batches |
| `src/training/train.py` | the training loop, evaluation, command line |
| `src/evaluation/metrics.py` | confusion matrix, balanced accuracy, macro-F1 |
| `tests/test_cnns.py`, `tests/test_training.py` | 18 tests |

## 1. The two architectures: one controlled difference

Both networks share the same convolutional backbone. Only the classifier head differs, so
a difference in results can be attributed to the head and not to anything else.

**Backbone (both):** four blocks of conv 3 × 3 (padding 1) → BatchNorm → ReLU → max-pool 2 × 2.

| Stage | Output shape (colour input) | Parameters |
|---|---|---|
| input | (N, 3, 128, 128) | |
| block 1, 16 filters | (N, 16, 64, 64) | 432 + 32 |
| block 2, 32 filters | (N, 32, 32, 32) | 4 608 + 64 |
| block 3, 64 filters | (N, 64, 16, 16) | 18 432 + 128 |
| block 4, 128 filters | (N, 128, 8, 8) | 73 728 + 256 |
| **backbone total** | | **97 680** |

**Heads:**

| | FlattenCNN | GapCNN |
|---|---|---|
| operation | flatten → dropout 0.3 → dense | global average pool → dropout 0.3 → dense |
| features into the dense layer | 128 × 8 × 8 = 8 192 | 128 |
| head parameters | 24 579 | 387 |
| **total parameters** | **122 259** | **98 067** |
| keeps spatial layout? | yes: each of the 64 positions has its own weights | no: each channel is averaged over all positions |

**Why this comparison?** Leaf shape is about spatial layout: an ovate leaf is broadest
*below the middle*, a cordate leaf has a notch *at the base*. The flatten head can use
where a feature occurs. The GAP head cannot, but it has 63 times fewer weights in its head,
which may generalise better from about 230 training images. The experiment asks which of
these effects wins on species the network has never seen.

**Receptive field.** After four blocks, each of the 8 × 8 output positions sees a 46 × 46
pixel patch of the input, about a third of the image. The flatten head combines these
patches by position; the GAP head only by average.

## 2. Design decisions

| Decision | Reason |
|---|---|
| He (Kaiming) normal initialisation, std = √(2 / fan_in); BatchNorm γ = 1, β = 0 | Weights start at random, in a range where the activations keep their size through ReLU layers. `init_weights` sets every parameter explicitly from a seeded generator; no pretrained weights exist anywhere in the code. |
| BatchNorm after each conv; conv without bias | BatchNorm normalises each channel over the mini-batch, which makes training from scratch faster and less sensitive to the learning rate. Its shift β replaces the conv bias. |
| Dropout 0.3 before the dense layer | Small dataset: dropout randomly zeroes features during training, so the dense layer cannot depend on a few of them. |
| Adam, learning rate 1e-3, weight decay 1e-4, batch size 32 | Standard, robust settings for small CNNs trained from scratch. Kept identical for both architectures. |
| Class-weighted cross-entropy, w_c = N / (K · N_c) | Classes are unequal; without weights the network can lower the loss by favouring Ovate. |
| Augmentation: the 8 rotations/mirrors of the square; brightness and contrast ± 20 % (not for silhouettes) | Leaves lie in every orientation in the photos, and rotating a leaf does not change its shape class. 90° steps need no interpolation and leave no empty corners. Jitter reduces the use of lighting, which differs between species sessions. |
| Normalisation statistics from the training images only | Using validation or test images would leak their statistics into training. |
| No DataLoader, no training wrapper | Every step of the input pipeline and the loop is in the project code and can be explained. |
| The test fold is never loaded by the training script | Inner runs validate on a training-side fold; final runs train and save without touching the test fold. Testing is a separate step (Part 5), so the test set cannot influence any training decision. |

## 3. The training loop (`train.py`)

For every epoch:

```
model.train()                       dropout on; BatchNorm uses batch statistics
for each shuffled mini-batch:
    x = normalise(augment(images))
    logits = model(x)               forward pass
    loss = weighted_cross_entropy(logits, labels)
    optimizer.zero_grad()           PyTorch adds gradients up, so clear last step's
    loss.backward()                 backpropagation: dL/dw for every weight
    optimizer.step()                Adam updates every weight
model.eval()                        dropout off; BatchNorm uses running statistics
with torch.no_grad(): validate      loss, confusion matrix, balanced accuracy, macro-F1
```

A history row (train and validation loss, accuracy, balanced accuracy, macro-F1,
confusion matrix, time) is recorded per epoch; this is what the learning curves in Part 5
will be drawn from.

Command line:

```powershell
# inner run: choose epochs. Train on fold 2, validate on fold 1, test fold 0 untouched
.\.venv\Scripts\python.exe -m src.training.train --arch gap --variant color --test-fold 0 --val-fold 1 --epochs 40 --out experiments/runs/gap_color_t0_v1
# final run: train on folds 1 + 2 and save the weights
.\.venv\Scripts\python.exe -m src.training.train --arch gap --variant color --test-fold 0 --epochs 25 --out experiments/runs/gap_color_t0_final
```

Each run writes `config.json`, `history.json` and `model.pt`. Weights (`*.pt`) are ignored
by Git.

## 4. How correctness was checked

- **Architectures:** output shapes for both heads and 1 or 3 input channels; backbone
  output 128 × 8 × 8; identical backbones; exact parameter counts; seeded, reproducible
  He initialisation.
- **Metrics:** confusion matrix, accuracy, balanced accuracy and macro-F1 equal
  scikit-learn's on 20 random cases.
- **Pipeline:** the 8 symmetries are distinct; augmentation without jitter only moves
  pixels; normalised training data has mean 0 and std 1; every image appears once per
  epoch; class weights; on the real data, no test species appears in a training set.
- **Training loop:** a small CNN learns three synthetic shapes (disk, ring, square): the
  loss at least halves and balanced accuracy reaches 0.8 or more. When the optimiser step
  was disabled on purpose, this test failed, so it does detect a broken loop. The same
  seed gives the same history twice.
- **Smoke run on the real images** (3 epochs, one inner split, AI-suggested labels): both
  architectures run end to end, about 0.4 s per epoch on the CPU. Its accuracy numbers are
  not results.

## 5. Questions to prepare for the demonstration

1. What is the one difference between the two networks, and why is that a controlled experiment?
2. What does global average pooling compute? What information does it throw away?
3. Count the parameters of block 4 and of each head.
4. Why does the conv layer have no bias here?
5. What do `model.train()` and `model.eval()` change?
6. Why is `optimizer.zero_grad()` needed? What would happen without it?
7. What does `loss.backward()` compute, and what does `optimizer.step()` do with it?
8. Why are the class weights N / (K · N_c)? What would the network do without them?
9. Why are rotations and mirrors allowed as augmentation for leaf shape? Which augmentation would be wrong?
10. Why are normalisation statistics computed on the training images only?
11. Why does the training script never load the test fold? How are the epochs chosen?
12. Why balanced accuracy instead of accuracy? What does a constant guess score?

## Authorship

Claude Code (AI) wrote this code, the tests and this document at the student's request.
Any statement that the student has reviewed or can explain it should be added by the
student after doing so.
