# Demo guide

Preparation notes for the project demonstration. Each answer points to the file
and line where you can check it yourself. Before the demo, run every command
here once, and open each file mentioned.

## Before the demo (once)

```powershell
.\.venv\Scripts\python.exe -m pip install ipykernel      # notebook kernel, only once
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The tests must end with `OK`. In VS Code, keep these open in tabs:

- the notebook;
- `src/models/numpy_cnn.py`, `src/models/cnns.py` and `src/training/train.py`;
- `docs/final_report.md`.

## Suggested order (about 10 to 15 minutes)

| # | Show | What to say | Time |
|---|---|---|---|
| 1 | README, the "Results in brief" table | The task: 3 leaf shapes, tested on **unseen species**. The two models and their scores. | 1 min |
| 2 | Labels: `dataset/labels/human_review.csv` | Indic-Leaf gives one shape per species, and for some species it was wrong, so each image was labelled from its outline. AI suggestions came first; I then checked all 352 images. | 1 min |
| 3 | Part A notebook, **Run All** | One leaf goes through conv → ReLU → pool → conv → ReLU → pool → flatten → dense → softmax → loss in NumPy. Section 6 compares the result with PyTorch. The weights are random, so the output is not a prediction. | 3 min |
| 4 | `src/models/cnns.py` | Same backbone; the **only** difference is the head (flatten vs global average pooling). That is the controlled experiment. | 2 min |
| 5 | `src/training/train.py`, `train_one_epoch` | The hand-written loop (no training framework): forward → loss → `zero_grad` → `backward` → `step`. If time allows, run the short training command below. | 2 min |
| 6 | `results/main_color/figures/arch_comparison.png` | Flatten 0.665 vs GAP 0.486 balanced accuracy; Flatten won all 9 fold/seed pairs; chance is 0.333. | 1 min |
| 7 | `cm_flatten.png`, then the learning curves | Lanceolate is perfect; Ovate and Cordate get mixed up. Training reaches about 1.0 and validation stays near 0.5 to 0.8: overfitting. | 2 min |
| 8 | `figures_private/failures_flatten.png` | Hibiscus leaves called Ovate with confidence 1.00: the notch at the base is shallow. Errors depend strongly on the species. | 2 min |
| 9 | Filters and feature maps | What the network learned, and why the 3 × 3 filters are hard to interpret. | 1 min |

Live training command for step 5. It takes about 1 minute; Git ignores the
output folder.

```powershell
.\.venv\Scripts\python.exe -m src.training.train --arch flatten --test-fold 0 --val-fold 1 --epochs 5 --out dataset/interim/demo_run
```

## Likely questions

### Part A: NumPy

1. **What does convolution compute?**
   - For every output position, the filter is laid on a k × k window of every
     input channel, multiplied element by element and summed, and the bias is
     added. The window then slides by the stride.
   - Strictly, this is cross-correlation: the filter is not flipped, the same
     as in PyTorch.
   - See `conv2d` in [numpy_cnn.py:29](../src/models/numpy_cnn.py#L29).

2. **What is the output size of a convolution?** (H + 2·padding − k) / stride + 1.
   For example, 128 with k = 3 and padding = 1 gives 128.

3. **What do ReLU and max pooling do?**
   - ReLU keeps positive values and sets negative ones to 0.
   - 2 × 2 max pooling keeps the largest value in each 2 × 2 block, which
     halves the height and width.
   - Neither has any weights.

4. **Why subtract the maximum in softmax?**
   - exp() of a large logit overflows.
   - Subtracting the row maximum leaves the result unchanged, because it
     cancels in the fraction.
   - See [numpy_cnn.py:124](../src/models/numpy_cnn.py#L124).

5. **What is cross-entropy?**
   - L = −log p(true class). It is 0 when the model is certain and right, and
     grows without limit as that probability approaches 0.
   - It is computed from logits through log-softmax, so log(0) never happens.

6. **How do you know your NumPy code is correct?**
   - `tests/test_numpy_cnn.py` compares each operation with small worked
     examples and with `torch.nn.functional`.
   - Section 6 of the notebook does the same comparison on a real leaf.

### Part B: models and training

7. **What is the only difference between the two networks?**
   - The head.
   - FlattenCNN: 128 × 8 × 8 = 8,192 numbers → dropout → dense → 3.
   - GapCNN: the mean of each channel, 128 numbers → dropout → dense → 3.
   - Everything else is identical, so a difference in score comes from the head.

8. **Count the parameters.**

   | Block / head | Calculation | Parameters |
   |---|---|---|
   | Block 1 | 3·16·9 = 432, plus BatchNorm 2·16 = 32 | 464 |
   | Block 2 | 16·32·9 + 64 | 4,672 |
   | Block 3 | 32·64·9 + 128 | 18,560 |
   | Block 4 | 64·128·9 + 256 | 73,984 |
   | Backbone total | | 97,680 |
   | Flatten head | 8,192·3 + 3 | 24,579 |
   | GAP head | 128·3 + 3 | 387 |

   The totals are 122,259 and 98,067.

9. **Why does the convolution have no bias?** BatchNorm comes right after it,
   subtracts the mean (which would cancel a bias) and adds its own learned
   shift β. See [cnns.py:29](../src/models/cnns.py#L29).

10. **What do `model.train()` and `model.eval()` change?**
    - In training mode, dropout is on, and BatchNorm uses each batch's own
      statistics and updates its running averages.
    - In evaluation mode, dropout is off and BatchNorm uses the stored
      averages.

11. **Explain your training loop line by line.**
    See [train.py:55-77](../src/training/train.py#L55-L77):
    - `model(xb)`: the forward pass.
    - `loss_fn`: weighted cross-entropy.
    - `zero_grad()`: clears the old gradients. PyTorch *adds* new gradients to
      them, so without this step the old ones would pile up.
    - `backward()`: backpropagation computes ∂L/∂w for every weight.
    - `step()`: Adam updates the weights.

12. **Why use class weights N / (K · N_c)?**
    - Ovate has 172 images and Lanceolate 81.
    - Without weights, the network can lower the loss just by favouring Ovate.
    - The weights make each class count the same in total.

13. **Why rotations and mirrors as augmentation?**
    - A leaf's shape class does not change when the leaf is turned or flipped.
    - Stretching the image would be wrong: it changes the width-to-length
      ratio, which is exactly what separates the shapes.

14. **Why compute the normalisation mean and std from the training images
    only?** Using test images would leak information about them into training.

15. **How is the test set kept unseen?**
    - Folds are grouped by species, and the training script never loads the
      test fold.
    - The number of epochs is chosen from the inner validation runs only.
    - A test with marked synthetic images checks this.

16. **Why balanced accuracy?**
    - The classes are unequal in size. Always answering "Ovate" would give
      49 % accuracy but only 0.333 balanced accuracy.
    - Balanced accuracy is the mean recall over the classes.

### Results and failure analysis

17. **Why does Flatten beat GAP?**
    - Probably because the flatten head keeps *position*, so it can tell how
      far the leaf extends, and therefore whether it is long and narrow.
    - GAP averages the positions away. Its biggest extra loss is on Lanceolate
      (recall 0.66 against 1.00).
    - **Caveat:** this is an interpretation. Flatten also has 24,192 more
      parameters.

18. **Why are Ovate and Cordate confused?**
    - They differ mainly in the notch at the leaf base, which covers only a
      few pixels at 128 px.
    - Each training set has only 2 main Cordate species, so colour and texture
      can separate the classes just as well.
    - These are hypotheses. The silhouette run, which would test them, was not
      done.

19. **Is the model overfitting? How do you know?**
    - Yes. Training balanced accuracy reaches 0.91 to 0.99.
    - Validation stays much lower (0.40 to 0.77 at epoch 60), and the validation
      loss ends higher than it was at epoch 5 (see the learning curves).
    - Choosing the epoch count from validation limits the damage.

20. **What would you do with more time?** The silhouette run, a higher
    resolution, more species, stronger regularisation and a parameter-matched
    comparison (report section 9).

21. **What do the filters show?** 16 colour filters of 3 × 3. They are not
    clean edge detectors, and I don't claim they detect shapes. The feature
    maps show where each channel responds on a real leaf.

22. **Can you trust the model's confidence?** No. Half of FlattenCNN's wrong
    answers have a confidence of 0.988 or more, and 74 % are above 0.9.

### About AI assistance

23. **Which parts did AI do?**
    - Answer honestly, as in the README: AI tools helped with code, debugging,
      documentation and the first label suggestions.
    - The label decisions are yours.
    - Say only what you actually did. The examiner expects that you can explain
      every line; that is what this guide is for.

## Final check (the day before)

- [ ] Tests pass (`OK`).
- [ ] The notebook runs from start to end; afterwards, **Clear All Outputs**.
- [ ] I can answer questions 1 to 22 without reading the answers.
- [ ] I can point to `zero_grad`, `backward` and `step` in `train.py`.
- [ ] I know the main numbers: 0.665 and 0.486; Lanceolate 100 %; Hibiscus
      0 % correct.
- [ ] `git status` is clean and GitHub shows the latest commit.
