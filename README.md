# Leaf Shape Classification Using a Custom Convolutional Neural Network

An individual university project that classifies leaf images into three
botanical shapes, **ovate**, **lanceolate** and **cordate**, and evaluates the
model on plant species it has never seen.

## Current status (Day 10 of 10)

| Component | State |
|---|---|
| Dataset pipeline: download checks, leaf segmentation, measurements, preprocessing, species-grouped folds | Complete, with tests |
| Shape labels | All 352 images used were reviewed by the author (`dataset/labels/human_review.csv`) |
| Part A: CNN forward pass in NumPy | Implemented and tested against PyTorch |
| Part B: two CNNs and a hand-written PyTorch training loop | Implemented and tested ([docs](docs/part_b_models_and_training.md)) |
| Experiments and evaluation | Colour variant done: 3 folds × 3 seeds ([results](results/main_color/report.md)); grayscale and silhouette variants not run |
| Final report | [docs/final_report.md](docs/final_report.md) |

## Results in brief

Balanced accuracy on species never seen in training (chance 0.333), mean ± sd
over 3 folds:

| Model | Balanced accuracy | Macro-F1 |
|---|---|---|
| FlattenCNN | 0.665 ± 0.040 | 0.616 ± 0.075 |
| GapCNN | 0.486 ± 0.015 | 0.460 ± 0.021 |

FlattenCNN scored higher in all 9 fold/seed pairs. It recognised every
Lanceolate leaf, but Ovate and Cordate were often confused, depending strongly on the
species. The analysis and limitations are in the
[final report](docs/final_report.md).

## Objectives

- **Part A:** implement convolution, ReLU, pooling, flattening, a dense layer,
  softmax and the loss in NumPy, showing intermediate outputs.
- **Part B:** design two CNNs in PyTorch with random initial weights and a
  hand-written training loop. No pretrained models or training wrappers.
- **Experiments:** compare the architectures under the same conditions, then
  analyse errors, robustness and performance on unseen species.

## Dataset

Images come from the [Indic-Leaf dataset](https://github.com/vamsidharmuthireddy/Indic-Leaf-Dataset)
(Level-0: one leaf on plain paper, photographed with a phone). Its repository
declares no license, so **images are not stored or redistributed here**. Only
label files are tracked.

891 images from 29 species were downloaded. Indic-Leaf gives one shape
attribute per species, not per image, so each image was given a shape label
from its visible outline, using automatic measurements and AI-assisted visual
review (see [docs/dataset/label_review_method.md](docs/dataset/label_review_method.md)).
These AI-assisted suggestions in `reviewed_index.csv` stay marked
`human_verified = False`. The author then reviewed every image used, and the
decisions are in `human_review.csv` and `final_labels.csv`. Leaves that fit none of the three shapes
are labelled *Other* and left out. Under the current suggestions, 352 images
are eligible: Ovate 172 (7 species), Lanceolate 81 (3 species), Cordate 99
(3 main species plus 2 with a few images).

| File | Content |
|---|---|
| `dataset/labels/reviewed_index.csv` | one row per image: measurements, suggested label, confidence, inclusion |
| `dataset/labels/human_review.csv` | the author's decision for each of the 352 images |
| `dataset/labels/final_labels.csv` | AI columns plus the human decision; used by the folds and the experiments |
| `dataset/labels/uncertain_cases.csv` | images that need a human look |
| `docs/dataset/species_consistency_report.md` | metadata label vs visual evidence, per species |
| `dataset/splits/species_folds.csv` | eligible images and their species-grouped test fold |
| `docs/dataset/evaluation_design.md` | how models will be evaluated on unseen species |

To rebuild them from the local images, run in order:

```powershell
.\.venv\Scripts\python.exe -m src.data.catalogue       # combined raw manifest (891 images)
.\.venv\Scripts\python.exe -m src.data.auto_review     # masks, measurements, QC sheets
.\.venv\Scripts\python.exe -m src.data.visual_review   # reviewed index and reports
.\.venv\Scripts\python.exe -m src.data.preprocess      # 128 px color, gray, silhouette (local only)
.\.venv\Scripts\python.exe -m src.data.splits          # species-grouped folds
```

The Phase 2 images (Mangifera indica, Allamanda cathartica) were fetched with
`src.data.fetch_level0`. It downloads only approved species folders and
refuses to overwrite existing files. Preprocessing crops a square around the
leaf from the photo itself, so leaf proportions are kept and no padding band
reveals the aspect ratio.

## Part A: NumPy forward pass

`src/models/numpy_cnn.py` implements convolution, ReLU, max pooling, flatten,
a dense layer, softmax and cross-entropy in NumPy, and chains them into one
forward pass that keeps every intermediate result. The maths, shapes and
design decisions are in [docs/part_a_numpy_forward_pass.md](docs/part_a_numpy_forward_pass.md).
`tests/test_numpy_cnn.py` checks each operation against worked examples and
against `torch.nn.functional`. `notebooks/01_numpy_forward_pass.ipynb` runs one
real leaf through the network with random (untrained) weights and shows each
stage. Its output probabilities are not predictions. Clear the notebook's
outputs before committing, because they embed a dataset image.

### Running the notebook in VS Code

1. Install the VS Code extensions **Python** (`ms-python.python`) and
   **Jupyter** (`ms-toolsai.jupyter`).
2. Install the notebook kernel into the project environment (it is not in
   `requirements.txt`):

   ```powershell
   .\.venv\Scripts\python.exe -m pip install ipykernel
   ```

3. Open `notebooks/01_numpy_forward_pass.ipynb`, click **Select Kernel** at the
   top right and choose the `.venv` interpreter of this project.
4. Click **Run All**. The notebook finds the project root by itself and needs
   the local preprocessed images in `dataset/processed/color_128/`.
5. Before committing, click **Clear All Outputs** and save.

## Structure

| Folder | Purpose |
|---|---|
| `dataset/` | Label files; images stay local |
| `docs/` | Method notes and reports |
| `notebooks/` | Demonstrations and exploration |
| `src/` | Source code: data, models, training, evaluation, visualization |
| `experiments/` | Experiment configurations |
| `results/` | Figures and metrics from actual runs |
| `models/` | Trained weights (local only) |
| `tests/` | Checks and tests |

## Setup

Requires Python 3.13. The pinned packages are for Windows and run on the CPU.
In PowerShell, from the project folder:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe tests\check_environment.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Use of AI assistance

**AI Assistance:** AI tools were used for coding assistance, debugging, documentation, and preliminary dataset-label suggestions. The student is responsible for reviewing, understanding, testing, and explaining the final implementation.
