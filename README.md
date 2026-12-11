# Leaf Shape Classification Using a Custom Convolutional Neural Network

An individual university project that classifies leaf images into four botanical
shapes: **ovate**, **lanceolate**, **cordate** and **lobed**.

**Status:** environment setup. No data has been collected, no model has been
implemented, and there are no results yet.

## Objectives

- **Part A:** implement convolution, ReLU, pooling, flattening, a dense layer,
  softmax and the loss in NumPy, showing intermediate outputs.
- **Part B:** design a CNN in PyTorch with random initial weights and a
  hand-written training loop. No pretrained models or training wrappers.
- **Experiments:** compare a baseline with at least one architectural variation
  under the same conditions, then analyse errors and robustness.

## Planned dataset

Candidate images come from species datasets. Each image will be labelled by its
visible shape, because a species name is not a shape label. The target is about
160-200 images per class, depending on availability and quality.

| Source | License |
|---|---|
| [Flavia](https://flavia.sourceforge.net/) | None stated for the images |
| [Swedish Leaf](https://cvl.isy.liu.se/research/datasets/swedish-leaf) | None stated |
| [Folio](https://archive.ics.uci.edu/dataset/338) | CC BY 4.0 |

Images are not stored in this repository. Ambiguous leaves will be excluded,
duplicates checked, and at least one species per class kept only for testing.

## Structure

| Folder | Purpose |
|---|---|
| `dataset/` | Label files; images stay local |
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
```

## AI assistance

Claude Code (Anthropic) is used as a programming assistant and tutor. So far it
has researched candidate datasets, proposed the project plan, set up the
environment, and drafted this README, the configuration files and the
environment check. This section will be updated as the project progresses.
