# Parts 5 and 6: experiments and analysis (how to run)

**Status:** the colour variant has been run on the 352 human-verified images
(`results/main_color/`); the results and their analysis are in
[final_report.md](final_report.md). The grayscale and silhouette variants have not been run.
The runner refuses to start while any label it would use has `human_verified = False`.

| File | Content |
|---|---|
| `src/experiments/cv.py` | species-grouped cross-validation: inner runs, epoch choice, final runs, one test evaluation |
| `src/evaluation/report.py` | tables: per fold, mean ± sd, paired comparison, pooled confusion matrix, per species, mask_ok subset |
| `src/visualization/plots.py` | figure functions |
| `src/visualization/make_figures.py` | draws all figures for a finished run |
| `tests/test_experiments.py` | 11 tests, synthetic data only |
| `src/data/review_page.py`, `src/data/apply_review.py` | label review page and the step that applies its decisions (tests: `tests/test_review.py`) |

## Procedure (per run, for each architecture and each test fold k)

1. **Inner runs:** for each seed and each of the two training folds v, train on the other
   training fold and validate on v, for up to `--max-epochs` epochs.
2. **Choose the epoch count** from the inner validation curves only: the highest mean
   validation balanced accuracy over all inner runs, smoothed over 3 epochs; ties go to
   the smaller count.
3. **Final runs:** for each seed, train on both training folds for that many epochs.
4. **Test once** on fold k. Its species were never seen in steps 1 to 3.

A test checks with marked synthetic images that no training or validation call ever
receives a test-fold image, and that every image is predicted once per architecture and
seed, by the model of its own fold.

Default: 3 seeds, at most 60 epochs. Per variant: 2 architectures × 3 folds × 3 seeds ×
(2 inner + 1 final) = 54 trainings. Estimated time on this CPU: about 20 to 30 minutes.

## Label review (must come first)

```powershell
# 1. build the review page for the 352 images the experiments use
.\.venv\Scripts\python.exe -m src.data.review_page
```

Open `dataset/interim/label_review.html` in a browser (offline). Judge each leaf outline;
the AI suggestion has a dashed border. Keys: Enter = agree with the AI, 1 to 5 = Ovate,
Lanceolate, Cordate, Other, Unsure. Decisions are saved in the browser as you go. Then
**Export CSV** and save the file as `dataset/labels/human_review.csv`.

```powershell
# 2. apply the decisions: writes dataset/labels/final_labels.csv
.\.venv\Scripts\python.exe -m src.data.apply_review
```

`reviewed_index.csv` (the AI layer) is never changed. `final_labels.csv` holds the AI
columns plus the human decision, with the AI suggestion kept in `ai_final_shape`. From
then on `src.data.splits` and the runner read `final_labels.csv`. Images marked Unsure are
left out and stay unverified. Commit `human_review.csv` and `final_labels.csv`: they are
label data, with no photos.

## Commands, after the label review

```powershell
# 1. rebuild the folds from the reviewed labels
.\.venv\Scripts\python.exe -m src.data.splits
# 2. run the experiment (colour images first)
.\.venv\Scripts\python.exe -m src.experiments.cv --name main_color --variant color
# 3. tables and figures
.\.venv\Scripts\python.exe -m src.evaluation.report results/main_color
.\.venv\Scripts\python.exe -m src.visualization.make_figures results/main_color
# optional, if time allows: the gray and silhouette variants
.\.venv\Scripts\python.exe -m src.experiments.cv --name main_gray --variant gray
.\.venv\Scripts\python.exe -m src.experiments.cv --name main_silhouette --variant silhouette
```

## Outputs (`results/<name>/`)

| File | Commit? |
|---|---|
| `summary.json`, `predictions.csv`, `histories.json`, `report.md` | yes: numbers only |
| `figures/` (learning curves, confusion matrices, architecture comparison, first-layer filters) | yes: no dataset photos |
| `figures_private/` (feature maps, failure gallery) | **no**: contains dataset photos; ignored by Git |
| `models/*.pt` | no: ignored by Git |

`--allow-unverified` runs anyway and marks every output PROVISIONAL (report banner,
figure titles, `summary.json`). Use it only to test the pipeline, never for reported results.

## Known limitations

- 3 folds, one Lanceolate species each: fold scores describe transfer to that species,
  and the spread is large. The paired comparison is descriptive, not a significance test.
- The epoch count is chosen on inner folds of about 110 to 120 training images, smaller
  than the final training set of about 230, so the choice is approximate.
- Observed in the dry run's failure gallery: several *Mangifera indica* crops contain a
  second leaf cut off at the image edge. Worth checking during the label review.
