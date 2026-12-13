# How the image labels were reviewed

This explains how `dataset/labels/reviewed_index.csv` was produced and what its
confidence values mean. The review covers 891 Level-0 images from the
Indic-Leaf dataset: the original 825 (27 species, Day 1) and 66 added in
Phase 2 (Mangifera indica 34, Allamanda cathartica 32; see the last section).

**Status: AI-reviewed, not human-verified.** Claude (an AI assistant) made
every visual judgement. A human reviewer still has to confirm the labels,
using `dataset/labels/uncertain_cases.csv` first.

## Why a review was needed

Indic-Leaf gives one shape attribute per species (in `leaf_attributes.json`),
not one per image. A species-level label can be wrong for a species as a
whole, and it can be wrong for individual leaves (folded, damaged, unusual
specimens). The labels were therefore judged from what the photographs show.

## Shape definitions used

| Label | What the outline must show |
|---|---|
| Ovate | egg-shaped, broadest below the middle (towards the petiole), no basal sinus; length about 1.2 to 2.5 times the width |
| Lanceolate | narrow, at least about 3 times as long as wide, broadest below the middle and tapering to the apex (applied strictly in Phase 2, see below) |
| Cordate | heart-shaped: a visible notch (sinus) at the petiole between two rounded basal lobes |
| Other | anything else: elliptic (broadest at the middle), obovate (broadest above the middle), oblong, linear (more than about 8 times as long as wide), or unclear (folded, wilted, damaged) |

## Three sources of evidence

1. **Automatic measurements** (`src/data/leaf_mask.py`, `src/data/morphometrics.py`,
   run by `src/data/auto_review.py`). Each photo is segmented into a leaf
   mask. The measurements are taken from the blade with the stalk and tip
   removed:
   - aspect ratio;
   - where the blade is widest, relative to the middle (`widest_offset`);
   - the depth of any notch at either end of the main axis (`end_notch_ratio`);
   - solidity.

   A fixed rule turns these into a suggestion: Cordate, Lanceolate, Other
   (linear), Other (elliptic-like), Egg-shaped or Uncertain. The masks do
   not reliably include the petiole, so the measurements cannot tell which
   end is the base. "Egg-shaped" therefore means ovate *or* obovate.
2. **Species-level visual review.** For every species, Claude looked at a QC
   sheet showing all its photos, 220 px each, with the detected outline drawn
   in green. It then recorded what the leaves of that species look like in
   these photographs. This call becomes the default label for every image of
   that species.
3. **Image-level visual review.** Images that differ from their species
   default get their own call; there are 38 of these. Examples: folded or
   wilted leaves, and the three clearly heart-shaped Mirabilis leaves. For
   the disputed groups, Claude also looked at the original photographs at
   420 px: Hibiscus base notches, Mirabilis bases, the small variegated
   Epipremnum leaves, and ovate versus elliptic in Jasminum, Allamanda,
   Neolamarckia, Ocimum, Ficus, Lantana, Buxus and Citrus.

Where the outline does not follow the leaf edge, the image is marked
`mask_ok = False`; there are 117 of these. Common causes are:
- dark or low-saturation blades;
- red or variegated colouring;
- glare.

The label still describes the leaf in the photo. Only the measurements are
treated as unreliable. These masks matter for the later silhouette
experiment.

## Confidence score

The score is a rule-based number from 0.30 to 0.97. It is **not a
probability**, and it has not been calibrated against human labels. It is
built in four steps:

1. **Start from how clear the visual evidence is:**

   | Visual clarity | Start |
   |---|---|
   | High: unambiguous shape across the sheet | 0.90 |
   | Medium: clear, but with some variation between leaves, or a continuum with a neighbouring shape | 0.75 |
   | Low: mixed species, small leaves in the frame, or a shape that sits between two classes | 0.60 |

2. **Compare with the automatic measurement:**
   - If the mask is unreliable, subtract 0.05; the measurement is not used.
   - If the measurement supports the label, add 0.05. Examples: Cordate
     with a detected notch; Lanceolate with an aspect ratio of 3 or more.
   - If it leans to a neighbouring shape, subtract 0.05. Examples: Ovate
     with an elliptic-like measurement; Cordate with an egg-shaped
     measurement, where a shallow notch was missed.
   - If it contradicts the label, subtract 0.10. Example: a Cordate label
     where the measurement says Lanceolate.
   - If the measurement came out Uncertain, subtract 0.05.
3. **Borderline aspect ratio:** subtract 0.05 when the aspect ratio is
   between 2.7 and 3.3 and the label is Lanceolate or Other. These leaves
   sit at the lanceolate boundary.
4. **Unclear outline:** folded, wilted or damaged leaves are fixed at 0.40.

The levels are High (0.80 or more), Medium (0.65 to 0.79) and Low (below
0.65). The column `confidence_trace` records the steps for each image.

## Proposed inclusion (to be confirmed on Day 2)

`proposed_include = True` when all of these hold:
- the label is Ovate, Lanceolate or Cordate;
- the species is not quarantined;
- the confidence is not Low.

No image is deleted or moved. Excluded images stay in place and keep their
row and their reason.

## What was not done

- `dataset/interim/image_review.csv`, the human review sheet, was not
  modified. Its decision columns are still empty for a human reviewer.
- The raw images and the original manifest were not modified.
- No pretrained or learned model was used for labelling. The measurements
  are fixed geometric rules, and the visual review was done by Claude
  looking at the images.

## Known limits

- Most judgements were made from 220 px thumbnails. Fine margin detail and
  shallow notches can be missed at that size.
- Ovate versus elliptic is a continuum. Where the petiole is not visible,
  the broad end could not always be identified.
- Visual calls are per species with exceptions, so a species with mixed
  shapes gets one default. Allamanda, Ocimum and Neolamarckia are the
  clearest cases. Their egg-shaped individuals were not split out one by
  one.

## Phase 2: added species, reviewed image by image

Two species were downloaded after the Day 1 review to add Lanceolate
examples: Mangifera indica (`41_mango`, 34 images) and Allamanda cathartica
(`67_golden_trumphet`, 32 images). Both are "Elliptical" in the metadata.
`src/data/fetch_level0.py` downloaded them and recorded source URL, size,
dimensions, EXIF orientation and SHA-256 in
`dataset/raw/indic_leaf_manifest_phase2.csv`. The original 825 files and the
original manifest were not changed; `tests/test_raw_data.py` checks their
hashes.

**Each new image was judged on its own** (`INDIVIDUAL_CALLS` in
`src/data/visual_review.py`). No species default was applied, and the build
fails if any Phase 2 image lacks an individual call.

**Strict Lanceolate rule used for these images:**
- at least about 3.3 times as long as wide, **and**
- broadest in the half towards the petiole, tapering to a pointed apex.

Narrow leaves that fail the rule go to Other:
- 3.0 to 3.3 times as long as wide: borderline. Labelled Lanceolate with Low
  clarity, which excludes them.
- narrow but broadest at the middle: *narrowly elliptic*.
- broadest towards the apex: *oblanceolate*.

**Results:**

| Species | Lanceolate (eligible) | Lanceolate Low (excluded) | Other | Outline not segmented |
|---|---|---|---|---|
| Mangifera indica | 18 | 7 | 9 (4 narrowly elliptic, 2 oblanceolate, 2 elliptic, 1 unclear) | 20 |
| Allamanda cathartica | 0 | 3 | 29 (28 narrowly elliptic, 1 oblanceolate) | 2 |

Allamanda leaves are narrow but symmetric, so under the strict rule the
species contributes no Lanceolate images. Mango masks often miss dark or
yellow-green parts of the blade. Those images lose the measurement
adjustment (−0.05) and the visual call is used alone.

**EXIF orientation:** 26 of the 66 new photos carry an orientation tag
(6, 8 or 3). The 825 originals all have orientation 1. OpenCV's `imread`
applies the tag, and a test checks that it gives the same pixels as
Pillow's `exif_transpose`.

