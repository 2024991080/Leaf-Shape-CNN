"""Combine the AI visual review with the automatic measurements into a reviewed index.

Run from the project root, after src.data.auto_review:
    .venv\\Scripts\\python.exe -m src.data.visual_review

Reads (never writes):
    every image listed by src.data.catalogue       (image_review.csv is left untouched)
    dataset/interim/auto_review/measurements.csv   automatic measurements
Writes:
    dataset/labels/reviewed_index.csv              one row per image, final proposed label
    dataset/labels/uncertain_cases.csv             rows that need a human look
    docs/dataset/species_consistency_report.md     metadata label vs visual evidence

Who made these judgements
-------------------------
The visual decisions below were made by Claude (an AI assistant) looking at the
QC sheets (220 px thumbnails with the detected outline drawn on) and, for the
disputed groups, at 420 px views of the original photographs. They are NOT
human-verified. Every row is written with human_verified = False.

How the decisions are structured
--------------------------------
1. SPECIES: what the leaves of each species look like in these photographs,
   judged from the whole sheet. This is the default for every image of it.
2. IMAGE_OVERRIDES: individual images that differ from their species default
   (folded leaves, the few true heart shapes in a mostly ovate species, ...).
   INDIVIDUAL_CALLS: the Phase 2 species (mango, Allamanda cathartica) have no
   species default; every image was judged on its own at about 400 px.
3. BAD_MASKS: images whose green outline does not follow the leaf edge. The
   label still describes the leaf; only the measurements are untrustworthy.

The confidence score is explained in docs/dataset/label_review_method.md.
"""
from __future__ import annotations

import csv
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from .catalogue import load_images

REVIEW_CSV = Path("dataset/interim/image_review.csv")
MEASURE_CSV = Path("dataset/interim/auto_review/measurements.csv")
INDEX_CSV = Path("dataset/labels/reviewed_index.csv")
UNCERTAIN_CSV = Path("dataset/labels/uncertain_cases.csv")
REPORT_MD = Path("docs/dataset/species_consistency_report.md")

REVIEWER = "Claude (AI) visual review + automatic measurements"
TARGET_CLASSES = ("Ovate", "Lanceolate", "Cordate")
CLARITY_BASE = {"H": 0.90, "M": 0.75, "L": 0.60}


@dataclass(frozen=True)
class Call:
    shape: str      # Ovate | Lanceolate | Cordate | Other
    detail: str     # sub-type, e.g. "elliptic", "linear", "unclear"
    clarity: str    # H | M | L : how clear the visual evidence is
    note: str


# ---------------------------------------------------------------- species level
SPECIES: dict[str, Call] = {
    "2_kadamba": Call("Other", "elliptic", "M",
        "elliptic to slightly obovate; widest near the middle (zoom-checked 01, 08, 22, 27)"),
    "4_spanish_cherry": Call("Other", "elliptic", "H",
        "elliptic, widest at the middle, acute at both ends"),
    "9_mandaram": Call("Cordate", "", "M",
        "broad blade with a basal sinus at the petiole; zoom-checked 08, 10, 13, 21, 24, 27, 29, 30, all show the sinus"),
    "15_ashokachettu": Call("Lanceolate", "", "H",
        "narrow, widest below the middle, long taper to the apex, wavy margin"),
    "17_lemon": Call("Other", "elliptic", "M",
        "elliptic with a winged petiole; dark low-saturation leaves often break the mask"),
    "20_kanakambaram": Call("Other", "elliptic", "M",
        "elliptic to narrowly elliptic, acuminate tip, wavy margin; aspect ratio mostly 2-3"),
    "24_repalachettu": Call("Other", "elliptic", "M",
        "elliptic, widest at the middle, acute at both ends"),
    "27_gandham": Call("Other", "elliptic", "M",
        "elliptic, acute at both ends; many masks cut into the dark blade"),
    "30_boxwood": Call("Other", "elliptic", "L",
        "small elliptic leaves with acuminate tips, many wilted or crinkled; the acuminate tip "
        "does not match Buxus, so the species identity is doubtful"),
    "42_acalypa": Call("Ovate", "", "M",
        "broadly ovate, widest below the middle, acute apex, crenate margin; red/pink colouring breaks the mask"),
    "51_snoutbean": Call("Other", "elliptic", "M",
        "broadly elliptic to rhombic with short tips at both ends; no basal sinus"),
    "53_paper_leaf": Call("Ovate", "", "M",
        "broadly ovate to ovate-elliptic, acuminate apex; broad end at the petiole where it is visible"),
    "62_weeping_fig": Call("Other", "elliptic", "M",
        "elliptic with a drip tip; widest near the middle (zoom-checked 02, 13)"),
    "71_tulsi": Call("Other", "elliptic", "M",
        "elliptic to obovate, crenate; the petiole end is usually the narrower end (zoom-checked 01, 07, 11, 12)"),
    "72_four_o_clock": Call("Ovate", "deltoid-ovate", "L",
        "deltoid-ovate: widest at a truncate or shallowly cordate base, long acuminate apex; "
        "sits between Ovate and Cordate (zoom-checked 01, 07, 13, 17, 19, 24)"),
    "73_air_plant": Call("Other", "elliptic-oblong", "H",
        "elliptic to oblong, crenate margin"),
    "74_perfume_flower": Call("Other", "elliptic", "H",
        "broadly elliptic, aspect ratio 1.2-1.8; glossy highlights break the mask"),
    "85_lipstic": Call("Cordate", "", "H",
        "heart-shaped: clear basal sinus, acuminate apex"),
    "86_jasmine_arabian": Call("Ovate", "", "M",
        "ovate to broadly elliptic; where the petiole is visible the broad end is basal (zoom-checked 01, 10, 11, 19)"),
    "87_sarpagandha": Call("Other", "elliptic", "M",
        "elliptic to elliptic-lanceolate, acuminate at both ends, widest at the middle"),
    "89_pink_paper": Call("Ovate", "", "H",
        "broadly ovate, petiole at the broad end, acuminate apex"),
    "100_money_plant": Call("Cordate", "", "L",
        "heart-shaped with an acuminate tip, but most leaves are small and variegated; white areas break the mask"),
    "102_allamanda_pink": Call("Other", "elliptic", "L",
        "mix of elliptic, obovate and a few ovate leaves; some wavy margins (zoom-checked 01, 09, 13, 21)"),
    "106_indian_tulip": Call("Cordate", "", "H",
        "heart-shaped: deep basal sinus with long petiole, acuminate apex"),
    "107_lantana": Call("Ovate", "", "M",
        "ovate, widest below the middle, acuminate apex, crenate margin (zoom-checked 04, 10)"),
    "109_oleander": Call("Other", "linear", "H",
        "linear, aspect ratio 10-15: far narrower than lanceolate"),
    "41_mango": Call("Lanceolate", "", "M",
        "Phase 2, judged image by image: mostly narrow (3.3-5 times as long as wide) and broadest in "
        "the basal half; some narrowly elliptic or oblanceolate, two broad"),
    "67_golden_trumphet": Call("Other", "narrowly elliptic", "M",
        "Phase 2, judged image by image: narrow (2.9-3.9 times as long as wide) but symmetric, broadest "
        "at the middle with both ends tapering alike, so narrowly elliptic rather than lanceolate"),
    "110_bamboo": Call("Lanceolate", "", "H",
        "lanceolate: widest near the base, long taper to the apex"),
}


# ---------------------------------------------------------------- image level
def _many(ids: str, call: Call) -> dict[str, Call]:
    return {i.strip(): call for i in ids.split(",")}


IMAGE_OVERRIDES: dict[str, Call] = {
    "IL004-17": Call("Other", "elliptic", "M", "elliptic; one margin folded over near the base"),
    **_many("IL020-03,IL020-19,IL020-21,IL020-22,IL020-23",
            Call("Other", "elliptic", "L", "aspect ratio above 3: borderline between elliptic and lanceolate")),
    **_many("IL030-10,IL030-11,IL030-12,IL030-16,IL030-17,IL030-20,IL030-21,IL030-22,IL030-23,"
            "IL030-24,IL030-25,IL030-27,IL030-28,IL030-30",
            Call("Other", "unclear", "L", "leaf wilted, crinkled or twisted: outline does not show the true shape")),
    **_many("IL072-10,IL072-11,IL072-28",
            Call("Cordate", "", "M", "clear basal sinus at the petiole, unlike most leaves of this species")),
    "IL085-10": Call("Cordate", "", "M", "heart-shaped but the basal sinus is shallow"),
    "IL087-11": Call("Other", "unclear", "L", "leaf folded: outline does not show the true shape"),
    **_many("IL087-23,IL087-29", Call("Other", "elliptic", "L", "leaf twisted or partly folded")),
    **_many("IL087-19,IL087-22",
            Call("Other", "elliptic", "L", "aspect ratio about 3: borderline between elliptic and lanceolate")),
    **_many("IL100-22,IL100-23,IL100-25,IL100-31",
            Call("Cordate", "", "M", "large, uniformly coloured leaf with a clear basal sinus")),
    "IL100-26": Call("Ovate", "ovate-lanceolate", "L", "ovate-lanceolate; base only faintly notched"),
    "IL100-27": Call("Ovate", "", "L", "ovate; base rounded, no visible sinus"),
    **_many("IL107-02,IL107-06", Call("Other", "unclear", "L", "leaf curled or folded")),
    "IL107-31": Call("Ovate", "", "L", "ovate; part of the margin is torn"),
}


# ---------------------------------------------------------------- Phase 2: every image judged individually
# Strict Lanceolate: at least about 3.3 times as long as wide AND broadest in the basal half
# (the petiole end), tapering to the apex. 3.0-3.3 is borderline (clarity L, so excluded).
# Narrow leaves broadest at the middle are "narrowly elliptic" and leaves broadest towards
# the apex are "oblanceolate": both are Other.
_LANC_M = "narrow, broadest in the basal half (petiole end), long taper to the apex"
_LANC_H = "narrow, clearly broadest in the basal half, long taper to the apex"
_LANC_L_ORIENT = "narrow, but the petiole end cannot be identified, so the widest point cannot be placed"
_NARROW_ELL = "narrow but symmetric: broadest at the middle, both ends taper alike"
INDIVIDUAL_CALLS: dict[str, Call] = {
    "IL041-01": Call("Other", "oblanceolate", "M", "broadest in the apical half (petiole on the right)"),
    "IL041-02": Call("Lanceolate", "", "L", "broadest in the basal half but only about 3.0 times as long as wide: borderline"),
    "IL041-03": Call("Other", "narrowly elliptic", "L", "broadest at or just above the middle"),
    "IL041-04": Call("Lanceolate", "", "L", _LANC_L_ORIENT),
    "IL041-05": Call("Lanceolate", "", "L", _LANC_L_ORIENT),
    "IL041-06": Call("Lanceolate", "", "M", _LANC_M),
    "IL041-07": Call("Lanceolate", "", "M", _LANC_M),
    "IL041-08": Call("Lanceolate", "", "L", _LANC_L_ORIENT),
    "IL041-09": Call("Lanceolate", "", "M", _LANC_M),
    "IL041-10": Call("Lanceolate", "", "L", _LANC_L_ORIENT),
    "IL041-11": Call("Lanceolate", "", "H", _LANC_H),
    "IL041-12": Call("Lanceolate", "", "M", _LANC_M),
    "IL041-13": Call("Lanceolate", "", "M", _LANC_M),
    "IL041-14": Call("Lanceolate", "", "M", _LANC_M),
    "IL041-15": Call("Lanceolate", "", "M", _LANC_M),
    "IL041-16": Call("Other", "oblanceolate", "L", "broadest in the apical half; apex rounded and crinkled"),
    "IL041-17": Call("Lanceolate", "", "M", _LANC_M),
    "IL041-18": Call("Other", "narrowly elliptic", "L", "very narrow with almost parallel sides, broadest at the middle"),
    "IL041-19": Call("Lanceolate", "", "H", _LANC_H),
    "IL041-20": Call("Lanceolate", "", "M", _LANC_M),
    "IL041-21": Call("Lanceolate", "", "M", _LANC_M),
    "IL041-22": Call("Lanceolate", "", "H", _LANC_H),
    "IL041-23": Call("Lanceolate", "", "M", _LANC_M),
    "IL041-24": Call("Lanceolate", "", "L", _LANC_L_ORIENT),
    "IL041-25": Call("Lanceolate", "", "L", "broadest in the basal half but only about 3.1 times as long as wide: borderline"),
    "IL041-26": Call("Other", "elliptic", "M", "broad: about 2.9 times as long as wide, broadest near the middle"),
    "IL041-27": Call("Lanceolate", "", "M", _LANC_M),
    "IL041-28": Call("Other", "elliptic", "M", "broad: about 2.5 times as long as wide, broadest near the middle"),
    "IL041-29": Call("Lanceolate", "", "M", _LANC_M),
    "IL041-30": Call("Lanceolate", "", "M", _LANC_M),
    "IL041-31": Call("Lanceolate", "", "M", _LANC_M),
    "IL041-32": Call("Other", "narrowly elliptic", "L", "broadest at or just below the middle on the apex side"),
    "IL041-33": Call("Other", "narrowly elliptic", "L", "very narrow, broadest at the middle"),
    "IL041-34": Call("Other", "unclear", "L", "outline and orientation unclear; broad blunt lower end"),
    **{f"IL067-{k:02d}": Call("Other", "narrowly elliptic", "M", _NARROW_ELL)
       for k in range(1, 33) if k not in (3, 4, 5, 19, 20, 22, 29)},
    "IL067-03": Call("Other", "oblanceolate", "L", "narrow, broadest slightly towards the apex"),
    "IL067-04": Call("Lanceolate", "", "L", "slight widening towards the petiole; borderline narrowly elliptic"),
    "IL067-05": Call("Other", "narrowly elliptic", "M", "symmetric, broadest at the middle; about 2.9 times as long as wide"),
    "IL067-19": Call("Other", "narrowly elliptic", "M", "symmetric, broadest at the middle; about 2.9 times as long as wide"),
    "IL067-20": Call("Other", "narrowly elliptic", "M", "symmetric, broadest at the middle; about 2.9 times as long as wide"),
    "IL067-22": Call("Lanceolate", "", "L", "slight widening towards the petiole; borderline narrowly elliptic"),
    "IL067-29": Call("Lanceolate", "", "L", "slight widening towards the petiole; borderline narrowly elliptic"),
}
PHASE2_FOLDERS = ("41_mango", "67_golden_trumphet")


# ---------------------------------------------------------------- mask problems
def _ids(prefix: str, nums: str) -> list[str]:
    return [f"{prefix}-{int(n):02d}" for n in nums.split(",")]


BAD_MASKS: dict[str, str] = {}
for _prefix, _nums, _why in [
    ("IL002", "5,13,15,16,17,20,31", "outline cuts into the blade"),
    ("IL009", "3,4,8,9,16,19,22,26", "glare or pale patches cut into the blade"),
    ("IL017", "6,7,8,9,10,11,21,22,23,26,28,29", "dark low-saturation blade partly missed"),
    ("IL020", "4", "outline cuts into the blade"),
    ("IL027", "3,6,9,10,11,12,14,15,16,17,18,21,22,27", "dark low-saturation blade partly missed"),
    ("IL042", "3,4,6,9,10,11,13,14,15,16,17,18,19,20,21,22,25,26,27,28,30",
     "red/pink blade partly missed"),
    ("IL051", "5,7,8,9,14,15,16,17,19,20,21,25,26", "pale veins cut into the blade"),
    ("IL053", "20", "outline cuts into the blade"),
    ("IL062", "12", "pale underside partly missed"),
    ("IL074", "2,4,6,8,10,16,18,19,22,24,26,28,30,31", "glossy highlights cut into the blade"),
    ("IL100", "2,3,4,6,8,9,10,11,12,13,14,15,16,17,18,21,28,29,30",
     "white variegation missed (IL100-30 also takes in background)"),
    ("IL106", "12,14,15", "pale patch cut out of the blade"),
    ("IL107", "9,11,12", "false notch cut into the base"),
    ("IL041", "1,3,4,5,8,9,10,13,14,15,17,21,23,24,25,29,30,31,32,34",
     "dark or yellow-green blade partly missed"),
    ("IL067", "4,28", "glossy dark blade partly missed"),
]:
    for _i in _ids(_prefix, _nums):
        BAD_MASKS[_i] = _why


# ---------------------------------------------------------------- confidence
def rule_family(rule_shape: str, rule_reason: str) -> str | None:
    if rule_shape == "Uncertain":
        return None
    if rule_shape == "Other":
        return "linear" if rule_reason.startswith("linear") else "elliptic"
    if rule_shape == "Egg-shaped":
        return "egg"
    return rule_shape  # Cordate | Lanceolate


# For each final label: measurement families that strongly or weakly support it.
SUPPORT = {
    ("Ovate", None): ({"egg"}, {"elliptic", "Cordate"}),
    ("Cordate", None): ({"Cordate"}, {"egg"}),
    ("Lanceolate", None): ({"Lanceolate"}, {"linear"}),
    ("Other", "linear"): ({"linear"}, {"Lanceolate"}),
    ("Other", "elliptic"): ({"elliptic"}, {"egg"}),
    # A narrow symmetric leaf legitimately measures as "Lanceolate" by aspect ratio alone.
    ("Other", "narrowly elliptic"): ({"elliptic", "Lanceolate"}, {"egg"}),
    ("Other", "oblanceolate"): ({"egg", "Lanceolate"}, {"elliptic"}),
}


def support_key(call: Call) -> tuple[str, str | None]:
    if (call.shape, call.detail) in SUPPORT:
        return call.shape, call.detail
    return call.shape, ("elliptic" if call.shape == "Other" else None)


def confidence(call: Call, rule_shape: str, rule_reason: str, aspect: float | None,
               mask_ok: bool) -> tuple[float, str]:
    """Score in [0.30, 0.97] and a short trace of how it was reached. Not a probability."""
    score = CLARITY_BASE[call.clarity]
    trace = [f"visual {call.clarity} {score:.2f}"]
    if call.detail == "unclear":
        return 0.40, "outline unclear: fixed at 0.40"
    if not mask_ok:
        score -= 0.05
        trace.append("mask unreliable -0.05")
    else:
        fam = rule_family(rule_shape, rule_reason)
        strong, weak = SUPPORT[support_key(call)]
        if fam is None:
            score -= 0.05
            trace.append("measurement uncertain -0.05")
        elif fam in strong:
            score += 0.05
            trace.append("measurement agrees +0.05")
        elif fam in weak:
            score -= 0.05
            trace.append(f"measurement leans {fam} -0.05")
        else:
            score -= 0.10
            trace.append(f"measurement says {fam} -0.10")
    if aspect is not None and 2.7 <= aspect <= 3.3 and call.shape in ("Other", "Lanceolate"):
        score -= 0.05
        trace.append(f"aspect ratio {aspect:.1f} near the 3.0 boundary -0.05")
    score = max(0.30, min(0.97, score))
    return round(score, 2), "; ".join(trace)


def level(score: float) -> str:
    return "High" if score >= 0.80 else ("Medium" if score >= 0.65 else "Low")


# ---------------------------------------------------------------- build
def _read(path: Path, encoding: str) -> list[dict]:
    with path.open(encoding=encoding, newline="") as f:
        return list(csv.DictReader(f))


def build() -> list[dict]:
    review = load_images()
    measured = {r["image_id"]: r for r in _read(MEASURE_CSV, "utf-8")}
    unknown = (set(IMAGE_OVERRIDES) | set(INDIVIDUAL_CALLS) | set(BAD_MASKS)) - {r["image_id"] for r in review}
    if unknown:
        raise ValueError(f"overrides name images that do not exist: {sorted(unknown)}")
    missing = {r["species_folder"] for r in review} - set(SPECIES)
    if missing:
        raise ValueError(f"no species-level call for: {sorted(missing)}")
    uncalled = [r["image_id"] for r in review
                if r["species_folder"] in PHASE2_FOLDERS and r["image_id"] not in INDIVIDUAL_CALLS]
    if uncalled:
        raise ValueError(f"Phase 2 images without an individual call: {uncalled}")

    rows = []
    for r in review:
        iid = r["image_id"]
        m = measured[iid]
        if iid in INDIVIDUAL_CALLS:
            call, source = INDIVIDUAL_CALLS[iid], "individual image review"
        elif iid in IMAGE_OVERRIDES:
            call, source = IMAGE_OVERRIDES[iid], "image override"
        else:
            call, source = SPECIES[r["species_folder"]], "species-level visual"
        mask_ok = iid not in BAD_MASKS
        aspect = float(m["aspect_ratio"]) if m.get("aspect_ratio") else None
        score, trace = confidence(call, m["rule_shape"], m["rule_reason"], aspect, mask_ok)
        quarantined = r["is_quarantined"] == "True"
        lvl = level(score)
        in_target = call.shape in TARGET_CLASSES
        proposed = in_target and not quarantined and lvl != "Low"
        reasons = []
        if lvl == "Low":
            reasons.append("low confidence")
        if call.shape != r["original_shape_label"] and in_target:
            reasons.append(f"visual {call.shape} differs from metadata {r['original_shape_label']}")
        if quarantined:
            reasons.append("species quarantined")
        rows.append({
            "image_id": iid,
            "image_path": r["image_path"],
            "species": r["species"],
            "species_folder": r["species_folder"],
            "original_shape_label": r["original_shape_label"],
            "is_quarantined": quarantined,
            "batch": r["batch"],
            "rule_shape": m["rule_shape"],
            "aspect_ratio": m.get("aspect_ratio", ""),
            "widest_offset": m.get("widest_offset", ""),
            "end_notch_ratio": m.get("end_notch_ratio", ""),
            "mask_ok": mask_ok,
            "mask_note": BAD_MASKS.get(iid, ""),
            "final_shape": call.shape,
            "shape_detail": call.detail,
            "confidence": score,
            "confidence_level": lvl,
            "confidence_trace": trace,
            "decision_source": source,
            "visual_note": call.note,
            "proposed_include": proposed,
            "needs_human_check": lvl == "Low" or quarantined,
            "check_reasons": "; ".join(reasons),
            "reviewer": REVIEWER,
            "human_verified": False,
        })
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def species_report(rows: list[dict]) -> str:
    by_sp: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_sp[r["species_folder"]].append(r)

    def sort_key(folder: str) -> tuple[str, int]:
        return (by_sp[folder][0]["original_shape_label"], int(folder.split("_")[0]))

    lines = [
        "# Species-level label consistency report",
        "",
        "Generated by `src/data/visual_review.py`. Reviewer: " + REVIEWER + ".",
        "**Not human-verified.** Compare the metadata label (from Indic-Leaf `leaf_attributes.json`, "
        "given per species) with what the photographs show.",
        "",
        "Columns: images; metadata label; visual species call; final label counts; mean confidence; "
        "images with an unreliable mask; verdict.",
        "",
        "| Species folder | Species | n | Metadata | Visual call | Final labels | Mean conf. | Bad masks | Verdict |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    verdicts = Counter()
    for folder in sorted(by_sp, key=sort_key):
        rs = by_sp[folder]
        meta = rs[0]["original_shape_label"]
        sp = SPECIES[folder]
        visual = sp.shape + (f" ({sp.detail})" if sp.detail else "")
        counts = Counter(r["final_shape"] + (f"/{r['shape_detail']}" if r["shape_detail"] == "unclear" else "")
                         for r in rs)
        final = ", ".join(f"{k} {v}" for k, v in counts.most_common())
        mean_c = sum(r["confidence"] for r in rs) / len(rs)
        bad = sum(not r["mask_ok"] for r in rs)
        # Metadata shapes outside the three target classes (Elliptical, Oblong, ...) count as Other.
        meta_class = meta if meta in TARGET_CLASSES else "Other"
        if sp.shape == meta_class and sp.clarity != "L":
            verdict = "consistent"
        elif sp.shape == meta_class:
            verdict = "consistent, weak evidence"
        else:
            verdict = "**metadata contradicted**"
        verdicts[verdict] += 1
        lines.append(f"| {folder} | {rs[0]['species']} | {len(rs)} | {meta} | {visual} | {final} | "
                     f"{mean_c:.2f} | {bad} | {verdict} |")

    lines += ["", "## Species notes", ""]
    for folder in sorted(by_sp, key=sort_key):
        lines.append(f"- **{folder}**: {SPECIES[folder].note}.")

    usable = [r for r in rows if r["proposed_include"]]
    cls = Counter(r["final_shape"] for r in usable)
    cls_sp = {c: sorted({r["species_folder"] for r in usable if r["final_shape"] == c}) for c in TARGET_CLASSES}
    lines += [
        "", "## Summary", "",
        f"- Verdicts: " + ", ".join(f"{k}: {v}" for k, v in verdicts.items()),
        f"- All final labels ({len(rows)} images): "
        + ", ".join(f"{k} {v}" for k, v in Counter(r['final_shape'] for r in rows).most_common()),
        f"- Proposed for the three-class set (target class, not quarantined, confidence not Low): "
        f"{len(usable)} images",
    ]
    for c in TARGET_CLASSES:
        lines.append(f"  - {c}: {cls[c]} images from {len(cls_sp[c])} species ({', '.join(cls_sp[c])})")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    rows = build()
    write_csv(INDEX_CSV, rows)
    uncertain = [r for r in rows if r["needs_human_check"] or not r["mask_ok"]
                 or r["decision_source"] != "species-level visual"]
    keep = ["image_id", "image_path", "species_folder", "original_shape_label", "final_shape",
            "shape_detail", "confidence", "confidence_level", "mask_ok", "mask_note",
            "decision_source", "visual_note", "check_reasons"]
    write_csv(UNCERTAIN_CSV, [{k: r[k] for k in keep} for r in uncertain])
    REPORT_MD.parent.mkdir(parents=True, exist_ok=True)
    REPORT_MD.write_text(species_report(rows), encoding="utf-8")
    print(f"{len(rows)} rows -> {INDEX_CSV}")
    print(f"{len(uncertain)} rows -> {UNCERTAIN_CSV}")
    print(f"report -> {REPORT_MD}")
    print("final:", dict(Counter(r["final_shape"] for r in rows)))
    print("levels:", dict(Counter(r["confidence_level"] for r in rows)))
    inc = [r for r in rows if r["proposed_include"]]
    print("proposed 3-class:", dict(Counter(r["final_shape"] for r in inc)), "total", len(inc))


if __name__ == "__main__":
    main()
