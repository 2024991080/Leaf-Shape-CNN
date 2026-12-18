"""Apply the student's label review on top of the AI-suggested labels.

Run from the project root, after exporting human_review.csv from the review page:
    .venv\\Scripts\\python.exe -m src.data.apply_review

Reads (never writes):
    dataset/labels/reviewed_index.csv   AI layer: suggested labels (human_verified = False)
    dataset/labels/human_review.csv     the student's decisions, one row per reviewed image
Writes:
    dataset/labels/final_labels.csv     reviewed_index + the decisions on top

Why a separate file: reviewed_index.csv is rebuilt from scratch by src.data.visual_review,
and its tests check AI-only rules. Keeping the human decisions in their own file means a
rebuild never erases them, and the AI suggestion stays visible next to the human label.

For every image in human_review.csv:
    human_label Ovate / Lanceolate / Cordate / Other
        final_shape    = human_label
        human_verified = True
        proposed_include = human_label is a target class and the species is not quarantined
    human_label Unsure
        final_shape stays the AI suggestion, human_verified = False, proposed_include = False
Images not in human_review.csv keep their AI values and stay human_verified = False.
"""
from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

INDEX_CSV = Path("dataset/labels/reviewed_index.csv")
REVIEW_CSV = Path("dataset/labels/human_review.csv")
FINAL_CSV = Path("dataset/labels/final_labels.csv")

TARGET = ("Ovate", "Lanceolate", "Cordate")
HUMAN_LABELS = TARGET + ("Other", "Unsure")
REVIEW_FIELDS = ("image_id", "ai_label", "human_label", "decision", "method", "note", "reviewer", "decided_at")
EXTRA_FIELDS = ("ai_final_shape", "ai_proposed_include", "human_label", "human_decision",
                "human_method", "human_note", "human_reviewer", "human_decided_at")


def read_csv(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def validate(review: list[dict], index: list[dict]) -> None:
    if review and set(REVIEW_FIELDS) - set(review[0]):
        raise ValueError(f"human_review.csv is missing columns {sorted(set(REVIEW_FIELDS) - set(review[0]))}")
    known = {r["image_id"]: r for r in index}
    ids = [r["image_id"] for r in review]
    dup = [i for i, n in Counter(ids).items() if n > 1]
    if dup:
        raise ValueError(f"images reviewed twice: {dup[:10]}")
    unknown = [i for i in ids if i not in known]
    if unknown:
        raise ValueError(f"unknown image ids: {unknown[:10]}")
    bad = [r["image_id"] for r in review if r["human_label"] not in HUMAN_LABELS]
    if bad:
        raise ValueError(f"invalid human_label for {bad[:10]}; allowed {HUMAN_LABELS}")
    stale = [r["image_id"] for r in review if r["ai_label"] != known[r["image_id"]]["final_shape"]]
    if stale:
        raise ValueError(f"the AI label changed since the review page was made: {stale[:10]}")
    if any(not r["reviewer"].strip() for r in review):
        raise ValueError("every decision needs a reviewer name")


def apply(index: list[dict], review: list[dict]) -> list[dict]:
    validate(review, index)
    decisions = {r["image_id"]: r for r in review}
    out = []
    for row in index:
        r = dict(row)
        r["ai_final_shape"] = row["final_shape"]
        r["ai_proposed_include"] = row["proposed_include"]
        d = decisions.get(row["image_id"])
        if d is None:
            r.update({k: "" for k in EXTRA_FIELDS[2:]})
        else:
            r.update(human_label=d["human_label"], human_decision=d["decision"], human_method=d["method"],
                     human_note=d["note"], human_reviewer=d["reviewer"], human_decided_at=d["decided_at"])
            if d["human_label"] == "Unsure":
                r["human_verified"] = "False"
                r["proposed_include"] = "False"
            else:
                r["final_shape"] = d["human_label"]
                r["human_verified"] = "True"
                r["proposed_include"] = str(d["human_label"] in TARGET and row["is_quarantined"] == "False")
            r["decision_source"] = "human review"
            r["reviewer"] = f"{d['reviewer']} (human review of the AI suggestion)"
        out.append(r)
    return out


def summary(final: list[dict]) -> str:
    reviewed = [r for r in final if r["human_label"]]
    changed = [r for r in reviewed if r["human_label"] not in ("Unsure", r["ai_final_shape"])]
    inc = [r for r in final if r["proposed_include"] == "True"]
    lines = [f"reviewed {len(reviewed)} images: agreed {sum(r['human_label'] == r['ai_final_shape'] for r in reviewed)}, "
             f"changed {len(changed)}, unsure {sum(r['human_label'] == 'Unsure' for r in reviewed)}",
             f"included in the three-class set: {len(inc)} images, "
             f"{sum(r['human_verified'] == 'True' for r in inc)} of them human-verified",
             "classes: " + ", ".join(f"{c} {sum(r['final_shape'] == c for r in inc)}" for c in TARGET)]
    for r in changed:
        lines.append(f"  changed {r['image_id']} ({r['species_folder']}): {r['ai_final_shape']} -> {r['human_label']}"
                     + (f"  [{r['human_note']}]" if r["human_note"] else ""))
    unverified = [r["image_id"] for r in inc if r["human_verified"] != "True"]
    if unverified:
        lines.append(f"NOT YET REVIEWED but included: {len(unverified)} images, e.g. {unverified[:5]}")
    return "\n".join(lines)


def main() -> None:
    index = read_csv(INDEX_CSV)
    review = read_csv(REVIEW_CSV)
    final = apply(index, review)
    with FINAL_CSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(final[0]))
        w.writeheader()
        w.writerows(final)
    print(summary(final))
    print(f"-> {FINAL_CSV}. Next: .venv\\Scripts\\python.exe -m src.data.splits")


if __name__ == "__main__":
    main()
