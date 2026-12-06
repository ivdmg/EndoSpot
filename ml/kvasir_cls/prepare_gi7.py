"""Build the 7-class GI dataset (6 pathology classes + `stomach`).

Why: on a full continuous capsule study the 6-class model has no place to put
gastric frames, so gastric folds, foam and food residue collapse into
`bleeding` / `erosion` (36% of gastric frames were called bleeding on the
29-minute demo study). The softmax is exclusive, so the cheapest honest fix is
to give the model a `stomach` class and teach it what gastric mucosa looks like.

Sources
-------
* Kvasir-Capsule MVP6 (datasets/kvasir/mvp6_train.csv) — the six classes the
  current model was trained on, unchanged, so the held-out test stays comparable.
* Galar v2 gastric frames (datasets/galar/prepared/manifest.csv, `stomach == 1`),
  split by study, never by frame:
      train: studies 8, 1, 3, 5, 9   (1 893 frames, study 8 gives 1 857)
      val:   study 2                 (246 frames, 5 of them labelled `blood`)
      test:  studies 7 and 6         (412 frames; study 6 carries 12 `hematin`
                                      and 7 `erythema` — real gastric findings,
                                      kept on purpose to check we do not learn
                                      to swallow true pathology as "stomach")

Frames in a study are sampled, not contiguous, but labels are per frame and the
study grouping is what prevents leakage.

Outputs (datasets/kvasir/):
    gi7_train.csv, gi7_val.csv, gi7_test_stomach.csv, gi7_test_mvp6.csv
Columns: path (relative to project root), class_id, source, study

Run from project root:  .venv/bin/python ml/kvasir_cls/prepare_gi7.py
"""
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent.parent
KVASIR = PROJECT / "datasets" / "kvasir"
GALAR = PROJECT / "datasets" / "galar" / "prepared"
OUT = KVASIR

MVP6 = ["normal_clean_mucosa", "bleeding", "polyp", "ulcer", "erosion", "angiectasia"]
GI7 = MVP6 + ["stomach"]

STOMACH_TRAIN = {"8", "1", "3", "5", "9"}
STOMACH_VAL = {"2"}
STOMACH_TEST = {"7", "6"}
SEED = 20261206


def kvasir_rows(csv_name):
    """MVP6 row -> project-relative image path. Images live under the class dir."""
    out = []
    for row in csv.DictReader((KVASIR / csv_name).open()):
        cls = row["class_id"]
        if cls not in MVP6:
            continue
        path = Path("datasets") / "kvasir" / "images" / cls / row["filename"]
        if not (PROJECT / path).exists():
            raise SystemExit(f"missing image: {path}")
        out.append(dict(path=str(path), class_id=cls, source="kvasir",
                        study=row["filename"].split("_")[0]))
    return out


def stomach_rows():
    rows = []
    for row in csv.DictReader((GALAR / "manifest.csv").open()):
        if row.get("stomach") != "1":
            continue
        study = row["study_id"]
        path = Path(row["path"])
        if not (PROJECT / path).exists():
            raise SystemExit(f"missing Galar image: {path}")
        rows.append(dict(path=str(path), class_id="stomach", source="galar",
                         study=study))
    return rows


def write(name, rows):
    with (OUT / name).open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["path", "class_id", "source", "study"])
        w.writeheader()
        w.writerows(rows)
    return len(rows)


def main():
    random.seed(SEED)
    train6 = kvasir_rows("mvp6_train.csv")
    test6 = kvasir_rows("mvp6_test.csv")
    stomach = stomach_rows()

    st_train = [r for r in stomach if r["study"] in STOMACH_TRAIN]
    st_val = [r for r in stomach if r["study"] in STOMACH_VAL]
    st_test = [r for r in stomach if r["study"] in STOMACH_TEST]
    used = STOMACH_TRAIN | STOMACH_VAL | STOMACH_TEST
    dropped = [r for r in stomach if r["study"] not in used]
    assert not dropped, Counter(r["study"] for r in dropped)

    n1 = write("gi7_train.csv", train6 + st_train)
    n2 = write("gi7_val.csv", st_val)
    n3 = write("gi7_test_stomach.csv", st_test)
    n4 = write("gi7_test_mvp6.csv", test6)

    summary = dict(
        train=n1, val=n2, test_stomach=n3, test_mvp6=n4,
        train_by_class=dict(Counter(r["class_id"] for r in train6 + st_train)),
        val_by_class=dict(Counter(r["class_id"] for r in st_val)),
        test_stomach_by_class=dict(Counter(r["class_id"] for r in st_test)),
        test_stomach_by_study=dict(Counter(r["study"] for r in st_test)),
        test_mvp6_by_class=dict(Counter(r["class_id"] for r in test6)),
    )
    (OUT / "gi7_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
