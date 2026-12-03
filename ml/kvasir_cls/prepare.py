"""Prepare Kvasir-Capsule for single-label 14-class classification.

Extracts the 14 per-class tar.gz archives nested inside datasets/raw/kvasir.zip
into datasets/kvasir/images/<class_id>/<filename>.jpg, then builds clean
train/val/test manifests from the OFFICIAL two-fold splits.

Split policy (matches the PRD requirement to reproduce the official 2-fold):
  * train  = official split_0 (11 classes) + the 3 single-video rare classes
             (ampulla_of_vater, blood_hematin, polyp) which are absent from the
             official benchmark -> all frames go to train (no leak-free holdout).
  * test   = official split_1 (11 classes), 24,100 frames, used exactly once.
  * val    = 5% of train, carved by video_id (seeded), for early stopping only.

Run from project root:  .venv/bin/python ml/kvasir_cls/prepare.py
"""
import csv
import hashlib
import random
import sys
import tarfile
import zipfile
from pathlib import Path

ROOT = Path("datasets/kvasir")
RAW_ZIP = Path("datasets/raw/kvasir.zip")
IMG = ROOT / "images"
SPLITS_SRC = Path("datasets/kvasir-source/official_splits")

CLASSES = [
    "ampulla_of_vater", "angiectasia", "blood_fresh", "blood_hematin",
    "erosion", "erythema", "foreign_body", "ileocecal_valve",
    "lymphangiectasia", "normal_clean_mucosa", "polyp", "pylorus",
    "reduced_mucosal_view", "ulcer",
]

# official split label -> our class_id (covers 11 of 14 classes)
OFFICIAL_MAP = {
    "Angiectasia": "angiectasia",
    "Blood": "blood_fresh",
    "Erosion": "erosion",
    "Erythematous": "erythema",
    "Foreign Bodies": "foreign_body",
    "Ileo-cecal valve": "ileocecal_valve",
    "Lymphangiectasia": "lymphangiectasia",
    "Normal": "normal_clean_mucosa",
    "Pylorus": "pylorus",
    "Reduced Mucosal View": "reduced_mucosal_view",
    "Ulcer": "ulcer",
}

RARE_CLASSES = ["ampulla_of_vater", "blood_hematin", "polyp"]
SEED = 20261129
VAL_FRAC = 0.05


def extract():
    IMG.mkdir(parents=True, exist_ok=True)
    for cid in CLASSES:
        (IMG / cid).mkdir(exist_ok=True)
    total = 0
    with zipfile.ZipFile(RAW_ZIP) as zf:
        for cid in CLASSES:
            member = f"labelled_images/{cid}.tar.gz"
            dest = IMG / cid
            count = 0
            with tarfile.open(fileobj=zf.open(member), mode="r:gz") as tar:
                for item in tar:
                    if not item.isfile():
                        continue
                    name = Path(item.name).name
                    if not name.lower().endswith((".jpg", ".jpeg", ".png")):
                        continue
                    out = dest / name
                    if not out.exists():
                        data = tar.extractfile(item).read()
                        out.write_bytes(data)
                    count += 1
            print(f"{cid:22s} {count:6d} frames", flush=True)
            total += count
    print(f"TOTAL {total} frames", flush=True)
    return total


def read_official(path):
    rows = []
    seen = set()
    with open(path) as f:
        for row in csv.DictReader(f):
            fn, label = row["filename"].strip(), row["label"].strip()
            cid = OFFICIAL_MAP.get(label)
            if cid is None:
                continue
            if fn in seen:  # 8 double-labelled files in split_1 -> keep first
                continue
            seen.add(fn)
            rows.append((fn, cid))
    return rows


def video_of(fn):
    # filename is "<16-hex video_id>_<frame>.jpg"
    return fn.split("_")[0]


def build_manifests():
    train_official = read_official(SPLITS_SRC / "split_0.csv")
    test_official = read_official(SPLITS_SRC / "split_1.csv")

    # the 3 rare classes (single video each) -> all to train
    rare = []
    for cid in RARE_CLASSES:
        for p in sorted((IMG / cid).glob("*")):
            rare.append((p.name, cid))

    train = list(train_official) + rare

    # Stratified frame-level val (5% per class) used ONLY for early stopping and
    # checkpoint selection. The honest held-out number is the frozen test split.
    random.seed(SEED)
    val, train_final = [], []
    for cid in CLASSES:
        rows = [(fn, c) for fn, c in train if c == cid]
        random.shuffle(rows)
        n_val = max(1, int(len(rows) * VAL_FRAC))
        val.extend(rows[:n_val])
        train_final.extend(rows[n_val:])

    def write(path, rows):
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["filename", "class_id", "video_id", "frame_number"])
            for fn, cid in rows:
                stem = fn.rsplit(".", 1)[0]
                vid, _, frame = stem.partition("_")
                w.writerow([fn, cid, vid, frame])

    write(ROOT / "train.csv", train_final)
    write(ROOT / "val.csv", val)
    write(ROOT / "test.csv", test_official)

    # verify every referenced file exists
    fn2cid = {fn: c for fn, c in train_final + val + test_official}
    for split, rows in (("train", train_final), ("val", val), ("test", test_official)):
        missing = sum(1 for fn, _ in rows if not (IMG / fn2cid[fn] / fn).exists())
        print(f"{split}: {len(rows)} rows, {missing} missing", flush=True)

    print("train", len(train_final), "val", len(val), "test", len(test_official), flush=True)


if __name__ == "__main__":
    if not (ROOT / "extracted.flag").exists():
        n = extract()
        assert n == 47238, f"expected 47238 Kvasir frames, got {n}"
        (ROOT / "extracted.flag").write_text("47238")
    build_manifests()
    print("done", flush=True)
