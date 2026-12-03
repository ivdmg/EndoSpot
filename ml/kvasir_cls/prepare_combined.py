"""Build a combined 15-class training set from Kvasir-Capsule + Capsule Vision 2024.

Merges the diverse non-Kvasir sources (SEE-AI, KID) into training so rare
pathologies get many more independent videos/patients, which is the real fix for
the low held-out accuracy. Excludes CapsuleVision's KVASIR folder (reused Kvasir
frames) to avoid leaking into the Kvasir held-out test.

Taxonomy: Kvasir-Capsule 14 classes + `worms` (Capsule Vision only).
  Capsule Vision "Bleeding" -> blood_fresh (active bleeding).

Split:
  train = Kvasir official split_0 + 3 rare Kvasir classes + SEE-AI + KID
  test  = Kvasir official split_1 (primary) + AIIMS ulcer/worms (cross-source)

Run from project root:  .venv/bin/python ml/kvasir_cls/prepare_combined.py
"""
import csv
import zipfile
from pathlib import Path

CV_ZIP = Path("datasets/derived/sources/CapsuleVision.zip")
IMG = Path("datasets/kvasir/images")
OUT = Path("datasets/kvasir")

# Capsule Vision class folder -> our class_id
CV_MAP = {
    "Angioectasia": "angiectasia",
    "Bleeding": "blood_fresh",
    "Erosion": "erosion",
    "Erythema": "erythema",
    "Foreign Body": "foreign_body",
    "Lymphangiectasia": "lymphangiectasia",
    "Normal": "normal_clean_mucosa",
    "Polyp": "polyp",
    "Ulcer": "ulcer",
    "Worms": "worms",
}
TRAIN_SOURCES = {"SEE-AI", "KID"}
TEST_SOURCES = {"AIIMS"}
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def extract_cv():
    """Extract non-Kvasir CV frames into IMG/<class_id>/<SOURCE>_<name>."""
    added = {}
    with zipfile.ZipFile(CV_ZIP) as zf:
        for info in zf.infolist():
            parts = info.filename.split("/")
            # Dataset/training/<Class>/<Source>/<file>
            if len(parts) != 5 or parts[0] != "Dataset" or parts[1] != "training":
                continue
            cls_dir, source, name = parts[2], parts[3], parts[4]
            if source not in (TRAIN_SOURCES | TEST_SOURCES):
                continue
            if not name or Path(name).suffix.lower() not in IMG_EXTS:
                continue
            cid = CV_MAP.get(cls_dir)
            if cid is None:
                continue
            dest_dir = IMG / cid
            dest_dir.mkdir(parents=True, exist_ok=True)
            out_name = f"{source}__{name}"
            out_path = dest_dir / out_name
            if not out_path.exists():
                out_path.write_bytes(zf.read(info))
            added.setdefault(cid, []).append((source, out_name))
    for cid, rows in sorted(added.items()):
        print(f"cv {cid:22s} +{len(rows)}", flush=True)
    return added


def kvasir_rows():
    """(filename, class_id) for all of split_0 + the 3 rare classes (no val carve)."""
    rows = []
    seen = set()
    for split in ("train.csv", "val.csv"):
        for r in csv.DictReader((OUT / split).open()):
            key = (r["filename"], r["class_id"])
            if key not in seen:
                seen.add(key)
                rows.append((r["filename"], r["class_id"]))
    return rows


def kvasir_test_rows():
    return [(r["filename"], r["class_id"]) for r in csv.DictReader((OUT / "test.csv").open())]


def main():
    cv_added = extract_cv()

    train = kvasir_rows()
    test = kvasir_test_rows()

    import hashlib
    for cid, items in cv_added.items():
        for source, name in items:
            if source in TRAIN_SOURCES:
                # KID polyp -> test (distinct KID patients, clean cross-source
                # holdout; polyp otherwise has no held-out Kvasir test).
                if source == "KID" and cid == "polyp":
                    test.append((name, cid))
                else:
                    train.append((name, cid))
            elif cid == "ulcer":
                train.append((name, cid))  # AIIMS ulcer -> train (ulcer has Kvasir test)
            else:  # AIIMS worms: 80% train / 20% held-out (worms only exists in AIIMS)
                h = int(hashlib.md5(name.encode()).hexdigest(), 16) % 100
                (test if h < 20 else train).append((name, cid))

    def write(path, rows):
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["filename", "class_id"])
            for fn, cid in rows:
                w.writerow([fn, cid])

    write(OUT / "combined_train.csv", train)
    write(OUT / "combined_test.csv", test)
    print(f"combined_train={len(train)}  combined_test={len(test)}", flush=True)

    # verify
    from collections import Counter
    ct = Counter(c for _, c in train)
    ce = Counter(c for _, c in test)
    for c in sorted(set(ct) | set(ce)):
        print(f"  {c:22s} train={ct[c]:6d} test={ce[c]:6d}", flush=True)


if __name__ == "__main__":
    main()
