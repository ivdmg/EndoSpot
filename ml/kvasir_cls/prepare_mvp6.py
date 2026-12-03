"""Build the 6-class MVP dataset (normal, bleeding, polyp, ulcer, erosion, angiectasia).

Merges blood_fresh + blood_hematin -> `bleeding`, adds WCEBleedGen bleeding frames
(deduped against the Kvasir held-out test to avoid leakage), and keeps the
video/patient-level held-out test from the combined split.

Outputs datasets/kvasir/mvp6_train.csv and mvp6_test.csv.

Run from project root:  .venv/bin/python ml/kvasir_cls/prepare_mvp6.py
"""
import csv
import shutil
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

IMG = Path("datasets/kvasir/images")
OUT = Path("datasets/kvasir")
WCE_ZIP = Path("datasets/derived/sources/WCEBleedGen.zip")

MVP6 = ["normal_clean_mucosa", "bleeding", "polyp", "ulcer", "erosion", "angiectasia"]
REMAP = {"blood_fresh": "bleeding", "blood_hematin": "bleeding"}


def ahash(path):
    a = np.asarray(Image.open(path).convert("L").resize((8, 8), Image.Resampling.BILINEAR))
    return a.flatten() > a.mean()


def hamming(a, b):
    return int((a != b).sum())


def read_rows(csv_name):
    rows = []
    for r in csv.DictReader((OUT / csv_name).open()):
        cls = REMAP.get(r["class_id"], r["class_id"])
        if cls in MVP6:
            rows.append((r["filename"], cls))
    return rows


def main():
    # 1) consolidate the bleeding folder from blood_fresh + blood_hematin
    bleed = IMG / "bleeding"
    bleed.mkdir(exist_ok=True)
    for src in ("blood_fresh", "blood_hematin"):
        for f in (IMG / src).glob("*"):
            if f.is_file() and not (bleed / f.name).exists():
                shutil.copy2(f, bleed / f.name)

    # 2) reference aHash of Kvasir held-out bleeding test frames (leakage guard)
    test_rows = read_rows("combined_test.csv")
    kvasir_test_bleeding = [fn for fn, cls in test_rows if cls == "bleeding"]
    test_hashes = []
    for fn in kvasir_test_bleeding:
        p = IMG / "blood_fresh" / fn
        if p.exists():
            test_hashes.append(ahash(p))
    print(f"kvasir test bleeding frames: {len(test_hashes)}", flush=True)

    # 3) extract WCEBleedGen bleeding images, deduped against the Kvasir test
    added, dupes = 0, 0
    wce_files = []
    with zipfile.ZipFile(WCE_ZIP) as zf:
        members = [m for m in zf.infolist()
                   if m.filename.startswith("WCEBleedGen/bleeding/Images/")
                   and m.filename.lower().endswith((".jpg", ".jpeg", ".png"))]
        for m in members:
            data = zf.read(m)
            tmp = bleed / "__wce_tmp.jpg"
            tmp.write_bytes(data)
            h = ahash(tmp)
            if test_hashes and any(hamming(h, th) <= 8 for th in test_hashes):
                dupes += 1
                tmp.unlink()
                continue
            out_name = f"WCEBleedGen__{added:05d}.jpg"
            tmp.rename(bleed / out_name)
            wce_files.append(out_name)
            added += 1
    print(f"WCEBleedGen bleeding added: {added} (excluded {dupes} near-dup of Kvasir test)", flush=True)

    # 4) build train/test CSVs for the 6 classes
    train = read_rows("combined_train.csv")
    train.extend((fn, "bleeding") for fn in wce_files)

    def write(path, rows):
        with open(path, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["filename", "class_id"])
            for fn, cls in rows:
                w.writerow([fn, cls])

    write(OUT / "mvp6_train.csv", train)
    write(OUT / "mvp6_test.csv", test_rows)

    from collections import Counter
    ct, ce = Counter(c for _, c in train), Counter(c for _, c in test_rows)
    print(f"mvp6_train={len(train)}  mvp6_test={len(test_rows)}", flush=True)
    for c in MVP6:
        print(f"  {c:22s} train={ct[c]:6d} test={ce[c]:6d}", flush=True)


if __name__ == "__main__":
    main()
