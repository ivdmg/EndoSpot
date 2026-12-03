"""Build mvp6 training variants (e.g. cap noisy SEE-AI erosion frames).

Usage:  .venv/bin/python ml/kvasir_cls/variant_cap_erosion.py [max_seeai_erosion]
Writes datasets/kvasir/mvp6_train_caperosion.csv (erosion capped) and a
matching mvp6_caperosion_train.csv copy of the test.
"""
import csv
import random
import sys
from pathlib import Path

OUT = Path("datasets/kvasir")
MAX_SEEAI_EROSION = int(sys.argv[1]) if len(sys.argv) > 1 else 500


def main():
    random.seed(20261129)
    rows = list(csv.DictReader((OUT / "mvp6_train.csv").open()))

    erosion = [r for r in rows if r["class_id"] == "erosion"]
    seeai_erosion = [r for r in erosion if r["filename"].startswith("SEE-AI__")]
    kvasir_erosion = [r for r in erosion if not r["filename"].startswith("SEE-AI__")]

    keep_seeai = set()
    if len(seeai_erosion) > MAX_SEEAI_EROSION:
        keep_seeai = set(r["filename"] for r in
                         random.sample(seeai_erosion, MAX_SEEAI_EROSION))

    out_rows = []
    for r in rows:
        if r["class_id"] == "erosion":
            if r["filename"].startswith("SEE-AI__") and r["filename"] not in keep_seeai:
                continue
        out_rows.append(r)

    with open(OUT / "mvp6_train_caperosion.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["filename", "class_id"])
        w.writeheader()
        w.writerows(out_rows)

    from collections import Counter
    c = Counter(r["class_id"] for r in out_rows)
    print(f"capped SEE-AI erosion -> keep {len(keep_seeai)} (+ {len(kvasir_erosion)} kvasir)")
    for k, v in sorted(c.items()):
        print(f"  {k:22s} {v:6d}")


if __name__ == "__main__":
    main()
