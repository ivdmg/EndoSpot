"""Technical rehearsal using two classes from official fold 0. Run from project root."""
import csv
import random
import tarfile
import zipfile
from collections import defaultdict
from pathlib import Path

from ultralytics import YOLO

ROOT = Path("datasets/smoke")
LABELS = {"Angiectasia": "angiectasia", "Normal": "normal_clean_mucosa"}


def prepare():
    groups = defaultdict(lambda: defaultdict(list))
    with open("datasets/kvasir-source/official_splits/split_0.csv") as src:
        for row in csv.DictReader(src):
            if row["label"] in LABELS:
                name = row["filename"]
                groups[LABELS[row["label"]]][name.split("_")[0]].append(name)
    validation = {min(groups["angiectasia"]), min(groups["normal_clean_mucosa"])}
    rng = random.Random(42)
    with zipfile.ZipFile("datasets/raw/kvasir.zip") as archive:
        for label, records in groups.items():
            selected = {}
            for group, names in sorted(records.items()):
                split = "val" if group in validation else "train"
                target = ROOT / split / label
                target.mkdir(parents=True, exist_ok=True)
                for name in rng.sample(sorted(names), min(12, len(names))):
                    selected[name] = target / name
            with tarfile.open(fileobj=archive.open(f"labelled_images/{label}.tar.gz"), mode="r|gz") as members:
                for member in members:
                    name = Path(member.name).name
                    if name in selected:
                        selected.pop(name).write_bytes(members.extractfile(member).read())
            if selected:
                raise ValueError(f"Missing {len(selected)} images")


if __name__ == "__main__":
    prepare()
    YOLO("models/yolo11n-cls.pt").train(data=str(ROOT.resolve()), epochs=1, imgsz=160,
        device="mps", workers=0, batch=8, seed=42, project=str(Path("models").resolve()),
        name="smoke", plots=False, amp=False)
