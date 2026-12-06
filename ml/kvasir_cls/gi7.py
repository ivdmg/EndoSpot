"""Dataset/factory for the 7-class GI model (6 findings + `stomach`).

Rows come from datasets/kvasir/gi7_*.csv built by prepare_gi7.py and carry a
project-relative `path`, so Kvasir-Capsule JPGs and Galar PNGs live in the same
loader without copying pixels around.
"""
import csv
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset

from dataset import build_model, device, get_transforms  # noqa: F401  (re-export)

PROJECT = Path(__file__).resolve().parent.parent.parent

CLASSES = ["normal_clean_mucosa", "bleeding", "polyp", "ulcer", "erosion",
           "angiectasia", "stomach"]
INDEX = {c: i for i, c in enumerate(CLASSES)}
CLASS_RU = {
    "normal_clean_mucosa": "Нормальная чистая слизистая",
    "bleeding": "Кровотечение",
    "polyp": "Полип",
    "ulcer": "Язва",
    "erosion": "Эрозия",
    "angiectasia": "Ангиоэктазия",
    "stomach": "Желудок",
}


def load_rows(path):
    rows = []
    for row in csv.DictReader(Path(path).open()):
        cls = row["class_id"]
        if cls not in INDEX:
            raise SystemExit(f"unknown class {cls} in {path}")
        rows.append(dict(path=row["path"], y=INDEX[cls], class_id=cls,
                         source=row.get("source", ""), study=row.get("study", "")))
    return rows


class Gi7Dataset(Dataset):
    def __init__(self, rows, transform, root=PROJECT):
        self.rows = rows
        self.transform = transform
        self.root = root

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        with Image.open(self.root / row["path"]) as im:
            img = im.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, row["y"]
