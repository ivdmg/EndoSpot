"""Run from project root with .venv/bin/python ml/main.py."""
import csv
import hashlib
import json
import random
import sys
import tarfile
import time
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from ultralytics import YOLO

D = Path("datasets/derived")
R = Path("reports/training")
M = Path("models/main")
CACHE = M / "dev-images"
CLASSES = [r["class_id"] for r in csv.DictReader((D / "classes.csv").open())]
SEED = 20261126


def records():
    rows = {}
    for fold in (0, 1):
        for row in csv.DictReader((D / f"splits/dev{fold}.csv").open()):
            key = row["sha256"]
            rec = rows.setdefault(key, dict(row, fold=fold, labels=set()))
            assert (rec["fold"], rec["group_id"]) == (fold, row["group_id"])
            rec["labels"].add(row["class_id"])
    return list(rows.values())


def prepare(rows):
    CACHE.mkdir(parents=True, exist_ok=True)
    needed = defaultdict(dict)
    for row in rows:
        if not (CACHE / row["sha256"]).exists():
            needed[row["archive_member"]][row["member"]] = row["sha256"]

    def save(data, key):
        assert hashlib.sha256(data).hexdigest() == key
        (CACHE / key).write_bytes(data)

    with zipfile.ZipFile("datasets/raw/kvasir.zip") as archive:
        for name, members in needed.items():
            if name:
                with tarfile.open(fileobj=archive.open(name), mode="r|gz") as tar:
                    for item in tar:
                        if item.name in members:
                            save(tar.extractfile(item).read(), members.pop(item.name))
                assert not members
            else:
                with zipfile.ZipFile(D / "sources/CapsuleVision.zip") as external:
                    for member, key in members.items():
                        save(external.read(member), key)


def tensor(path, size=224):
    with Image.open(path) as im:
        im = ImageOps.pad(im.convert("RGB"), (size, size), method=Image.Resampling.BILINEAR)
        return torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1).float().div_(255)


def backbone():
    model = YOLO("models/yolo11n-cls.pt").model.eval()
    model.model[-1].linear = torch.nn.Identity()
    # In evaluation mode Classify returns (probabilities, raw features).
    return model.to("mps" if torch.backends.mps.is_available() else "cpu")


def features(model, x):
    return model(x.to(next(model.parameters()).device))[1].cpu().detach()


def targets(rows):
    return torch.tensor([[c in row["labels"] for c in CLASSES] for row in rows]).float()


def audit(rows, y, model):
    with (R / "support.csv").open("w") as f:
        out = csv.writer(f)
        out.writerow(["fold", "class_id", "positive", "confirmed_negative", "unknown"])
        for fold in (0, 1):
            part = y[[r["fold"] == fold for r in rows]]
            for c, n in zip(CLASSES, part.sum(0).int().tolist()):
                out.writerow([fold, c, n, 0, len(part)-n])
    indices = [next(i for i,r in enumerate(rows) if len(r["labels"]) > 1)] + list(range(7))
    batch = y[indices]
    x = torch.stack([tensor(CACHE / rows[i]["sha256"]) for i in indices])
    head = torch.nn.Linear(1280, 15)
    logits = head(features(model, x))
    logits.retain_grad()
    loss_matrix = torch.nn.functional.binary_cross_entropy_with_logits(logits, batch, reduction="none")
    loss = loss_matrix[batch.bool()].mean()
    loss.backward(retain_graph=True)
    assert logits.grad[batch == 0].eq(0).all() and logits.grad[batch == 1].lt(0).all()
    logits.grad.zero_()
    loss_matrix.mean().backward()
    assert logits.grad[batch == 0].gt(0).all() and logits.grad[batch == 1].lt(0).all()
    print(dict(frames=len(rows), positives=int(batch.sum()), unknown=int((1-batch).sum()),
               presence_loss=loss.item(), assignment_loss=loss_matrix.mean().item()), flush=True)


if __name__ == "__main__":
    torch.manual_seed(SEED)
    rows = records()
    prepare(rows)
    model = backbone()
    y = targets(rows)
    audit(rows, y, model)
