"""Dataset + model factory for GI-landmark detection (pylorus / ileocecal valve).

Frames come from Kvasir-Capsule; labels come from ml/organ/prepare.py:
    0 = other (small bowel and every non-landmark frame)
    1 = pylorus
    2 = ileocecal valve

Segment boundaries are derived from these detections, so the classes are the two
anatomical transitions rather than the segments themselves (labelled frames before
the pylorus / after the ileocecal valve are far too few to train as classes).
"""
import csv
import sys
from pathlib import Path

import torch
import torchvision
from PIL import Image
from torch.utils.data import Dataset

PROJECT = Path(__file__).resolve().parent.parent.parent
IMG = PROJECT / "datasets" / "kvasir" / "images"

CLASSES = ["other", "pylorus", "ileocecal_valve"]
CLASS_RU = {"other": "Тонкая кишка", "pylorus": "Пилорус",
            "ileocecal_valve": "Илеоцекальный клапан"}
INDEX = {c: i for i, c in enumerate(CLASSES)}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def load_rows(path):
    out = []
    for r in csv.DictReader(Path(path).open()):
        cls = r["organ"]
        if cls not in INDEX:  # stomach/colon frames are not used as a class
            cls = "other"
        out.append(dict(filename=r["filename"], class_id=r["class_id"],
                        video_id=r["video_id"], frame_number=int(r["frame_number"]),
                        y=INDEX[cls]))
    return out


class LandmarkDataset(Dataset):
    def __init__(self, rows, transform=None):
        self.rows = rows
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        img = Image.open(IMG / r["class_id"] / r["filename"]).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, r["y"]


def get_transforms(train: bool, size: int = 224):
    from torchvision import transforms as T
    if train:
        return T.Compose([
            T.RandomResizedCrop(size, scale=(0.55, 1.0), ratio=(0.9, 1.1)),
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2, hue=0.05),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    return T.Compose([
        T.Resize((size, size)),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def build_model(arch="resnet50", num_classes=len(CLASSES), pretrained=True):
    w = "IMAGENET1K_V1" if pretrained else None
    if arch == "resnet50":
        m = torchvision.models.resnet50(weights=w)
        m.fc = torch.nn.Linear(m.fc.in_features, num_classes)
    elif arch == "resnet18":
        m = torchvision.models.resnet18(weights=w)
        m.fc = torch.nn.Linear(m.fc.in_features, num_classes)
    elif arch == "convnext_tiny":
        m = torchvision.models.convnext_tiny(weights=w)
        m.classifier[2] = torch.nn.Linear(m.classifier[2].in_features, num_classes)
    else:
        raise ValueError(arch)
    return m


def device():
    return "mps" if torch.backends.mps.is_available() else "cpu"


def predict_rows(model, rows, size=224, batch=32, workers=4, dev=None):
    """Return per-row (y_true, probs) in input order."""
    dev = dev or device()
    ds = LandmarkDataset(rows, get_transforms(False, size))
    loader = torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=False,
                                         num_workers=workers)
    model.eval()
    out = []
    with torch.no_grad():
        for x, y in loader:
            p = model(x.to(dev)).softmax(1).cpu().numpy()
            out.extend(zip(y.tolist(), p))
    return out


def predict_rows_with_features(model, rows, size=224, batch=32, workers=0, dev=None):
    """Like predict_rows, but also returns penultimate features (for change points)."""
    dev = dev or device()
    head = model.fc if hasattr(model, "fc") else model.classifier[-1]
    feats = []
    handle = head.register_forward_hook(
        lambda mod, inp, out: feats.append(inp[0].detach().float().cpu()))
    ds = LandmarkDataset(rows, get_transforms(False, size))
    loader = torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=False,
                                         num_workers=workers)
    model.eval()
    out = []
    with torch.no_grad():
        for x, y in loader:
            p = model(x.to(dev)).softmax(1).cpu().numpy()
            out.extend(zip(y.tolist(), p))
    handle.remove()
    import numpy as np
    return out, np.concatenate(feats).reshape(len(rows), -1)
