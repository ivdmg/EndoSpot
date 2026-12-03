"""Shared dataset, transforms, and model factory for Kvasir-Capsule 14-class
single-label classification.

Run from project root.
"""
import csv
from pathlib import Path

import torch
import torchvision
from PIL import Image
from torch.utils.data import Dataset

# Absolute project root, independent of the process cwd (Jupyter kernels often
# start in a different directory than the project).
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
ROOT = PROJECT_ROOT / "datasets" / "kvasir"
IMG = ROOT / "images"

CLASSES = [
    "normal_clean_mucosa", "bleeding", "polyp", "ulcer", "erosion", "angiectasia",
]
CLASS_INDEX = {c: i for i, c in enumerate(CLASSES)}

# Russian display names for the 6-class MVP (bleeding = blood_fresh + blood_hematin merged).
MVP6_NAMES_RU = {
    "normal_clean_mucosa": "Нормальная чистая слизистая",
    "bleeding": "Кровотечение",
    "polyp": "Полип",
    "ulcer": "Язва",
    "erosion": "Эрозия",
    "angiectasia": "Ангиоэктазия",
}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def russian_names():
    d = {}
    for row in csv.DictReader((PROJECT_ROOT / "datasets" / "derived" / "classes.csv").open()):
        d[row["class_id"]] = row["name_ru"]
    d["bleeding"] = "Кровотечение"  # merged class (blood_fresh + blood_hematin)
    return d


def load_split(path):
    """Return list of (class_index, filename)."""
    out = []
    for row in csv.DictReader(Path(path).open()):
        out.append((CLASS_INDEX[row["class_id"]], row["filename"]))
    return out


class KvasirDataset(Dataset):
    def __init__(self, samples, transform=None):
        self.samples = samples  # list of (class_index, filename)
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        cls, fn = self.samples[i]
        img = Image.open(IMG / CLASSES[cls] / fn).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, cls


def get_transforms(train: bool, size: int = 224):
    if train:
        from torchvision import transforms as T
        return T.Compose([
            T.RandomResizedCrop(size, scale=(0.6, 1.0), ratio=(0.9, 1.1)),
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    from torchvision import transforms as T
    return T.Compose([
        T.Resize((size, size)),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def build_model(arch="convnext_tiny", num_classes=len(CLASSES), pretrained=True):
    w = "IMAGENET1K_V1" if pretrained else None
    if arch == "convnext_tiny":
        model = torchvision.models.convnext_tiny(weights=w)
        model.classifier[2] = torch.nn.Linear(model.classifier[2].in_features, num_classes)
    elif arch == "convnext_small":
        model = torchvision.models.convnext_small(weights=w)
        model.classifier[2] = torch.nn.Linear(model.classifier[2].in_features, num_classes)
    elif arch == "efficientnet_b2":
        model = torchvision.models.efficientnet_b2(weights=w)
        model.classifier[1] = torch.nn.Linear(model.classifier[1].in_features, num_classes)
    elif arch == "resnet50":
        model = torchvision.models.resnet50(weights=w)
        model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
    else:
        raise ValueError(arch)
    return model


def device():
    return "mps" if torch.backends.mps.is_available() else "cpu"
