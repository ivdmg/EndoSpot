"""Evaluate the frozen checkpoint on the held-out official test split.

Run from project root:
    .venv/bin/python ml/kvasir_cls/evaluate.py [--weights models/kvasir_cls/best.pt]

Writes reports/kvasir_cls/test_results.json, per_class.csv, confusion.png.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import (CLASSES, build_model, device, get_transforms, load_split,
                     KvasirDataset, russian_names)
from metrics import predict_loader, summarize

REP = Path("reports/kvasir_cls")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="models/kvasir_cls/best.pt")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--data", default="mvp6", choices=["mvp6", "combined", "kvasir"])
    args = ap.parse_args()

    ckpt = torch.load(args.weights, map_location="cpu")
    arch = ckpt.get("arch", "resnet50")
    size = ckpt.get("size", 224)
    model = build_model(arch)
    model.load_state_dict(ckpt["state_dict"])
    dev = device()
    model.to(dev)

    test_csv = {"combined": "combined_test.csv", "mvp6": "mvp6_test.csv",
                "kvasir": "test.csv"}[args.data]
    samples = load_split(Path("datasets/kvasir") / test_csv)
    ds = KvasirDataset(samples, get_transforms(False, size))
    loader = DataLoader(ds, batch_size=args.batch, shuffle=False, num_workers=args.workers)

    preds, targets = predict_loader(model, loader, dev)
    s = summarize(preds, targets, CLASSES)

    names_ru = russian_names()
    per_class = []
    for i, c in enumerate(CLASSES):
        d = s["per_class"][i]
        per_class.append(dict(
            class_id=c, name_ru=names_ru.get(c, c),
            support=int(d["support"]), precision=float(d["precision"]),
            recall=float(d["recall"]), f1=float(d["f1"]),
        ))

    print(f"test_top1_acc   = {s['acc']:.4f}")
    print(f"test_macro_f1   = {s['macro_f1']:.4f}  (over {s['n_support_classes']} classes with test data)")
    print(f"test_macro_prec = {s['macro_precision']:.4f}")
    print(f"test_macro_rec  = {s['macro_recall']:.4f}")
    print(f"test_samples    = {len(targets)}")
    print(f"\n{'class':22s} {'supp':>5s} {'prec':>6s} {'rec':>6s} {'f1':>6s}")
    for r in per_class:
        if r["support"] == 0:
            print(f"{r['class_id']:22s} {r['support']:5d} {'—':>6s} {'—':>6s} {'—':>6s}   (нет тестовых данных)")
        else:
            print(f"{r['class_id']:22s} {r['support']:5d} {r['precision']:6.3f} "
                  f"{r['recall']:6.3f} {r['f1']:6.3f}")

    (REP / "test_results.json").write_text(json.dumps(
        dict(top1_acc=float(s["acc"]), macro_f1=float(s["macro_f1"]),
             macro_precision=float(s["macro_precision"]),
             macro_recall=float(s["macro_recall"]),
             n_support_classes=int(s["n_support_classes"]),
             n=int(len(targets)), per_class=per_class,
             confusion=s["confusion"].tolist(), weights=str(args.weights)),
        indent=2))

    import csv
    with (REP / "per_class.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["class_id", "name_ru", "support",
                                          "precision", "recall", "f1"])
        w.writeheader()
        w.writerows(per_class)

    # confusion matrix plot
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = [names_ru.get(c, c) for c in CLASSES]
    cm = s["confusion"].astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        cm_norm = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(cm_norm, cmap="Blues")
    ax.set_xticks(range(len(CLASSES)), labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(CLASSES)), labels, fontsize=8)
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, f"{cm[i,j]:.0f}", ha="center", va="center",
                    fontsize=5, color="white" if cm_norm[i, j] > 0.5 else "black")
    fig.colorbar(im, ax=ax, label="row-normalized")
    fig.tight_layout()
    fig.savefig(REP / "confusion.png", dpi=130)
    print(f"\nwrote {REP/'test_results.json'}, {REP/'per_class.csv'}, {REP/'confusion.png'}")


if __name__ == "__main__":
    main()
