"""Fine-tune a pretrained backbone for Kvasir-Capsule 14-class classification.

V3: higher resolution (small lesions lose ~33% detail at 224 on 336px source),
class-weighted CE loss (helps rare findings without distorting the sampling
prior), and a shorter schedule to avoid the overfit regime (val hit 100% by
epoch 8 in v2). Saves both best-val and last checkpoints so the final choice
can be made on the held-out test.

Run from project root:
    .venv/bin/python ml/kvasir_cls/train.py [--arch resnet50] [--epochs 6] \
        [--size 288] [--batch 32] [--class-weight sqrt]
"""
import argparse
import json
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import (CLASSES, build_model, device, get_transforms, load_split,
                     KvasirDataset)
from metrics import predict_loader, summarize

ROOT = Path("datasets/kvasir")
OUT = Path("models/kvasir_cls")
REP = Path("reports/kvasir_cls")
SEED = 20261129


def class_weights(train_samples, mode):
    if mode == "none":
        return None
    counts = Counter(c for c, _ in train_samples)
    w = np.array([counts[i] for i in range(len(CLASSES))], dtype=np.float64)
    w = 1.0 / np.sqrt(w) if mode == "sqrt" else 1.0 / w
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32)


def make_loaders(args):
    import random as _random
    if args.data == "combined":
        all_samples = load_split(ROOT / "combined_train.csv")
    elif args.data == "mvp6":
        all_samples = load_split(ROOT / "mvp6_train.csv")
    elif args.data == "mvp6cap":
        all_samples = load_split(ROOT / "mvp6_train_caperosion.csv")
    else:
        all_samples = load_split(ROOT / "train.csv") + load_split(ROOT / "val.csv")
    # carve a 5% stratified frame-level val (monitoring / checkpoint selection only)
    _random.seed(SEED)
    val, train = [], []
    for c in range(len(CLASSES)):
        rows = [(cls, fn) for cls, fn in all_samples if cls == c]
        _random.shuffle(rows)
        n_val = max(1, int(len(rows) * 0.05))
        val.extend(rows[:n_val])
        train.extend(rows[n_val:])
    train_ds = KvasirDataset(train, get_transforms(True, args.size))
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                              num_workers=args.workers,
                              persistent_workers=args.workers > 0)
    val_ds = KvasirDataset(val, get_transforms(False, args.size))
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False,
                            num_workers=args.workers)
    return train_loader, val_loader, train


def check_amp(model, dev):
    try:
        with torch.autocast(device_type=dev, dtype=torch.float16):
            model(torch.randn(4, 3, 64, 64, device=dev))
        return True
    except Exception as e:
        print(f"amp probe failed: {e}; using fp32", flush=True)
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="resnet50")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--size", type=int, default=288)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--warmup-epochs", type=float, default=1.0)
    ap.add_argument("--class-weight", default="sqrt", choices=["none", "sqrt", "inverse"])
    ap.add_argument("--data", default="mvp6", choices=["mvp6", "mvp6cap", "combined", "kvasir"])
    ap.add_argument("--amp", type=int, default=1)
    args = ap.parse_args()

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    REP.mkdir(parents=True, exist_ok=True)

    dev = device()
    print(f"device={dev} arch={args.arch} size={args.size} batch={args.batch} "
          f"epochs={args.epochs} class_weight={args.class_weight}", flush=True)

    model = build_model(args.arch)
    model.to(dev)
    use_amp = bool(args.amp) and dev == "mps" and check_amp(model, dev)
    print(f"amp={use_amp}", flush=True)

    train_loader, val_loader, train_samples = make_loaders(args)
    steps_per_epoch = len(train_loader)
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = int(args.warmup_epochs * steps_per_epoch)
    print(f"train={len(train_samples)} val={len(val_loader.dataset)} "
          f"steps/epoch={steps_per_epoch} total={total_steps}", flush=True)

    head = model.fc if args.arch == "resnet50" else model.classifier[-1]
    head_params = set(head.parameters())
    groups = [
        {"params": [p for p in model.parameters() if p not in head_params],
         "lr": args.lr, "weight_decay": 0.01},
        {"params": list(head_params), "lr": args.lr * 10, "weight_decay": 0.0},
    ]
    opt = torch.optim.AdamW(groups)
    cw = class_weights(train_samples, args.class_weight)
    if cw is not None:
        cw = cw.to(dev)
    criterion = torch.nn.CrossEntropyLoss(weight=cw, label_smoothing=0.1)

    def lr_at(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        p = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * p))

    history = []
    best_val = -1.0
    step = 0
    t0 = time.monotonic()

    for epoch in range(1, args.epochs + 1):
        model.train()
        run_loss, n = 0.0, 0
        for x, y in train_loader:
            lr = args.lr * lr_at(step)
            opt.param_groups[0]["lr"] = lr
            opt.param_groups[1]["lr"] = lr * 10
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad()
            if use_amp:
                with torch.autocast(device_type=dev, dtype=torch.float16):
                    loss = criterion(model(x), y)
            else:
                loss = criterion(model(x), y)
            loss.backward()
            opt.step()
            run_loss += loss.item() * x.size(0)
            n += x.size(0)
            step += 1

        preds, targets = predict_loader(model, val_loader, dev)
        s = summarize(preds, targets, CLASSES)
        elapsed = time.monotonic() - t0
        print(f"epoch {epoch:02d} loss={run_loss/max(1,n):.4f} "
              f"val_acc={s['acc']:.4f} val_macroF1={s['macro_f1']:.4f} "
              f"lr={lr:.2e} {elapsed:.0f}s", flush=True)
        history.append(dict(epoch=epoch, train_loss=run_loss / max(1, n),
                            val_acc=float(s["acc"]), val_macro_f1=float(s["macro_f1"]),
                            lr=float(lr), seconds=elapsed))
        (REP / "history.json").write_text(json.dumps(history, indent=2))

        state = dict(state_dict=model.state_dict(), classes=CLASSES,
                     arch=args.arch, size=args.size, config=vars(args))
        torch.save(state, OUT / "best.pt")  # last epoch
        if s["acc"] > best_val:
            best_val = s["acc"]
            torch.save(state, OUT / "best_val.pt")

    print(f"DONE best_val_acc={best_val:.4f}", flush=True)
    (REP / "config.json").write_text(json.dumps(dict(vars(args), seed=SEED,
                                                     best_val_acc=best_val), indent=2))


if __name__ == "__main__":
    main()
