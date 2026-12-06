"""Fine-tune a ResNet-50 to detect GI landmarks (pylorus / ileocecal valve).

One decisive run on Apple MPS. Frames are grouped by video: val = 4 unseen
studies, test = 9 unseen studies, demo studies are excluded entirely.

Run from project root:
    .venv/bin/python ml/organ/train.py --epochs 5 --size 224 --batch 32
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

from dataset import (CLASSES, LandmarkDataset, build_model, device,
                     get_transforms, load_rows)

PROJECT = Path(__file__).resolve().parent.parent.parent
DATA = PROJECT / "datasets" / "organ"
OUT = PROJECT / "models" / "organ"
REP = PROJECT / "reports" / "organ"
SEED = 20261206


def class_weights(rows, mode):
    counts = Counter(r["y"] for r in rows)
    w = np.array([counts[i] for i in range(len(CLASSES))], dtype=np.float64)
    w = 1.0 / np.sqrt(w) if mode == "sqrt" else 1.0 / w
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32)


def macro_f1(preds, targets, n_classes):
    f1s = []
    for c in range(n_classes):
        tp = sum(1 for p, t in zip(preds, targets) if p == c and t == c)
        fp = sum(1 for p, t in zip(preds, targets) if p == c and t != c)
        fn = sum(1 for p, t in zip(preds, targets) if p != c and t == c)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return float(np.mean(f1s)), f1s


def evaluate(model, loader, dev):
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for x, y in loader:
            p = model(x.to(dev)).argmax(1).cpu().tolist()
            preds.extend(p)
            targets.extend(y.tolist())
    acc = sum(p == t for p, t in zip(preds, targets)) / max(1, len(targets))
    f1, per = macro_f1(preds, targets, len(CLASSES))
    return acc, f1, per


def check_amp(model, dev):
    try:
        with torch.autocast(device_type=dev, dtype=torch.float16):
            model(torch.randn(4, 3, 64, 64, device=dev))
        return True
    except Exception as exc:  # pragma: no cover - device specific
        print(f"amp probe failed: {exc}; using fp32", flush=True)
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="resnet50")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--warmup-epochs", type=float, default=0.5)
    ap.add_argument("--class-weight", default="sqrt",
                    choices=["none", "sqrt", "inverse"])
    ap.add_argument("--amp", type=int, default=1)
    args = ap.parse_args()

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    REP.mkdir(parents=True, exist_ok=True)

    dev = device()
    print(f"device={dev} arch={args.arch} size={args.size} batch={args.batch} "
          f"epochs={args.epochs} class_weight={args.class_weight}", flush=True)

    train_rows = load_rows(DATA / "train.csv")
    val_rows = load_rows(DATA / "val.csv")
    counts = Counter(r["y"] for r in train_rows)
    print("train", len(train_rows), {CLASSES[k]: v for k, v in counts.items()},
          flush=True)
    print("val", len(val_rows), flush=True)

    model = build_model(args.arch).to(dev)
    use_amp = bool(args.amp) and dev == "mps" and check_amp(model, dev)
    print(f"amp={use_amp}", flush=True)

    train_ds = LandmarkDataset(train_rows, get_transforms(True, args.size))
    val_ds = LandmarkDataset(val_rows, get_transforms(False, args.size))
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                              num_workers=args.workers,
                              persistent_workers=args.workers > 0,
                              drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False,
                            num_workers=args.workers)

    steps_per_epoch = len(train_loader)
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = int(args.warmup_epochs * steps_per_epoch)
    print(f"steps/epoch={steps_per_epoch} total={total_steps}", flush=True)

    head = model.fc if args.arch.startswith("resnet") else model.classifier[-1]
    head_params = set(head.parameters())
    groups = [
        {"params": [p for p in model.parameters() if p not in head_params],
         "lr": args.lr, "weight_decay": 0.01},
        {"params": list(head_params), "lr": args.lr * 10, "weight_decay": 0.0},
    ]
    opt = torch.optim.AdamW(groups)
    cw = class_weights(train_rows, args.class_weight).to(dev)
    criterion = torch.nn.CrossEntropyLoss(weight=cw, label_smoothing=0.05)

    def lr_at(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        p = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * p))

    history, best, step, t0 = [], -1.0, 0, time.monotonic()
    log_path = REP / "train.log"
    log = log_path.open("w")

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
            if step % 50 == 0:
                msg = (f"  step {step}/{total_steps} loss={run_loss/max(1,n):.4f} "
                       f"{time.monotonic()-t0:.0f}s")
                print(msg, flush=True)
                log.write(msg + "\n")
                log.flush()

        acc, f1, per = evaluate(model, val_loader, dev)
        elapsed = time.monotonic() - t0
        line = (f"epoch {epoch:02d} loss={run_loss/max(1,n):.4f} val_acc={acc:.4f} "
                f"val_macroF1={f1:.4f} per={['%.2f' % v for v in per]} "
                f"lr={lr:.2e} {elapsed:.0f}s")
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()
        history.append(dict(epoch=epoch, train_loss=run_loss / max(1, n),
                            val_acc=acc, val_macro_f1=f1,
                            val_per_f1=per, lr=lr, seconds=elapsed))
        (REP / "history.json").write_text(json.dumps(history, indent=2))

        state = dict(state_dict=model.state_dict(), classes=CLASSES,
                     arch=args.arch, size=args.size, config=vars(args))
        torch.save(state, OUT / "last.pt")
        if f1 > best:
            best = f1
            torch.save(state, OUT / "best.pt")
            print(f"  saved best.pt (val_macroF1={best:.4f})", flush=True)

    log.close()
    (REP / "config.json").write_text(json.dumps(
        dict(vars(args), seed=SEED, best_val_macro_f1=best), indent=2))
    print(f"DONE best_val_macroF1={best:.4f}", flush=True)


if __name__ == "__main__":
    main()
