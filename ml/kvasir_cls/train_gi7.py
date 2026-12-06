"""Fine-tune the 7-class GI model (6 findings + stomach) on Apple MPS.

Initialised from models/kvasir_cls/best.pt (the 6-class MVP model) so the six
pathology classes start from the already validated solution; only the new
`stomach` class and the head are learned from scratch. That keeps the held-out
Kvasir test comparable: if the numbers there drop, the fix is not acceptable.

One decisive run, not a sweep:
    .venv/bin/python ml/kvasir_cls/train_gi7.py --epochs 5

Artifacts:
    models/kvasir_cls/gi7_best.pt, gi7_last.pt
    reports/kvasir_cls_gi7/{config.json,history.json,train.log}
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

from gi7 import CLASSES, Gi7Dataset, build_model, device, get_transforms, load_rows
from metrics import summarize  # same metric code as the 6-class report

PROJECT = Path(__file__).resolve().parent.parent.parent
DATA = PROJECT / "datasets" / "kvasir"
OUT = PROJECT / "models" / "kvasir_cls"
REP = PROJECT / "reports" / "kvasir_cls_gi7"
INIT = OUT / "best.pt"
SEED = 20261206


def stratified_holdout(rows, frac=0.05):
    """Frame-level monitoring slice. Only for checkpoint selection; the reported
    numbers come from video-disjoint gi7_test_* splits."""
    rng = np.random.default_rng(SEED)
    val, train = [], []
    by_class = {}
    for r in rows:
        by_class.setdefault(r["y"], []).append(r)
    for y, cls_rows in by_class.items():
        idx = rng.permutation(len(cls_rows))
        n_val = max(1, int(len(cls_rows) * frac))
        val.extend(cls_rows[i] for i in idx[:n_val])
        train.extend(cls_rows[i] for i in idx[n_val:])
    return train, val


def class_weights(rows, mode="sqrt"):
    counts = Counter(r["y"] for r in rows)
    w = np.array([counts[i] for i in range(len(CLASSES))], dtype=np.float64)
    w = 1.0 / np.sqrt(w) if mode == "sqrt" else 1.0 / w
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32)


def check_amp(model, dev):
    try:
        with torch.autocast(device_type=dev, dtype=torch.float16):
            model(torch.randn(4, 3, 64, 64, device=dev))
        return True
    except Exception as exc:  # pragma: no cover
        print(f"amp probe failed: {exc}; using fp32", flush=True)
        return False


@torch.no_grad()
def evaluate(model, loader, dev):
    model.eval()
    preds, targets, probs = [], [], []
    for x, y in loader:
        x = x.to(dev)
        with torch.autocast(device_type=dev, dtype=torch.float16, enabled=True):
            out = model(x)
        p = out.float().softmax(1).cpu().numpy()
        probs.append(p)
        preds.extend(p.argmax(1).tolist())
        targets.extend(y.tolist())
    probs = np.concatenate(probs)
    return preds, targets, probs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="resnet50")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--warmup-epochs", type=float, default=0.5)
    ap.add_argument("--patience", type=int, default=2)
    args = ap.parse_args()

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    REP.mkdir(parents=True, exist_ok=True)

    dev = device()
    rows = load_rows(DATA / "gi7_train.csv")
    stomach_val = load_rows(DATA / "gi7_val.csv")
    train, holdout = stratified_holdout(rows)

    train_loader = DataLoader(Gi7Dataset(train, get_transforms(True, args.size)),
                              batch_size=args.batch, shuffle=True,
                              num_workers=args.workers, drop_last=False)
    val_rows = holdout + stomach_val
    val_loader = DataLoader(Gi7Dataset(val_rows, get_transforms(False, args.size)),
                            batch_size=args.batch, shuffle=False,
                            num_workers=args.workers)

    model = build_model(args.arch, num_classes=len(CLASSES), pretrained=True)
    if INIT.exists():
        ckpt = torch.load(INIT, map_location="cpu")
        state = {k: v for k, v in ckpt["state_dict"].items() if not k.startswith("fc.")}
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(f"init from {INIT.name}: missing={len(missing)} unexpected={len(unexpected)}",
              flush=True)
    model.to(dev)
    use_amp = check_amp(model, dev)

    head = model.fc
    head_params = set(head.parameters())
    groups = [
        {"params": [p for p in model.parameters() if p not in head_params],
         "lr": args.lr, "weight_decay": 0.01},
        {"params": list(head_params), "lr": args.lr * 10, "weight_decay": 0.0},
    ]
    opt = torch.optim.AdamW(groups)
    cw = class_weights(train).to(dev)
    criterion = torch.nn.CrossEntropyLoss(weight=cw, label_smoothing=0.1)

    steps = len(train_loader)
    total = args.epochs * steps
    warm = int(args.warmup_epochs * steps)

    def lr_at(step):
        if step < warm:
            return step / max(1, warm)
        p = (step - warm) / max(1, total - warm)
        return 0.5 * (1 + math.cos(math.pi * p))

    print(f"device={dev} arch={args.arch} size={args.size} batch={args.batch} "
          f"train={len(train)} holdout={len(holdout)} stomach_val={len(stomach_val)} "
          f"steps/epoch={steps} amp={use_amp}", flush=True)

    history, best, stale, step, t0 = [], -1.0, 0, 0, time.monotonic()
    lr = args.lr
    for epoch in range(1, args.epochs + 1):
        model.train()
        run_loss, n = 0.0, 0
        for x, y in train_loader:
            lr = args.lr * lr_at(step)
            opt.param_groups[0]["lr"] = lr
            opt.param_groups[1]["lr"] = lr * 10
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad()
            with torch.autocast(device_type=dev, dtype=torch.float16, enabled=use_amp):
                loss = criterion(model(x), y)
            loss.backward()
            opt.step()
            run_loss += loss.item() * x.size(0)
            n += x.size(0)
            step += 1

        preds, targets, probs = evaluate(model, val_loader, dev)
        s = summarize(preds, targets, CLASSES)
        # stomach-only accuracy on the Galar validation studies
        off = len(holdout)
        st_pred = preds[off:]
        st_acc = float(np.mean([p == t for p, t in zip(st_pred, targets[off:])])) if st_pred else 0.0
        elapsed = time.monotonic() - t0
        line = (f"epoch {epoch:02d} loss={run_loss/max(1,n):.4f} val_acc={s['acc']:.4f} "
                f"val_macroF1={s['macro_f1']:.4f} stomach_acc={st_acc:.4f} "
                f"elapsed={elapsed:.0f}s")
        print(line, flush=True)
        history.append(dict(epoch=epoch, train_loss=run_loss / max(1, n),
                            val_acc=float(s["acc"]), val_macro_f1=float(s["macro_f1"]),
                            stomach_val_acc=st_acc, seconds=elapsed, lr=lr))
        (REP / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

        state = dict(state_dict=model.state_dict(), classes=CLASSES, arch=args.arch,
                     size=args.size, config=vars(args))
        torch.save(state, OUT / "gi7_last.pt")
        score = 0.5 * st_acc + 0.5 * float(s["macro_f1"])
        if score > best:
            best, stale = score, 0
            torch.save(state, OUT / "gi7_best.pt")
        else:
            stale += 1
            if stale >= args.patience:
                print("early stop: no improvement", flush=True)
                break

    print(f"DONE best_score={best:.4f}", flush=True)
    (REP / "config.json").write_text(json.dumps(dict(vars(args), seed=SEED,
                                                     best_score=best), indent=2),
                                     encoding="utf-8")


if __name__ == "__main__":
    main()
