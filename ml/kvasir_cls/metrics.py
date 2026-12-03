"""Inference + metric helpers shared by train/evaluate."""
import numpy as np
import torch
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             precision_recall_fscore_support)


@torch.no_grad()
def predict_loader(model, loader, dev):
    model.eval()
    preds, targets = [], []
    for x, y in loader:
        x = x.to(dev)
        logits = model(x)
        preds.append(logits.argmax(1).cpu().numpy())
        targets.append(y.numpy())
    return np.concatenate(preds), np.concatenate(targets)


def summarize(preds, targets, class_names):
    n = len(class_names)
    acc = accuracy_score(targets, preds)
    p, r, f1, support = precision_recall_fscore_support(
        targets, preds, labels=list(range(n)), zero_division=0)
    has_support = support > 0
    macro_f1 = float(np.mean(f1[has_support])) if has_support.any() else 0.0
    macro_p = float(np.mean(p[has_support])) if has_support.any() else 0.0
    macro_r = float(np.mean(r[has_support])) if has_support.any() else 0.0
    cm = confusion_matrix(targets, preds, labels=list(range(n)))
    per_class = [
        dict(precision=float(p[i]), recall=float(r[i]), f1=float(f1[i]),
             support=int(support[i]))
        for i in range(n)
    ]
    return dict(acc=float(acc), macro_f1=macro_f1, macro_precision=macro_p,
                macro_recall=macro_r, per_class=per_class, confusion=cm,
                n_support_classes=int(has_support.sum()))
