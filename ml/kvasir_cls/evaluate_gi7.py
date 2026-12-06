"""Evaluate the 7-class GI model against the 6-class baseline and the new
`stomach` class.

Three questions, three blocks:

1. Regression check — does adding `stomach` cost anything on the six pathology
   classes? Same video-level test split as the 6-class report, so the numbers
   are directly comparable with reports/kvasir_cls/test_results.json.
2. Gastric false positives — on held-out Galar studies, how often does the new
   model still call gastric frames a finding, and what did the old model do?
3. Sanity on real gastric findings — the test studies carry a few frames with
   `hematin` / `erythema`; report them separately so a "fix" that swallows true
   pathology is visible.

Run from project root:  .venv/bin/python ml/kvasir_cls/evaluate_gi7.py
"""
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from dataset import build_model, device, get_transforms
from gi7 import CLASSES, CLASS_RU, Gi7Dataset, load_rows

PROJECT = Path(__file__).resolve().parent.parent.parent
DATA = PROJECT / "datasets" / "kvasir"
MODELS = PROJECT / "models" / "kvasir_cls"
REP = PROJECT / "reports" / "kvasir_cls_gi7"
OLD = MODELS / "best.pt"
NEW = MODELS / "gi7_best.pt"
SIX = CLASSES[:6]


def load(weights, num_classes):
    ckpt = torch.load(weights, map_location="cpu")
    model = build_model("resnet50", num_classes=num_classes, pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device()).eval()
    return model, ckpt


@torch.no_grad()
def predict(model, rows, size):
    dev = device()
    ds = Gi7Dataset(rows, get_transforms(False, size))
    dl = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)
    probs, ys = [], []
    for x, y in dl:
        probs.append(model(x.to(dev)).float().softmax(1).cpu().numpy())
        ys.extend(y.tolist())
    return np.concatenate(probs), np.array(ys)


def per_class(preds, targets, classes):
    out = []
    for i, c in enumerate(classes):
        tp = int(((preds == i) & (targets == i)).sum())
        fp = int(((preds == i) & (targets != i)).sum())
        fn = int(((preds != i) & (targets == i)).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        out.append(dict(class_id=c, name_ru=CLASS_RU.get(c, c),
                        support=int((targets == i).sum()), precision=round(prec, 4),
                        recall=round(rec, 4), f1=round(f1, 4)))
    return out


def main():
    dev = device()
    print(f"device={dev}", flush=True)
    new, ck = load(NEW, len(CLASSES))
    old, ock = load(OLD, len(SIX))
    size = int(ck.get("size", 224))
    print(f"new classes: {ck['classes']} size={size}", flush=True)

    # ---- 1. regression on the six pathology classes -------------------------
    test6 = load_rows(DATA / "gi7_test_mvp6.csv")
    p6_new, y6 = predict(new, test6, size)
    p6_old, _ = predict(old, test6, size)
    pred_new = p6_new.argmax(1)
    pred_old = p6_old.argmax(1)
    # The MVP6 split (built before this work) shares three groups between train
    # and test: two Kvasir studies and the external KID prefix. Report the full
    # test for comparability with the old report and the clean part separately.
    leaked = {"8ebf0e483cac48d6", "bca26705313a4644", "KID"}
    clean = np.array([r["study"] not in leaked for r in test6])
    reg = dict(
        n=len(test6),
        new_top1=round(float((pred_new == y6).mean()), 4),
        old_top1=round(float((pred_old == y6).mean()), 4),
        new=per_class(pred_new, y6, SIX),
        old=per_class(pred_old, y6, SIX),
        new_agreement_with_old=round(float((pred_new == pred_old).mean()), 4),
        stomach_leak=round(float((pred_new == CLASSES.index("stomach")).mean()), 4),
        clean_n=int(clean.sum()),
        clean_new_top1=round(float((pred_new[clean] == y6[clean]).mean()), 4),
        clean_old_top1=round(float((pred_old[clean] == y6[clean]).mean()), 4),
        clean_new_f1=round(float(np.mean([c["f1"] for c in per_class(
            pred_new[clean], y6[clean], SIX)])), 4),
        clean_old_f1=round(float(np.mean([c["f1"] for c in per_class(
            pred_old[clean], y6[clean], SIX)])), 4),
    )
    print("regression:", json.dumps({k: v for k, v in reg.items() if k in
                                    ("n", "new_top1", "old_top1", "new_agreement_with_old",
                                     "stomach_leak")}), flush=True)

    # ---- 2. gastric frames from held-out Galar studies ----------------------
    st = load_rows(DATA / "gi7_test_stomach.csv")
    ps_new, _ = predict(new, st, size)
    ps_old, _ = predict(old, st, size)
    new_pred = ps_new.argmax(1)
    old_pred = ps_old.argmax(1)
    stomach_i = CLASSES.index("stomach")
    patho_i = {CLASSES.index(c) for c in SIX if c != "normal_clean_mucosa"}
    gastric = dict(
        n=len(st),
        new_stomach_acc=round(float((new_pred == stomach_i).mean()), 4),
        old_stomach_acc=round(float((old_pred == CLASSES.index("normal_clean_mucosa")).mean()), 4),
        old_flagged_as_finding=round(float(np.isin(old_pred, list(patho_i)).mean()), 4),
        new_flagged_as_finding=round(float(np.isin(new_pred, list(patho_i)).mean()), 4),
        old_top_preds=dict(Counter(SIX[i] for i in old_pred).most_common()),
        new_top_preds=dict(Counter(CLASSES[i] for i in new_pred).most_common()),
    )
    print("gastric:", json.dumps(gastric, ensure_ascii=False), flush=True)

    # ---- 3. real gastric pathology must not be swallowed -------------------
    # Frames in the test studies that carry haemitin / erythema are pathology
    # on purpose; count what the new model says about them.
    keep = []
    import csv as _csv
    galar_rows = {}
    for row in _csv.DictReader((PROJECT / "datasets/galar/prepared/manifest.csv").open()):
        if row.get("stomach") == "1":
            galar_rows[Path(row["path"]).name] = row
    for r in st:
        meta = galar_rows.get(Path(r["path"]).name)
        if meta and (meta.get("hematin") == "1" or meta.get("erythema") == "1"
                     or meta.get("blood") == "1"):
            keep.append(r)
    real: dict = {"n": len(keep)}
    if keep:
        pr, _ = predict(new, keep, size)
        pr_old, _ = predict(old, keep, size)
        real["new_preds"] = dict(Counter(CLASSES[i] for i in pr.argmax(1)).most_common())
        real["old_preds"] = dict(Counter(SIX[i] for i in pr_old.argmax(1)).most_common())
        real["new_stomach_share"] = round(float((pr.argmax(1) == stomach_i).mean()), 4)
    print("real gastric findings:", json.dumps(real, ensure_ascii=False), flush=True)

    out = dict(regression=reg, gastric=gastric, real_gastric_findings=real,
               classes=CLASSES, weights=str(NEW))
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "test_results.json").write_text(json.dumps(out, indent=2, ensure_ascii=False),
                                           encoding="utf-8")
    write_report(out)


def write_report(res):
    reg, gas, real = res["regression"], res["gastric"], res["real_gastric_findings"]
    lines = ["# 7-классовая модель: 6 находок + желудок", "",
             "Цель — убрать ложные находки в желудке, не потеряв качество на шести "
             "классах патологий. Модель инициализирована весами 6-классовой "
             "(`models/kvasir_cls/best.pt`), дообучена с добавлением класса `stomach` "
             "(1 893 желудочных кадра Galar, сплит по исследованиям).", "",
             "## 1. Регрессия на шести классах (тестовый сплит MVP6, как в старом отчёте)", "",
             f"Точность top-1: **{reg['new_top1']:.4f}** (было {reg['old_top1']:.4f}), "
             f"кадров {reg['n']}. Доля кадров, ушедших в класс `stomach`: "
             f"{reg['stomach_leak']:.4f}. Согласие предсказаний со старой моделью: "
             f"{reg['new_agreement_with_old']:.4f}.", "",
             f"Чистое подмножество без групп, пересекавшихся с обучением "
             f"(pre-existing утечка в MVP6-сплите): {reg['clean_n']} кадров, "
             f"top-1 {reg['clean_new_top1']:.4f} против {reg['clean_old_top1']:.4f}, "
             f"macro-F1 {reg['clean_new_f1']:.3f} против {reg['clean_old_f1']:.3f}.", "",
             "| Класс | Поддержка | Precision | Recall | F1 (new) | F1 (old) |",
             "|---|---:|---:|---:|---:|---:|"]
    for n, o in zip(reg["new"], reg["old"]):
        lines.append(f"| {n['name_ru']} | {n['support']} | {n['precision']:.3f} | "
                     f"{n['recall']:.3f} | {n['f1']:.3f} | {o['f1']:.3f} |")
    lines += ["", "## 2. Желудочные кадры вне обучающих исследований (Galar, studies 7 и 6)", "",
              f"Кадров {gas['n']}. Новая модель называет их `stomach` в "
              f"**{gas['new_stomach_acc']:.1%}** случаев; старая модель называла их "
              f"нормой лишь в {gas['old_stomach_acc']:.1%} случаев и в "
              f"**{gas['old_flagged_as_finding']:.1%}** ставила какую-то находку. "
              f"У новой модели доля находок на этих кадрах — "
              f"{gas['new_flagged_as_finding']:.1%}.", "",
              "Распределение предсказаний (старая → новая):",
              "", f"- старая: `{gas['old_top_preds']}`", f"- новая: `{gas['new_top_preds']}`", ""]
    if not real.get("n"):
        lines += ["## 3. Настоящие желудочные находки в тесте", "",
                  "**Проверка не выполнена:** в отложенных желудочных кадрах Galar нет ни "
                  "одного кадра с метками `hematin`/`erythema`/`blood`, поэтому утверждать, "
                  "что модель не «съедает» настоящую желудочную патологию, по этим данным "
                  "нельзя. Это открытый пробел, а не пройденный тест.", ""]
    if real.get("n"):
        lines += ["## 3. Настоящие желудочные находки в тесте", "",
                  f"Кадров с метками `hematin`/`erythema`/`blood` — {real['n']}. "
                  f"Новая модель относит к `stomach` {real['new_stomach_share']:.1%} из них "
                  f"(это цена «лечения» ложных срабатываний). Распределение: "
                  f"`{real['new_preds']}`, старая модель: `{real['old_preds']}`.", ""]
    (REP / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
