"""Build notebooks/10-demo.ipynb from cell definitions.

Run from project root:  .venv/bin/python ml/kvasir_cls/make_notebook.py
"""
import nbformat as nbf
from pathlib import Path

nb = nbf.v4.new_notebook()
nb.metadata = {
    "kernelspec": {"display_name": "Python 3.12 (EndoSpot)", "language": "python", "name": "endospot"},
    "language_info": {"name": "python", "version": "3.12"},
}

cells = []

md = lambda t: cells.append(nbf.v4.new_markdown_cell(t))
code = lambda t: cells.append(nbf.v4.new_code_cell(t))

md("""# EndoSpot · демо распознавания кадров капсульной эндоскопии

Эта тетрадь прогоняет обученную модель (ResNet-50, **6 классов MVP**: норма,
кровотечение, полип, язва, эрозия, ангиоэктазия) на случайных кадрах и сравнивает
ответ модели с эталонной разметкой.

**Что на экране:**
- слева — сам кадр,
- «на самом деле» — класс из разметки датасета (эталон),
- «предсказано» — класс, который вернула модель, с уверенностью,
- зелёная рамка = ответ совпал, красная = ошибка.

Запусти ячейки по порядку (Run All). Модель загружается один раз в первой ячейке.""".strip())

code('''import sys, random
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

# locate the project root (has ml/kvasir_cls/dataset.py)
root = Path.cwd()
for p in [root, *root.parents, Path.home() / "УлГТУ" / "EndoSpot"]:
    if (p / "ml" / "kvasir_cls" / "dataset.py").exists():
        root = p
        break
sys.path.insert(0, str(root / "ml" / "kvasir_cls"))
from dataset import (CLASSES, build_model, device, get_transforms, load_split,
                     KvasirDataset, russian_names, PROJECT_ROOT)
root = PROJECT_ROOT   # authoritative absolute root (independent of kernel cwd)

DEV = device()
NAMES_RU = russian_names()
print("device:", DEV, "| classes:", len(CLASSES))''')

code('''# Загрузка весов (файл models/kvasir_cls/best.pt)
CKPT = torch.load(root / "models" / "kvasir_cls" / "best.pt", map_location="cpu")
ARCH = CKPT.get("arch", "resnet50")
SIZE = CKPT.get("size", 224)
model = build_model(ARCH)
model.load_state_dict(CKPT["state_dict"])
model.to(DEV).eval()
TF = get_transforms(False, SIZE)
print(f"loaded {ARCH} @ {SIZE}px")''')

code('''# Эталон: имя файла -> класс (отложенный тест, 6 классов MVP)
TEST_SAMPLES = load_split(root / "datasets" / "kvasir" / "mvp6_test.csv")
IDX_TO_CLASS = {i: c for i, c in enumerate(CLASSES)}
TRUTH = {fn: cls for cls, fn in TEST_SAMPLES}   # filename -> class index
ALL_IMGS = {fn for _, fn in TEST_SAMPLES}

@torch.no_grad()
def predict(image):
    x = TF(image).unsqueeze(0).to(DEV)
    probs = model(x).softmax(1)[0].cpu().numpy()
    order = probs.argsort()[::-1]
    return order, probs

def show_prediction(filename, ax=None):
    cls = TRUTH[filename]
    img = Image.open(root / "datasets" / "kvasir" / "images" / CLASSES[cls] / filename).convert("RGB")
    order, probs = predict(img)
    pred, conf = order[0], probs[order[0]]
    ok = pred == cls
    if ax is None:
        fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(img)
    ax.set_title(f"{CLASSES[pred]} ({conf*100:.1f}%)", fontsize=11,
                 color="green" if ok else "red")
    ax.axis("off")
    return dict(filename=filename, truth=CLASSES[cls], truth_ru=NAMES_RU.get(CLASSES[cls], ""),
                predicted=CLASSES[pred], pred_ru=NAMES_RU.get(CLASSES[pred], ""),
                confidence=float(conf), correct=bool(ok), top3=[
                    (CLASSES[i], float(probs[i])) for i in order[:3]])''')

md("""## 1. Один случайный кадр

Каждый запуск этой ячейки берёт **новый** случайный кадр из отложенного теста
(эти кадры модель не видела при обучении).""".strip())

code('''r = show_prediction(random.choice(list(ALL_IMGS)))
print(f"НА САМОМ ДЕЛЕ : {r['truth']}  ({r['truth_ru']})")
print(f"ПРЕДСКАЗАНО    : {r['predicted']}  ({r['pred_ru']})")
print(f"Уверенность    : {r['confidence']*100:.1f}%")
print(f"Совпало        : {'ДА ✅' if r['correct'] else 'НЕТ ❌'}")
print("Топ-3:", ", ".join(f"{c} {p*100:.1f}%" for c, p in r["top3"]))''')

md("""## 2. Сетка случайных кадров (что на самом деле vs предсказание)""".strip())

code('''N = 16
files = random.sample(sorted(ALL_IMGS), N)
fig, axes = plt.subplots(4, 4, figsize=(16, 16))
correct = 0
for ax, fn in zip(axes.ravel(), files):
    r = show_prediction(fn, ax)
    correct += r["correct"]
    ax.set_xlabel(f"на самом деле: {r['truth']}", fontsize=9)
print(f"Верных: {correct} / {N}  ({correct/N*100:.1f}%)")
plt.tight_layout()
plt.show()''')

md("""## 3. Свой кадр (необязательно)

Укажи путь к любому JPEG/PNG — модель предскажет класс. Если файла нет,
берётся случайный кадр теста.""".strip())

code('''custom = ""   # например: "/Users/ivan/УлГТУ/EndoSpot/datasets/kvasir/images/polyp/<имя>.jpg"
if custom and Path(custom).exists():
    img = Image.open(custom).convert("RGB")
    order, probs = predict(img)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(img); ax.axis("off")
    top = order[0]
    ax.set_title(f"{CLASSES[top]} ({probs[top]*100:.1f}%)", fontsize=12)
    plt.show()
    print("Топ-3:", ", ".join(f"{CLASSES[i]} ({NAMES_RU.get(CLASSES[i], '')}) {probs[i]*100:.1f}%"
                              for i in order[:3]))
else:
    print("Файл не указан — беру случайный кадр теста:")
    r = show_prediction(random.choice(list(ALL_IMGS)))
    print(f"  {r['filename']}: на самом деле {r['truth']} -> предсказано {r['predicted']} "
          f"({r['confidence']*100:.1f}%) {'✅' if r['correct'] else '❌'}")''')

md("""## 4. Полная оценка на отложенном тесте (необязательно, ~24 тыс. кадров)

Считает top-1 accuracy, macro-F1 и поклассовые precision/recall/F1.
Занимает несколько минут на MPS.""".strip())

code('''from torch.utils.data import DataLoader
from metrics import predict_loader, summarize

ds = KvasirDataset(TEST_SAMPLES, TF)
loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=4)
preds, targets = predict_loader(model, loader, DEV)
s = summarize(preds, targets, CLASSES)
print(f"top-1 accuracy = {s['acc']*100:.2f}%   (n = {len(targets)})")
print(f"macro-F1       = {s['macro_f1']*100:.2f}%")
print()
print(f"{'класс':24s} {'supp':>5s} {'prec':>6s} {'rec':>6s} {'f1':>6s}")
for i, c in enumerate(CLASSES):
    d = s["per_class"][i]
    print(f"{c:24s} {int(d['support']):5d} {d['precision']*100:5.1f}% "
          f"{d['recall']*100:5.1f}% {d['f1']*100:5.1f}%")''')

md("""## 5. Сравнение с другими моделями и подходами

Сводная статистика по всем подходам, которые мы пробовали, и по литературе.
Где задача — детекция, метрика macro-AP; где классификация — top-1 / macro-F1.
Это разные метрики разных задач, поэтому сравниваем внутри своей группы.

| Модель / подход | Задача | Метрика | Результат |
|---|---|---|---|
| YOLO v2 (joint) | детекция, 10 патологий | взвешенная macro-AP | 0.059 |
| YOLO v3 | детекция, 10 патологий | взвешенная macro-AP | 0.056 |
| ResNet-50, 15 классов (Kvasir + Capsule Vision) | классификация | top-1 / macro-F1 | 73.0% / 0.370 |
| ResNet-50, 288px, 15 классов | классификация | top-1 / macro-F1 | 71.5% / 0.347 |
| **ResNet-50, 6 классов (наш MVP)** | классификация | top-1 / macro-F1 | **93.6% / 0.50** |
| ResNet-50/224 (литература) | классификация | macro-F1 | 0.189 |
| Swin-B/384 (SOTA, литература) | классификация | macro-F1 | 0.345 |

**Почему YOLO проиграл:** YOLO — детектор (обводит рамки), а у нас классификация
кадра. На шумных многометочных данных macro-AP вышел ~0,06 (уровень случайного).
Переход на ResNet-50-классификатор поднял macro-F1 до 0,37 (15 классов) и 0,50
(6 классов MVP). Наша 6-классовая модель обходит и литературный ResNet-50 (0,189),
и Swin-B/384 (0,345) на честном разбиении по пациентам.""")

code('''import json
from pathlib import Path

# Живые цифры нашей модели из файла результатов + сводка по остальным подходам
res = json.loads((root / "reports/kvasir_cls/test_results.json").read_text(encoding="utf-8"))
ours = f"{res['top1_acc']*100:.1f}% / {res['macro_f1']*100:.1f}%"

rows = [
    ("YOLO v2 (детекция, 10 патологий)", "взвешенная macro-AP", "0.059"),
    ("YOLO v3 (детекция, 10 патологий)", "взвешенная macro-AP", "0.056"),
    ("ResNet-50, 15 классов", "top-1 / macro-F1", "73.0% / 0.370"),
    ("ResNet-50, 288px, 15 классов", "top-1 / macro-F1", "71.5% / 0.347"),
    ("ResNet-50/224 (литература)", "macro-F1", "0.189"),
    ("Swin-B/384 (SOTA, литература)", "macro-F1", "0.345"),
    ("ResNet-50, 6 классов - наш MVP", "top-1 / macro-F1", ours),
]
print(f"{'Модель / подход':<38}{'Метрика':<24}{'Результат':<16}")
print("-" * 78)
for m, k, v in rows:
    print(f"{m:<38}{k:<24}{v:<16}")
print()
print(f"Отложенный тест нашей модели: n = {res['n']} кадров, "
      f"macro-precision = {res['macro_precision']*100:.1f}%, "
      f"macro-recall = {res['macro_recall']*100:.1f}%")''')

nb.cells = cells
out = Path("notebooks/10-demo.ipynb")
nbf.write(nb, out)
print("wrote", out, "|", len(cells), "cells")
