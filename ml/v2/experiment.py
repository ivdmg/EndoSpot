"""Development-only pilot. Run from the project root."""
from pathlib import Path
import csv
import sys
import numpy as np
import torch
from torchvision.models import resnet18
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from main import CLASSES, CACHE, records, targets, tensor

OUT = Path("reports/v2")
WEIGHTS = Path("models/resnet18-f37072fd.pth")
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
MEAN = torch.tensor([.485,.456,.406])[:,None,None]
STD = torch.tensor([.229,.224,.225])[:,None,None]


def batch(rows, indices):
    return torch.stack([(tensor(CACHE / rows[i]["sha256"], 160)-MEAN)/STD for i in indices]).to(DEVICE)


def network():
    model = resnet18()
    model.load_state_dict(torch.load(WEIGHTS,map_location="cpu"))
    model.fc = torch.nn.Linear(512,len(CLASSES))
    return model.to(DEVICE)


def run():
    rows = records()
    y = targets(rows)
    scores = np.zeros(y.shape, dtype=np.float32)
    fold = np.array([row["fold"] for row in rows])
    for f in (0,1):
        torch.manual_seed(42)
        rng = np.random.default_rng(42)
        model = network()
        optimizer = torch.optim.AdamW([{"params":model.layer4.parameters(),"lr":0.0001},
                                       {"params":model.fc.parameters(),"lr":0.001}])
        model.requires_grad_(False)
        model.layer4.requires_grad_(True)
        model.fc.requires_grad_(True)
        model.eval()
        groups = {}
        for i in np.flatnonzero(fold != f):
            for c in rows[i]["labels"]:
                groups.setdefault(c,{}).setdefault(rows[i]["group_id"],[]).append(i)
        for step in range(150):
            ids = []
            for _ in range(16):
                label = rng.choice(sorted(groups))
                group = rng.choice(sorted(groups[label]))
                ids.append(rng.choice(groups[label][group]))
            optimizer.zero_grad()
            logits = model(batch(rows,ids))
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits,y[ids].to(DEVICE))
            loss.backward()
            optimizer.step()
        torch.save(model.cpu().state_dict(),OUT/f"resnet-fold{f}.pt")
        model.to(DEVICE)
        with torch.inference_mode():
            ids = np.flatnonzero(fold==f)
            for start in range(0,len(ids),32):
                ix = ids[start:start+32]
                scores[ix] = model(batch(rows,ix)).sigmoid().cpu().numpy()
        print("Completed fold",f,flush=True)
    truth = y.numpy()
    np.savez_compressed(OUT/"development.npz",sha256=[r["sha256"] for r in rows],scores=scores,class_ids=CLASSES)
    with (OUT/"development.csv").open("w") as file:
        writer=csv.writer(file)
        writer.writerow(["class_id","positive","top1_hits","top1_recall","AP","supported_both_folds"])
        top=scores.argmax(axis=1)
        for c,label in enumerate(CLASSES):
            pos=truth[:,c]==1
            hits=(pos & (top==c)).sum()
            writer.writerow([label,pos.sum(),hits,hits/pos.sum(),average_precision_score(pos,scores[:,c]),all(pos[fold==f].any() for f in (0,1))])
    print("Top1",truth[np.arange(len(rows)),top].mean())


if __name__=="__main__":
    run()
