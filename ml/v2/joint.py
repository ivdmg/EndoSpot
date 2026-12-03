"""Development-only adapter. Run from the EndoSpot root."""
import csv
import math
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch.utils.data import Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from main import CACHE, CLASSES, records, tensor


def read(path):
    with path.open() as stream:
        yield from csv.DictReader(stream)


class Development(Dataset):
    def __init__(self, pilot=False, size=224):
        root = Path("datasets/galar") / ("prepared" if pilot else "main")
        self.size = size
        mapping = {r["source_label"]:r["target_id"] for r in read(root/"label_map.csv") if r["source_label"]}
        self.classes = list(dict.fromkeys([*CLASSES,*mapping.values()]))
        self.rows = []
        groups, hashes = {}, {}
        def add(path, source, group, sha, split, weight, labels):
            if groups.setdefault(group,split) != split or hashes.setdefault(sha,(group,split)) != (group,split):
                raise ValueError(f"Development overlap at {sha}")
            if not path.is_file() or not math.isfinite(weight) or weight <= 0:
                raise ValueError(f"Invalid input {path}")
            self.rows.append((path,source,group,sha,split,weight,labels))

        for r in records():
            add(CACHE/r["sha256"], r["source"], r["group_id"], r["sha256"],
                "train" if r["fold"]==1 else "validation", 1., dict.fromkeys(r["labels"],1))
        for r in read(root/"manifest.csv"):
            if r["split"] not in {"train","validation"} or not 1<=int(r["study_id"])<=60:
                raise ValueError("Unexpected study or split")
            labels = {}
            for key,target in mapping.items():
                value = r[key]
                if value.strip():
                    value = float(value)
                    if value not in (0,1):
                        raise ValueError((key,value))
                    labels[target] = int(value)
            weight = 1. if pilot or r["split"]=="train" else float(r["evaluation_weight"])
            add(Path(r["path"]),r["source"],r["group_id"],r["sha256"],r["split"],weight,labels)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self,index):
        path,source,group,sha,split,weight,labels = self.rows[index]
        return dict(image=tensor(path,self.size),target=torch.tensor([labels.get(c,0) for c in self.classes]).float(),
                    mask=torch.tensor([c in labels for c in self.classes]),source=source,group=group,
                    sha256=sha,split=split,weight=weight)


def masked_loss(logits,target,mask):
    if not mask.any():
        raise ValueError("Batch contains no annotated pairs")
    return torch.nn.functional.binary_cross_entropy_with_logits(logits[mask],target[mask])


def metrics(target,score,mask,weight,threshold):
    """One source, one class, fixed threshold. Unknown pairs excluded."""
    y,s,w = [np.asarray(a)[mask] for a in (target,score,weight)]
    hit = s >= threshold
    tp,fp,fn,tn = [float(w[m].sum()) for m in (hit&(y==1),hit&(y==0),~hit&(y==1),~hit&(y==0))]
    return dict(tp=tp,fp=fp,fn=fn,tn=tn,known=len(y),positive=int(y.sum()),
                precision=tp/(tp+fp) if tp+fp and tn+fp else None, recall=tp/(tp+fn) if tp+fn else None,
                ap=average_precision_score(y,s,sample_weight=w) if len(set(y))==2 else None)


def auxiliary_members():
    """Positive assignments for a separate, source-confounded pretraining ablation."""
    aliases = {"Angioectasia":"angiectasia","Erosion":"erosion","Erythema":"erythema",
               "Foreign Body":"foreign_body","Lymphangiectasia":"lymphangiectasia",
               "Polyp":"polyp","Ulcer":"ulcer","Worms":"worms"}
    samples = {}
    for r in read(Path("datasets/derived/external_index.csv")):
        if r["origin"] not in {"KID","SEE-AI"} or r["label"] not in aliases:
            continue
        if int(r["kvasir_exact"]) or int(r["kvasir_min_hamming"])<=4:
            continue
        row = samples.setdefault(r["sha256"],dict(member=r["member"],source=r["origin"],labels=set()))
        row["labels"].add(aliases[r["label"]])
    return samples
