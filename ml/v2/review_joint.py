"""Recompute diagnostic slices from the frozen validation predictions."""
import json

import pandas as pd

from run_joint import OUT, np, metrics, precision_recall_curve
from joint import read, Path

def run():
    selection = json.loads((OUT/"selection.json").read_text())
    name = selection["winner"]
    classes = json.loads((OUT/"config.json").read_text())["classes"]
    meta = pd.read_csv(OUT/"validation.csv")
    with np.load(OUT/f"{name}-predictions.npz") as archive:
        score, target, threshold = (archive[k] for k in ("score","target","threshold"))
    valid = set(meta.sha256)
    small = set()
    for row in read(Path("datasets/derived/frame_index.csv")):
        key = row["sha256"]
        if key in valid and row["detector_loss"]=="1":
            area = int(row["width"])*int(row["height"])
            if any((r-l)*(b-t)<=.01*area for l,t,r,b in json.loads(row["boxes_xyxy"])):
                small.add((key,row["class_id"]))
    finding_columns = [r["source_label"] for r in read(Path("datasets/galar/main/label_map.csv")) if r["role"]=="finding"]
    ordinary = set()
    for row in read(Path("datasets/galar/main/validation_manifest.csv")):
        findings = [row[key] for key in finding_columns]
        if all(value.strip() and float(value)==0 for value in findings):
            ordinary.add(row["sha256"])
    result = []
    for j,c in enumerate(classes):
        for slice_name, subset in [
            ("small_box",np.array([(key,c) in small for key in meta.sha256])),
            ("ordinary_galar",meta.sha256.isin(ordinary).to_numpy()),
            *[(group,meta.group.eq(group).to_numpy()) for group in meta.group.unique()],
        ]:
            mask = subset & (target[:,j]>=0)
            values = metrics(target[:,j],score[:,j],mask,meta.weight.to_numpy(),threshold[j])
            if np.isnan(threshold[j]):
                for key in ("tp","fp","fn","tn","precision","recall"):
                    values[key] = None
            result.append(dict(slice=slice_name,class_id=c,threshold=threshold[j],
                               studies=meta.group[mask].nunique(),**values))
    pd.DataFrame(result).to_csv(OUT/"slices.csv",index=False)
    rng = np.random.default_rng(42)
    galar = meta.source.eq("Galar v2").to_numpy()
    groups = sorted(set(meta.group[galar]))
    draws = rng.integers(0,len(groups),size=(2000,len(groups)))
    intervals = []
    for j,c in enumerate(classes):
        truth = target[:,j]
        positive = meta.group[galar & (truth==1)].nunique()
        negative = meta.group[galar & (truth==0)].nunique()
        row = dict(class_id=c,positive_studies=positive,negative_studies=negative)
        if min(positive,negative)<5 or np.isnan(threshold[j]):
            intervals.append(dict(row,status="insufficient support or threshold"))
            continue
        counts = []
        for group in groups:
            known = meta.group.eq(group).to_numpy() & (truth>=0)
            stats = metrics(truth,score[:,j],known,meta.weight.to_numpy(),threshold[j])
            counts.append([stats[k] for k in ("tp","fp","fn")])
        tp,fp,fn = np.array(counts)[draws].sum(axis=1).T
        for key,denominator in [("precision",tp+fp),("recall",tp+fn)]:
            defined = denominator>0
            row[key+"_replicates"] = int(defined.sum())
            if defined.any():
                row[key+"_lo"],row[key+"_hi"] = np.percentile(tp[defined]/denominator[defined],[2.5,97.5])
        intervals.append(dict(row,status="ok"))
    pd.DataFrame(intervals).to_csv(OUT/"intervals.csv",index=False)
    curves = []
    for model in selection["macro_ap"]:
        with np.load(OUT/f"{model}-predictions.npz") as archive:
            model_score = archive["score"]
        for j,c in enumerate(classes):
            known = galar & (target[:,j]>=0)
            y = target[known,j]
            if len(set(y)) != 2:
                continue
            p,r,t = precision_recall_curve(y,model_score[known,j],sample_weight=meta.weight[known])
            curves.append(pd.DataFrame(dict(model=model,class_id=c,threshold=t,precision=p[:-1],recall=r[:-1])))
    pd.concat(curves,ignore_index=True).to_csv(OUT/"pr.csv.gz",index=False)

if __name__=="__main__":
    run()
