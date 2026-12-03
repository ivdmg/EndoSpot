"""Independent development-only metrics, annotation joins and exposure audit."""
import csv
import json
import random
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("reports/recovery")
V2 = Path("reports/v2/joint")
V3 = Path("reports/v3")
G = Path("datasets/galar/main")


def read(path, **kwargs):
    return pd.read_csv(path, float_precision="round_trip", **kwargs)


classes = read("datasets/derived/classes.csv").class_id.tolist()
mapping = read(G/"label_map.csv").dropna(subset=["source_label"])
classes = list(dict.fromkeys(classes + mapping.target_id.tolist()))
pathology = mapping[mapping.role == "finding"]
findings = set(read(G/"label_map.csv").query("role=='finding'").target_id)
assert len(classes) == 33
man = read(G/"manifest.csv")
assert man.study_id.between(1, 60).all()
assert man.member.eq(man.study_id.astype(str)+"/frame_"+man.frame.map("{:06d}".format)+".PNG").all()
assert not man.duplicated(["study_id", "frame"]).any()
author = read(G/"author_splits.csv")
for role in ("train", "validation"):
    member = "splits_publication/section/split_0/" + ("train" if role=="train" else "val") + ".csv"
    ids = set(map(int, author.loc[author.member==member,"study_ids"].item().split()))
    assert ids == set(man.loc[man.split==role,"study_id"])
with zipfile.ZipFile("datasets/galar/labels.zip") as archive:
    for sid, part in man.groupby("study_id"):
        with archive.open(f"{sid}.csv") as stream:
            original = read(stream)
        assert original.frame.is_unique and original.frame.is_monotonic_increasing
        for name in mapping.source_label:
            expected = original.set_index("frame")[name].reindex(part.frame).to_numpy() if name in original else np.full(len(part), np.nan)
            np.testing.assert_array_equal(part[name], expected)
        if part.split.iloc[0] == "validation":
            names = pathology.source_label.tolist()
            assert original[names].notna().all().all()
            bits = original[names].to_numpy(dtype=int) @ (1 << np.arange(len(names)))
            time = original.frame // max(1, (original.frame.max()+1)//32)
            rng = np.random.default_rng(20261127+sid)
            weights = {}
            for (_, pattern), cell in original.groupby([time, bits], sort=True):
                quota = min(len(cell), 16 if pattern else 24)
                for index in rng.choice(cell.index, quota, replace=False):
                    weights[original.frame[index]] = len(cell)/quota
            assert set(weights) == set(part.frame)
            np.testing.assert_allclose(part.evaluation_weight, part.frame.map(weights), rtol=1e-13)
            np.testing.assert_allclose(part.evaluation_weight.sum(), len(original))
print("All Galar development rows match author CSV; reproduced exact validation sample and N/n.")

rows = []
for f in (0, 1):
    split = "validation" if f == 0 else "train"
    data = read(f"datasets/derived/splits/dev{f}.csv")
    for sha, part in data.groupby("sha256", sort=False):
        first = part.iloc[0]
        assert part.group_id.nunique() == 1 and part.source.nunique() == 1
        rows.append((f"models/main/dev-images/{sha}", first.source, first.group_id, sha, split, 1.,
                     dict.fromkeys(part.class_id, 1)))
for r in man.to_dict("records"):
    labels = {c:int(r[s]) for s,c in zip(mapping.source_label,mapping.target_id) if pd.notna(r[s])}
    rows.append((r["path"],r["source"],r["group_id"],r["sha256"],r["split"],
                 r["evaluation_weight"] if r["split"]=="validation" else 1.,labels))
meta = pd.DataFrame([r[:6] for r in rows], columns=["path","source","group","sha256","split","weight"])
assert meta.sha256.is_unique and meta.groupby("group").split.nunique().max()==1
y = np.array([[r[6].get(c,-1) for c in classes] for r in rows])
train = np.flatnonzero(meta.split=="train")
val = np.flatnonzero(meta.split=="validation")
for folder in (V2,V3):
    assert json.loads((folder/"config.json").read_text())["classes"]==classes
    pd.testing.assert_frame_equal(meta.iloc[val].reset_index(drop=True),read(folder/"validation.csv"))
galar = meta.source.to_numpy()=="Galar v2"
normal = galar & (y[:,[classes.index(c) for c in pathology.target_id]]==0).all(1)
w = meta.weight.to_numpy()
print("Galar validation ordinary:",normal[val].sum(),"/",galar[val].sum(),
      "weighted",w[val][normal[val]].sum(),"/",w[val][galar[val]].sum())


def pr_curve(s, t, weight):
    order = np.argsort(-s, kind="stable")
    s,t,weight = s[order],t[order],weight[order]
    end = np.r_[np.flatnonzero(s[:-1]!=s[1:]),len(s)-1]
    tp = np.cumsum(weight*t)[end]
    fp = np.cumsum(weight*(1-t))[end]
    pp = tp/(tp+fp)
    rr = tp/tp[-1]
    return s[end], pp, rr, np.sum(np.diff(np.r_[0,rr])*pp)


def counts(y,s,w,cut):
    p = s>=cut
    return [float(w[m].sum()) for m in (p&(y==1),p&(y==0),~p&(y==1),~p&(y==0))]


def ratio(a,b):
    return a/b if b else np.nan


slice_indices = np.array(sorted(random.Random(20261126).sample(list(np.flatnonzero(galar[val])),2200)))
pr_saved = read(V2/"pr.csv.gz").groupby(["model","class_id"])
curve_summary = []
summary = []
calibration = []
examples = []
import gzip
with gzip.open(OUT/"pr.csv.gz","wt") as stream:
    writer = csv.writer(stream)
    writer.writerow(["model","class_id","weighting","threshold","precision","recall"])
    for name, folder, filename in (("v2_yolo",V2,"yolo-predictions.npz"),("v2_resnet",V2,"resnet-predictions.npz"),("v3",V3,"predictions.npz")):
        package=np.load(folder/filename)
        all_saved=read(folder/"metrics.csv")
        saved=all_saved.query("source=='Galar v2'")
        if name.startswith("v2"):
            saved=saved[saved.model==name[3:]]
            limits=package["threshold"]
            if name=="v2_yolo":
                cuts=read(folder/"thresholds.csv")
                assert cuts.class_id.tolist()==classes
                np.testing.assert_allclose(cuts.threshold,limits)
        else:
            cuts=read(folder/"thresholds.csv")
            assert cuts.class_id.tolist()==classes
            limits=cuts.threshold.to_numpy()
        saved=saved.set_index("class_id")
        np.testing.assert_array_equal(package["target"],y[val])
        score=package["score"]
        assert score.shape==y[val].shape and np.isfinite(score).all() and ((score>=0)&(score<=1)).all()
        for j,c in enumerate(classes):
            known=galar[val]&(y[val,j]>=0)
            a=y[val,j][known]
            s=score[:,j][known]
            weights=w[val][known]
            ordinary=normal[val][known]
            cut=limits[j]
            row=dict(model=name,class_id=c,finding=c in findings,known=len(a),positive=int(a.sum()),
                     positive_groups=meta.group.iloc[val[known&(y[val,j]==1)]].nunique(),threshold=cut)
            for source in ("Kvasir-Capsule", "CapsuleVision-AIIMS"):
                source_mask=(meta.source.to_numpy()[val]==source)&(y[val,j]>=0)
                other=all_saved[(all_saved.source==source)&(all_saved.class_id==c)]
                if name.startswith("v2"):
                    other=other[other.model==name[3:]]
                other=other.iloc[0]
                assert other.known==source_mask.sum() and other.positive==source_mask.sum()
                if source_mask.any() and np.isfinite(cut):
                    source_y=y[val,j][source_mask]
                    numerators=counts(source_y,score[:,j][source_mask],w[val][source_mask],cut)
                    np.testing.assert_allclose(numerators,other[["tp","fp","fn","tn"]].to_numpy(float))
                    np.testing.assert_allclose(other.recall,numerators[0]/source_mask.sum())
                assert pd.isna(other["AP" if name=="v3" else "ap"])
            assert saved.at[c,"known"]==len(a) and saved.at[c,"positive"]==a.sum()
            if len(a):
                row.update(raw_prevalence=a.mean(),weighted_prevalence=np.average(a,weights=weights),
                           weighted_mean_score=np.average(s,weights=weights))
            if len(np.unique(a))==2:
                for tag, weight in (("raw",np.ones(len(a))),("weighted",weights)):
                    ts,p,r,ap=pr_curve(s,a,weight)
                    writer.writerows(zip([name]*len(ts),[c]*len(ts),[tag]*len(ts),ts,p,r))
                    row[tag+"_AP"]=ap
                    _,_,_,base=pr_curve(np.zeros(len(a)),a,weight)
                    np.testing.assert_allclose(base,row[tag+"_prevalence"])
                    if tag=="weighted":
                        if name.startswith("v2"):
                            frozen=pr_saved.get_group((name[3:],c))
                            np.testing.assert_allclose(frozen.threshold,ts[::-1],rtol=1e-7)
                            np.testing.assert_allclose(frozen.precision,p[::-1],rtol=1e-12)
                            np.testing.assert_allclose(frozen.recall,r[::-1],rtol=1e-12)
                        np.testing.assert_allclose(ap,saved.at[c,"AP" if name=="v3" else "ap"],rtol=1e-12)
                        best=np.lexsort((ts,p,np.minimum(p,r)))[-1]
                        if (y[train,j]==1).any():
                            np.testing.assert_allclose(cut,ts[best],rtol=1e-7)
                        else:
                            assert np.isnan(cut)
                if name=="v3":
                    np.testing.assert_allclose(row["weighted_prevalence"],saved.at[c,"constant_AP"])
                bin_id=np.minimum((s*10).astype(int),9)
                for k in np.unique(bin_id):
                    b=bin_id==k
                    calibration.append(dict(model=name,class_id=c,bin=k,frames=b.sum(),weight=weights[b].sum(),
                                            mean_score=np.average(s[b],weights=weights[b]),
                                            frequency=np.average(a[b],weights=weights[b])))
            if np.isfinite(cut) and len(a):
                for tag, weight in (("raw",np.ones(len(a))),("weighted",weights)):
                    tp,fp,fn,tn=counts(a,s,weight,cut)
                    row.update({f"{tag}_{key}":value for key,value in zip(("tp","fp","fn","tn"),(tp,fp,fn,tn))})
                    row[tag+"_precision"]=ratio(tp,tp+fp)
                    row[tag+"_recall"]=ratio(tp,tp+fn)
                    for key,value in zip(("tp","fp","fn","tn"),(tp,fp,fn,tn)):
                        prefix=("w_" if tag=="weighted" else "") if name=="v3" else ("" if tag=="weighted" else "raw_")
                        np.testing.assert_allclose(value,saved.at[c,prefix+key])
                hit=s>=cut
                row["ordinary_weighted_fp"]=weights[ordinary&hit&(a==0)].sum()
                tp,fp,fn,tn=counts(a[~ordinary],s[~ordinary],weights[~ordinary],cut)
                row["weighted_precision_without_ordinary"]=ratio(tp,tp+fp)
                if c in findings:
                    for kind, flags in (("FP",hit&(a==0)),("FN",~hit&(a==1))):
                        ids=np.flatnonzero(flags)
                        if len(ids):
                            k=np.random.default_rng(703+j).choice(ids)
                            ix=val[np.flatnonzero(known)[k]]
                            examples.append(dict(model=name,class_id=c,kind=kind,path=meta.path[ix],group=meta.group[ix],
                                                 score=float(s[k]),threshold=cut,weight=weights[k],
                                                 labels=json.dumps(rows[ix][6],sort_keys=True)))
            subset=slice_indices[y[val[slice_indices],j]>=0]
            subtruth=y[val[subset],j]
            if c in findings and len(np.unique(subtruth))==2:
                _,_,_,subap=pr_curve(score[subset,j],subtruth,w[val[subset]])
                curve_summary.append(dict(model=name,class_id=c,selection_slice_AP=subap))
            summary.append(row)
slice_ap=pd.DataFrame(curve_summary)
slice_ap.to_csv(OUT/"selection-slice.csv",index=False)
print("Selection slice",slice_ap.groupby("model").selection_slice_AP.agg(["count","mean"]))
metrics=pd.DataFrame(summary)
metrics.to_csv(OUT/"development-metrics.csv",index=False)
pd.DataFrame(calibration).to_csv(OUT/"calibration.csv",index=False)
pd.DataFrame(examples).to_csv(OUT/"sample-errors.csv",index=False)
print(metrics.query("finding").groupby("model")[["raw_AP","weighted_AP","raw_prevalence","weighted_prevalence"]].mean().to_string())

# v2 had no logged batches. Recover schedule from the frozen code, row order and seed.
cfg=json.loads((V2/"config.json").read_text())
normal_pool=defaultdict(list)
positive_pool=defaultdict(lambda:defaultdict(list))
for i in train:
    group=meta.group[i]
    normal_pool[group].append(i)
    for j in np.flatnonzero(y[i]==1):
        positive_pool[j][group].append(i)
rng=random.Random(cfg["seed"])
schedule=[]
for step in range(cfg["epochs"]*cfg["steps"]):
    batch=[]
    for _ in range(cfg["batch"]):
        pool=normal_pool if step%2==0 else positive_pool[rng.choice(list(positive_pool))]
        batch.append(rng.choice(pool[rng.choice(list(pool))]))
    schedule.append(batch)
schedules={"v2_reconstructed":np.array(schedule)}
for path in sorted(V3.glob("*-batches.csv")):
    batch=np.loadtxt(path,delimiter=",",dtype=int)
    indices=batch[:,5:]
    assert indices.shape[1]==8
    np.testing.assert_array_equal(galar[indices].sum(axis=1),batch[:,2])
    np.testing.assert_array_equal((y[indices]==0).sum(axis=(1,2)),batch[:,3])
    np.testing.assert_array_equal((y[indices]==1).sum(axis=(1,2)),batch[:,4])
    schedules[path.name.removesuffix("-batches.csv")]=indices
exposure=[]
for name, schedule in schedules.items():
    assert np.isin(schedule,train).all()
    best_epoch=None
    if name!="v2_reconstructed":
        curve=read(V3/f"{name}-curve.csv")
        best_epoch=int(curve[curve.class_id.isin(findings)].groupby("epoch").validation_AP.mean().idxmax())
        steps=192 if name=="best" else 64
    windows={"all":schedule}
    if best_epoch:
        windows["checkpoint"]=schedule[:best_epoch*steps]
    for window,batches in windows.items():
        for source in meta.source.unique():
            pool=train[meta.source.iloc[train].eq(source)]
            idx=batches.ravel()
            idx=idx[meta.source.iloc[idx].eq(source)]
            unique=np.unique(idx)
            for j,c in enumerate(classes):
                exposure.append(dict(run=name,window=window,source=source,class_id=c,
                    pool=len(pool),draws=len(idx),unique=len(unique),group_count=meta.group.iloc[unique].nunique(),
                    pool_positive=(y[pool,j]==1).sum(),positive_draws=(y[idx,j]==1).sum(),
                    unique_positive=(y[unique,j]==1).sum(),positive_groups=meta.group.iloc[unique[y[unique,j]==1]].nunique(),
                    negative_draws=(y[idx,j]==0).sum(),unknown_draws=(y[idx,j]<0).sum()))
ordinary_seen=[]
for name,batches in schedules.items():
    for epoch, part in enumerate(np.array_split(batches,len(batches)//(512 if name=="v2_reconstructed" else 192 if name=="best" else 64))):
        ids=part.ravel()
        ordinary_seen.append(dict(run=name,epoch=epoch+1,galar_draws=galar[ids].sum(),
                                  ordinary_draws=normal[ids].sum(),ordinary_unique=normal[np.unique(ids)].sum()))
pd.DataFrame(ordinary_seen).to_csv(OUT/"ordinary-train.csv",index=False)
e=pd.DataFrame(exposure)
e.to_csv(OUT/"training-exposure.csv",index=False)
print(e.query("class_id=='ulcer' and run in ['best','v2_reconstructed']").to_string(index=False))

# Assemble the seeded v3 errors alongside their categorical author targets in CSV.
from PIL import Image, ImageDraw, ImageOps
gallery = [row for row in examples if row["model"]=="v3"]
cell_width,cell_height=196,215
canvas=Image.new("RGB",(4*cell_width,((len(gallery)+3)//4)*cell_height), "#222222")
draw=ImageDraw.Draw(canvas)
for i,row in enumerate(gallery):
    x,y0=(i%4)*cell_width,(i//4)*cell_height
    with Image.open(row["path"]) as im:
        card=ImageOps.contain(im.convert("RGB"),(188,186))
        canvas.paste(card,(x,y0))
    draw.text((x,y0+188),f"{row['class_id']} {row['kind']}",fill="white")
    draw.text((x,y0+201),f"{row['group']} score {row['score']:.4f}",fill="white")
canvas.save(OUT/"sample-errors.jpg")
