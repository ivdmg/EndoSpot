"""Verify OOF support, membership and thresholds independently of closed scores."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from PIL import Image
out=Path("reports/evaluation")
folder=Path("datasets/derived/splits")
dev=pd.concat([pd.read_csv(folder/f"dev{f}.csv").assign(fold=f) for f in [0,1]])
meta=dev.drop_duplicates("sha256").set_index("sha256")
oof=pd.read_csv(out/"oof.csv.gz",float_precision="round_trip",usecols=["class_id","method","fold","assignment","score","sha256","group_id"])
limits=pd.read_csv(out/"thresholds.csv",float_precision="round_trip").set_index(["class_id","method"])
assert not oof.duplicated(["class_id","method","sha256"]).any()
assert set(oof.groupby(["class_id","method"]).groups)==set(limits.index)
for (c,m),p in oof.groupby(["class_id","method"]):
    r=limits.loc[c,m]
    ordered=meta.loc[p.sha256]
    assert len(p)==len(meta) and np.array_equal(p.fold,ordered.fold) and np.array_equal(p.group_id,ordered.group_id)
    assert set(p.loc[p.assignment==1,"sha256"])==set(dev.loc[dev.class_id==c,"sha256"])
    if p.groupby("fold").assignment.min().max()!=0 or p.groupby("fold").assignment.max().min()!=1:
        assert np.isnan(r.threshold)
        continue
    pr,rec,t=precision_recall_curve(p.assignment,p.score)
    f2=5*pr[:-1]*rec[:-1]/np.maximum(4*pr[:-1]+rec[:-1],1e-30)
    k=np.lexsort((t,rec[:-1],f2))[-1]
    assert t[k]==r.threshold
    assert int(p.loc[p.score>=r.threshold,"assignment"].sum())==r.tp
print("Verified all 31 method/class combinations on",len(meta),"development SHA.")
# Two fixed directions for blood. Descriptive statistics on all receiving videos.
blood=oof[(oof.class_id=="blood_fresh") & (oof.method=="yolo")].copy()
x=[]
for k in blood.sha256:
    with Image.open(Path("models/main/dev-images")/k) as im:
        w,h=im.size
        x.append(np.asarray(im.convert("RGB").crop((round(w*.2),round(h*.2),round(w*.8),round(h*.8)))).mean((0,1)))
x=np.array(x)
stats=[]
for f in [0,1]:
    val=blood.fold.to_numpy()==f
    model=make_pipeline(StandardScaler(),LogisticRegression(C=1,class_weight="balanced",solver="lbfgs",max_iter=1000))
    model.fit(x[~val],blood.assignment[~val])
    part=blood[val].copy()
    for method,hit in [("RGB logistic 0.5",model.predict_proba(x[val])[:,1]>=.5),
                       ("yolo pooled OOF threshold",part.score>=limits.loc[("blood_fresh","yolo"),"threshold"])]:
        for g,p in part.assign(hit=hit).groupby("group_id"):
            y=p.assignment==1
            stats.append(dict(fold=f,group_id=g,method=method,positive=y.sum(),tp=(y&p.hit).sum(),fp=(~y&p.hit).sum(),fn=(y&~p.hit).sum()))
pd.DataFrame(stats).to_csv(out/"blood-development.csv",index=False)
