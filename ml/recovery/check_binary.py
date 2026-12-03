"""Verify paired predictions and produce per-study error counts."""
from pathlib import Path

import numpy as np
import pandas as pd

out=Path("reports/recovery/binary")
table=pd.read_csv(out/"predictions.csv.gz")
roles=pd.read_csv(out.parent/"binary-roles.csv")
assert not table.duplicated(["class_id","model","sha256"]).any()
study_roles=roles.groupby("study_id").role.nunique()
assert study_roles.max()==1 and roles.study_id.between(1,60).all()
assert np.isfinite(table.score).all()
assert (table.score.ge(table.threshold)==table.decision).all()
for label, frame in table.groupby("class_id"):
    held=roles[(roles.role=="check") & roles[label].isin([0,1])].set_index("sha256")
    for _, predictions in frame.groupby("model"):
        assert set(predictions.sha256)==set(held.index)
        expected=held.loc[predictions.sha256]
        assert np.array_equal(predictions.target,expected[label])
        assert np.array_equal(predictions.study_id,expected.study_id)
        assert np.allclose(predictions.evaluation_weight,expected.evaluation_weight)
    splits=[]
    for variant in ("galar224","galar320","joint224"):
        draws=pd.read_csv(out/f"{label}-{variant}-draws.csv")
        galar=draws[draws.source=="Galar"]
        assert len(galar)==4096
        assert set(galar.sha256)<=set(roles.loc[roles.role=="train","sha256"])
        assert galar.groupby("step").target.sum().eq(4).all()
        splits.append(list(galar.sha256))
    assert splits[0]==splits[1]==splits[2]
records=[]
for (label,model,study),g in table.groupby(["class_id","model","study_id"]):
    positive=g.target.eq(1)
    hit=g.decision
    counts=[]
    for mask in (positive&hit,~positive&hit,positive&~hit,~positive&~hit):
        counts.extend((int(mask.sum()),g.loc[mask,"evaluation_weight"].sum()))
    records.append([label,model,study,*counts])
pd.DataFrame(records,columns="class_id model study_id TP weighted_TP FP weighted_FP FN weighted_FN TN weighted_TN".split()).to_csv(out/"by-study.csv",index=False)
print("Paired targets, weights, role isolation, equal Galar draws and decisions verified")
