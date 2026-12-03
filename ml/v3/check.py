"""Check catalogue and weight transfer by re-running a batch."""
from infer import load,predict,out,np,pd
import json
model,cfg=load()
m=pd.read_csv(out/"validation.csv")
v=np.load(out/"predictions.npz")
assert m.sha256.is_unique and len(m)==29595
assert np.isfinite(v["score"]).all() and v["score"].shape==(len(m),len(cfg["classes"]))
assert list(pd.read_csv(out/"thresholds.csv").class_id)==cfg["classes"]
ids=np.random.default_rng(42).choice(len(m),8,replace=False)
delta=np.abs(v["score"][ids]-predict(model,cfg,m.path.iloc[ids]))
assert delta.max()<.002,delta.max()
print("validation frames",len(m),"classes",len(cfg["classes"]),"max repeat delta",delta.max())
