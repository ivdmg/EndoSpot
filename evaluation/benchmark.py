"""Post-test descriptive benchmark on both official row lists."""
from pathlib import Path
import sys
import tempfile
import pandas as pd
import numpy as np
import torch
from sklearn.metrics import average_precision_score
sys.path.insert(0,str(Path("ml").resolve()))
import main
import train

out=Path("reports/evaluation")
assert (out/"report.md").exists()
b=pd.read_csv(main.D/"benchmark.csv")
m=pd.read_csv(main.D/"manifest.csv",keep_default_na=False)
b=b.merge(m[m.source=="Kvasir-Capsule"],on=["filename","class_id"],validate="many_to_one")
assert len(b)==47161
torch.set_num_threads(1)
with tempfile.TemporaryDirectory() as tmp:
    main.CACHE=train.CACHE=Path(tmp)
    rows=b.drop_duplicates("sha256").to_dict("records")
    main.prepare(rows)
    x,_=train.extract(rows)
    ix={r["sha256"]:i for i,r in enumerate(rows)}
    x=x[b.sha256.map(ix).to_numpy()]
    # The official unit is an author's row, including repeated dual-labelled images.
    y=torch.tensor(b.class_id.to_numpy()[:,None]==np.array(main.CLASSES)[None,:]).float()
    folds=b.official_fold_x.to_numpy()
    metrics=[]
    for f in [0,1]:
        source=torch.tensor(np.flatnonzero(folds!=f))
        test=np.flatnonzero(folds==f)
        head=train.fit(x,y,source,Path(tmp)/f"bench{f}.pt")
        s=head(x[test]).detach().sigmoid().numpy()
        for j,c in enumerate(main.CLASSES):
            t=y[test,j].numpy()
            metrics.append(dict(heldout_fold=f,class_id=c,rows=len(t),positive=int(t.sum()),
                                AP=average_precision_score(t,s[:,j]) if t.min()!=t.max() else None,
                                constant_AP=t.mean() if t.min()!=t.max() else None))
    pd.DataFrame(metrics).to_csv(out/"official-benchmark.csv",index=False)
