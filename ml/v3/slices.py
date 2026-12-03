"""Inspect size, temporal transitions and source gradients on development."""
from quality import *
import csv
cfg=json.loads((OUT/"config.json").read_text())
small=defaultdict(set)
for r in csv.DictReader(open('datasets/derived/frame_index.csv')):
    if r['detector_loss']=='1' and any((x2-x1)*(y2-y1)<=.01*int(r['width'])*int(r['height']) for x1,y1,x2,y2 in json.loads(r['boxes_xyxy'])):
        small[r['sha256']].add(r['class_id'])
ids=[i for i in V if D.rows[i][3] in small]
rows=[]
for size in (224,320):
    m=model_for("yolo",len(D.classes)).eval()
    m.load_state_dict(torch.load(OUT/f"pilot-yolo-1-{size}.pt",map_location="cpu"))
    score=predict(m,"yolo",ids,size)
    for k,i in enumerate(ids):
        for c in small[D.rows[i][3]]:
            j=D.classes.index(c)
            rows.append(dict(size=size,sha256=D.rows[i][3],group=D.rows[i][2],class_id=c,score=score[k,j],top1=score[k].argmax()==j))
pd.DataFrame(rows).to_csv(OUT/"small.csv",index=False)
# Temporal transitions between consecutive sampled frames. Distance makes gaps explicit.
g=pd.read_csv("datasets/galar/main/validation_manifest.csv").sort_values(["study_id","frame"])
mapping=pd.read_csv("datasets/galar/main/label_map.csv").query("role=='finding'")
meta=pd.read_csv(OUT/"validation.csv")
lookup={k:i for i,k in enumerate(meta.sha256)}
s=np.load(OUT/"predictions.npz")["score"]
t=pd.read_csv(OUT/"thresholds.csv").threshold
rows=[]
for r in mapping.itertuples():
    j=D.classes.index(r.target_id)
    prev=g.groupby("study_id")[r.source_label].shift()
    gap=g.frame-g.groupby("study_id").frame.shift()
    changed=g[prev.notna()&g[r.source_label].notna()&(prev!=g[r.source_label])]
    for k,row in changed.iterrows():
        i=lookup[row.sha256]
        rows.append(dict(class_id=r.target_id,group=row.group_id,frame=row.frame,sha256=row.sha256,gap=int(gap[k]),truth=row[r.source_label],score=s[i,j],threshold=t[j]))
pd.DataFrame(rows).to_csv(OUT/"transitions.csv",index=False)
