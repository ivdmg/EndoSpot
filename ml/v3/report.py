from quality import *
from PIL import Image,ImageDraw
import csv
cfg=json.loads((OUT/"config.json").read_text())
score=np.load(OUT/"predictions.npz")["score"]
truth=Y[V]; weights=W[V]
meta=pd.DataFrame([D.rows[i][:6] for i in V],columns=["path","source","group","sha256","split","weight"])
meta.to_csv(OUT/"validation.csv",index=False)
thresholds=[]; metrics=[]; examples=[]
def aligned_joint():
    root=Path("reports/v2/joint")
    classes=pd.Index(json.loads((root/"config.json").read_text())["classes"])
    sha=pd.Index(pd.read_csv(root/"validation.csv").sha256)
    new_sha=pd.Index(meta.sha256)
    new_classes=pd.Index(D.classes)
    for reference,current in [(sha,new_sha),(classes,new_classes)]:
        if not reference.is_unique or not current.is_unique or set(reference)!=set(current):
            raise ValueError("Joint and v3 prediction keys differ")
    row,col=sha.get_indexer(new_sha),classes.get_indexer(new_classes)
    with np.load(root/"yolo-predictions.npz") as predictions:
        if not np.array_equal(predictions["target"][np.ix_(row,col)],truth):
            raise ValueError("Joint and v3 known labels differ")
        return predictions["score"][np.ix_(row,col)]


old=aligned_joint()
boxes={}
for r in csv.DictReader(open("datasets/derived/frame_index.csv")):
    if r["detector_loss"]=="1":
        boxes[r["sha256"],r["class_id"]]=json.loads(r["boxes_xyxy"])
for j,c in enumerate(D.classes):
    known=(truth[:,j]>=0)&S[V]
    y=truth[known,j]; s=score[known,j]; w=weights[known]
    t=np.nan
    if len(set(y))==2 and (Y[T,j]==1).any():
        p,r,ts=precision_recall_curve(y,s,sample_weight=w)
        t=ts[np.lexsort((ts,p[:-1],np.minimum(p[:-1],r[:-1])))[-1]]
    thresholds.append(t)
    for source in meta.source.unique():
        mask=meta.source.eq(source).to_numpy()&(truth[:,j]>=0)
        y=truth[mask,j];s=score[mask,j];w=weights[mask]
        row=dict(class_id=c,source=source,known=len(y),positive=int(y.sum()),studies=meta.group[mask].nunique(),positive_studies=meta.group[mask&(truth[:,j]==1)].nunique(),threshold=t)
        if len(set(y))==2:
            row.update(AP=average_precision_score(y,s,sample_weight=w),joint_AP=average_precision_score(y,old[mask,j],sample_weight=w),constant_AP=np.average(y,weights=w))
        if np.isfinite(t) and len(y):
            hit=s>=t; uncertain=(s>=t/2)&~hit
            for key,b in dict(tp=hit&(y==1),fp=hit&(y==0),fn=~hit&(y==1),tn=~hit&(y==0),uncertain=uncertain).items():
                row[key]=int(b.sum());row["w_"+key]=w[b].sum()
            row.update(precision=row["w_tp"]/w[hit].sum() if hit.any() and (y==0).any() else np.nan,
                       recall=row["w_tp"]/w[y==1].sum() if y.any() else np.nan,coverage=1-w[uncertain].sum()/w.sum())
            for kind,event in [("FP",hit&(y==0)),("FN",~hit&(y==1))]:
                if event.any():
                    k=random.Random(SEED+j).choice(list(np.flatnonzero(mask)[event]))
                    examples.append(dict(class_id=c,kind=kind,**meta.iloc[k].to_dict(),score=float(score[k,j]),threshold=t,boxes=boxes.get((meta.sha256[k],c),[]),author=D.rows[V[k]][6]))
        metrics.append(row)
pd.DataFrame(metrics).to_csv(OUT/"metrics.csv",index=False)
pd.DataFrame(dict(class_id=D.classes,threshold=thresholds)).to_csv(OUT/"thresholds.csv",index=False)
(OUT/"errors.json").write_text(json.dumps(examples,default=str,indent=2))
gallery=Image.new("RGB",(4*224,((len(examples)+3)//4)*248))
draw=ImageDraw.Draw(gallery)
for i,r in enumerate(examples):
    im=Image.open(r["path"]).convert("RGB")
    for b in r["boxes"]: ImageDraw.Draw(im).rectangle(b,outline="yellow",width=2)
    x,y=i%4*224,i//4*248;gallery.paste(im.resize((224,224)),(x,y))
    draw.text((x,y+224),r["class_id"]+" "+r["kind"],fill="white")
gallery.save(OUT/"errors.jpg")
