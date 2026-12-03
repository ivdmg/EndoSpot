"""Train and compare feature-adapted models on accepted development data."""
import json
import time
from collections import defaultdict
from subprocess import check_output

import pandas as pd
from sklearn.metrics import precision_recall_curve
from torchvision.models import resnet18

from joint import Development, metrics, masked_loss, np, torch, Path, tensor
from main import backbone, SEED

OUT = Path("reports/v2/joint")
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
EPOCHS, STEPS, BATCH = 4, 512, 8


def model_for(name, count):
    if name == "yolo":
        model = backbone()
        model.model[-1].export = True
        # Remove the classifier's evaluation softmax by exposing pooled features.
        head = model.model[-1]
        model.model[-1].forward = lambda x: head.pool(head.conv(torch.cat(x, 1) if isinstance(x, list) else x)).flatten(1)
        blocks = list(model.model)[-2:]
        linear = torch.nn.Linear(1280, count)
    else:
        model = resnet18()
        model.load_state_dict(torch.load("models/resnet18-f37072fd.pth", map_location="cpu"))
        model.fc = torch.nn.Identity()
        blocks = [model.layer4]
        linear = torch.nn.Linear(512, count)
    model.requires_grad_(False).eval()
    for block in blocks:
        block.requires_grad_(True)
    return torch.nn.Sequential(model, linear).to(DEVICE)


def normalize(x, name):
    if name == "resnet":
        x = (x - x.new_tensor([.485,.456,.406])[None,:,None,None]) / x.new_tensor([.229,.224,.225])[None,:,None,None]
    return x


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    assert int(check_output(["du","-sk","."]).split()[0])*1024+2_000_000_000 < 105_000_000_000
    data = Development()
    train, val = [[i for i,r in enumerate(data.rows) if r[4]==s] for s in ("train","validation")]
    target = np.array([[r[6].get(c,-1) for c in data.classes] for r in data.rows])
    support = []
    for source in sorted({r[1] for r in data.rows}):
        for split, indices in [("train",train),("validation",val)]:
            idx = np.array([i for i in indices if data.rows[i][1]==source], dtype=int)
            for j,c in enumerate(data.classes):
                col = target[idx,j]
                support.append(dict(source=source,split=split,class_id=c,frames=len(idx),
                    groups=len({data.rows[i][2] for i in idx}),positive=sum(col==1),negative=sum(col==0),
                    unknown=sum(col<0),positive_groups=len({data.rows[i][2] for i in idx[col==1]}),
                    negative_groups=len({data.rows[i][2] for i in idx[col==0]})))
    pd.DataFrame(support).to_csv(OUT/"support.csv",index=False)
    (OUT/"config.json").write_text(json.dumps(dict(classes=data.classes,seed=SEED,epochs=EPOCHS,
        steps=STEPS,batch=BATCH,size=224,device=DEVICE,lr=.0003,optimizer="AdamW",
        selection="Last epoch; Dresden weighted macro AP on classes with train and validation positives and validation negatives; tie YOLO",
        threshold="Weighted Dresden max min(precision,recall), then precision, then threshold"),indent=2))
    pools = defaultdict(lambda: defaultdict(list))
    normal = defaultdict(list)
    for i in train:
        group = data.rows[i][2]
        normal[group].append(i)
        for j in np.flatnonzero(target[i]==1):
            pools[j][group].append(i)
    import random
    rng = random.Random(SEED)
    schedule = []
    for step in range(EPOCHS*STEPS):
        batch = []
        for _ in range(BATCH):
            pool = normal if step%2==0 else pools[rng.choice(list(pools))]
            batch.append(rng.choice(pool[rng.choice(list(pool))]))
        schedule.append(batch)
    y = torch.from_numpy(target).to(DEVICE)
    galar = np.array([data.rows[i][1]=="Galar v2" for i in val])
    weights = np.array([data.rows[i][5] for i in val])
    columns = target[val]
    eligible = (target[train]==1).any(0)&(columns[galar]==1).any(0)&(columns[galar]==0).any(0)
    summaries = []
    ranking = {}
    for name in ("yolo","resnet"):
        torch.manual_seed(SEED)
        model = model_for(name,len(data.classes))
        opt = torch.optim.AdamW(filter(lambda p:p.requires_grad,model.parameters()),lr=.0003)
        for epoch in range(EPOCHS):
            start = time.monotonic()
            losses = []
            for indices in schedule[epoch*STEPS:(epoch+1)*STEPS]:
                x = torch.stack([tensor(data.rows[i][0]) for i in indices]).to(DEVICE)
                truth = y[indices]
                opt.zero_grad()
                loss = masked_loss(model(normalize(x,name)),truth.clamp_min(0).float(),truth>=0)
                loss.backward()
                opt.step()
                losses.append(loss.detach())
            print(name,epoch+1,float(torch.stack(losses).mean()),time.monotonic()-start,flush=True)
            torch.save(dict(state=model.state_dict(),classes=data.classes),OUT/f"{name}-{epoch+1}.pt")
        scores = []
        with torch.inference_mode():
            for start in range(0,len(val),32):
                x = torch.stack([tensor(data.rows[i][0]) for i in val[start:start+32]]).to(DEVICE)
                scores.append(model(normalize(x,name)).sigmoid().cpu().numpy())
        score = np.concatenate(scores)
        thresholds = np.full(len(data.classes),np.nan)
        for j in np.flatnonzero(eligible):
            known = galar & (columns[:,j]>=0)
            p,r,t = precision_recall_curve(columns[known,j],score[known,j],sample_weight=weights[known])
            thresholds[j] = t[np.lexsort((t,p[:-1],np.minimum(p[:-1],r[:-1])))[-1]]
        meta = pd.DataFrame([data.rows[i][0:6] for i in val],columns=["path","source","group","sha256","split","weight"])
        meta.to_csv(OUT/"validation.csv",index=False)
        np.savez_compressed(OUT/f"{name}-predictions.npz",score=score,target=columns,threshold=thresholds)
        for j,c in enumerate(data.classes):
            for source in meta.source.unique():
                subset = meta.source.eq(source).to_numpy()
                truth = columns[:,j]
                mask = subset & (truth>=0)
                t = thresholds[j]
                result = metrics(truth,score[:,j],mask,weights,t)
                raw = metrics(truth,score[:,j],mask,np.ones(len(val)),t)
                if np.isnan(t):
                    for key in ("tp","fp","fn","tn","precision","recall"):
                        result[key] = raw[key] = None
                summaries.append(dict(model=name,source=source,class_id=c,threshold=t,
                    studies=meta.group[mask].nunique(),positive_studies=meta.group[subset&(truth==1)].nunique(),
                    negative_studies=meta.group[subset&(truth==0)].nunique(),
                    reason="" if not np.isnan(t) else "missing Dresden calibration support",
                    **result,**{f"raw_{k}":raw[k] for k in ("tp","fp","fn","tn")}))
        ranking[name] = float(np.mean([r["ap"] for r in summaries if r["model"]==name and r["source"]=="Galar v2" and r["class_id"] in np.array(data.classes)[eligible]]))
        pd.DataFrame(summaries).to_csv(OUT/"metrics.csv",index=False)
    (OUT/"selection.json").write_text(json.dumps(dict(winner=max(ranking,key=ranking.get),macro_ap=ranking,
        eligible=list(np.array(data.classes)[eligible])),indent=2))


if __name__ == "__main__":
    run()
