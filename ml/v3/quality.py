"""Development training and diagnostic entry points, run from project root."""
import json
import random
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"v2"))
from run_joint import Development, model_for, normalize, masked_loss, DEVICE, np, pd, torch, tensor, SEED
from sklearn.metrics import average_precision_score, precision_recall_curve
from collections import defaultdict
from copy import deepcopy

OUT=Path("reports/v3")
D=Development()
Y=np.array([[r[6].get(c,-1) for c in D.classes] for r in D.rows])
S=np.array([r[1]=="Galar v2" for r in D.rows])
T=np.array([r[4]=="train" for r in D.rows])
V=np.flatnonzero(~T)
F=[D.classes.index(c) for c in pd.read_csv("datasets/galar/main/label_map.csv").query("role=='finding'").target_id]
W=np.array([r[5] for r in D.rows])
def inputs(ids,size,name):
    return normalize(torch.stack([tensor(D.rows[i][0],size) for i in ids]).to(DEVICE),name)
def labels(ids):
    return torch.tensor(Y[ids],device=DEVICE)
def diagnostics():
    ids=list(dict.fromkeys(np.flatnonzero(T&(Y[:,j]==1))[0] for j in range(Y.shape[1]) if (T&(Y[:,j]==1)).any()))
    x=inputs(ids,224,"yolo")
    y=labels(ids)
    torch.manual_seed(SEED)
    m=model_for("yolo",len(D.classes)).eval()
    with torch.no_grad():
        z=m(x)
        other=deepcopy(m).train()(x)
    report=dict(ids=list(map(int,ids)),classes=[D.classes[j] for j in np.flatnonzero((Y[ids]==1).any(0))],range=[float(x.min()),float(x.max())],eval_logits=[float(z.min()),float(z.max())],train_eval_mean_difference=float((other-z).abs().mean()))
    opt=torch.optim.AdamW(m.parameters(),lr=.001)
    for step in range(300):
        z=m(x); z.retain_grad()
        loss=masked_loss(z,y.float(),y>=0)
        opt.zero_grad(); loss.backward()
        if step==0:
            report["gradient_norms"]={n:float(p.grad.norm()) for n,p in m.named_parameters() if p.grad is not None}
            assert (z.grad[y<0]==0).all()
            for src,mask in [("Kvasir",~S[ids]),("Galar",S[ids])]:
                rows=torch.tensor(mask,device=DEVICE)
                report[src]=dict(frames=int(mask.sum()),zeros=int((y[rows]==0).sum()),ones=int((y[rows]==1).sum()),logit_gradient_l1=float(z.grad[rows].abs().sum()))
        opt.step()
        errors=int((((z>0)!=y.bool())&(y>=0)).sum())
        if errors==0 and loss.item()<.012: break
    report.update(steps=step+1,loss=loss.item(),errors=errors)
    (OUT/"diagnostics.json").write_text(json.dumps(report,indent=2))
    assert errors==0 and loss.item()<.02

def sample(ids,rng):
    pools=defaultdict(lambda:defaultdict(list))
    for i in ids:
        for j in np.flatnonzero(Y[i]==1):
            pools[j][D.rows[i][2]].append(i)
    def batch(step):
        if step%2==0: return rng.choices(list(ids),k=8)
        return [rng.choice(rng.choice(list(pools[rng.choice(list(pools))].values()))) for _ in range(8)]
    return batch

def predict(m,name,ids,size):
    with torch.no_grad():
        return np.concatenate([m(inputs(ids[k:k+16],size,name)).sigmoid().cpu().numpy() for k in range(0,len(ids),16)])

def experiment(name,joint,size,epochs,steps,tag):
    rng=random.Random(SEED);torch.manual_seed(SEED)
    ids=np.flatnonzero(T & (S|joint))
    batch=sample(ids,rng)
    val=np.array(sorted(random.Random(SEED).sample(list(np.flatnonzero(~T&S)),2200)))
    m=model_for(name,len(D.classes)).eval()
    opt=torch.optim.AdamW(m.parameters(),lr=.0003)
    best=-1; hist=[]; batches=[]
    for e in range(epochs):
        if e==1: m.requires_grad_(True)
        opt.param_groups[0]['lr']=.0003 if e==0 else .0001*(.85**(e-1))
        accum=np.zeros(Y.shape[1]); counts=accum.copy()
        for k in range(steps):
            ix=batch(k); x=inputs(ix,size,name); y=labels(ix)
            if rng.random()<.5: x=x.flip([-1])
            z=m(x); loss=masked_loss(z,y.float(),y>=0)
            opt.zero_grad();loss.backward();opt.step()
            with torch.no_grad():
                element=torch.nn.functional.binary_cross_entropy_with_logits(z,y.clamp_min(0).float(),reduction="none")
                accum+=(element*(y>=0)).sum(0).cpu().numpy();counts+=(y>=0).sum(0).cpu().numpy()
            batches.append([e,k,int(S[ix].sum()),int((Y[ix]==0).sum()),int((Y[ix]==1).sum()),*ix])
        scores=predict(m,name,val,size)
        aps=[]
        for j,c in enumerate(D.classes):
            known=Y[val,j]>=0; truth=Y[val[known],j]
            ap=average_precision_score(truth,scores[known,j],sample_weight=W[val[known]]) if len(set(truth))==2 else np.nan
            hist.append([e+1,c,accum[j]/max(1,counts[j]),counts[j],ap])
            if j in F and np.isfinite(ap): aps.append(ap)
        merit=np.mean(aps)
        print(tag,e+1,merit,flush=True)
        if merit>best:
            best=merit; best_epoch=e
            torch.save(m.state_dict(),OUT/(tag+".pt"))
        if e-best_epoch>=3: break
    pd.DataFrame(hist,columns=["epoch","class_id","train_BCE","known_pairs","validation_AP"]).to_csv(OUT/(tag+"-curve.csv"),index=False)
    np.savetxt(OUT/(tag+"-batches.csv"),batches,fmt="%d",delimiter=",")
    return float(best)
if __name__=="__main__":
    diagnostics()
