"""Run the frozen binary development experiment."""
import json
import random
import sys
from subprocess import check_output
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"v2"))
from run_joint import model_for, tensor, torch, DEVICE, np, pd
from sklearn.metrics import average_precision_score, precision_recall_curve
from design import OUT as ROOT, TARGETS, checkpoint_exposure

OUT=ROOT/"binary"
SEED=20261128
EPOCHS, STEPS = 4,128


def batches(train, auxiliary, seed):
    rng=random.Random(seed)
    pos=train[train.target==1].groupby("study_id")
    episodes=[list(group.groupby("episode_id").groups.values()) for _,group in pos]
    negatives=[list(g.groupby("study_id").groups.values())
               for _,g in train[train.target==0].groupby("ordinary")]
    assert len(negatives)==2
    extra=random.Random(seed)
    for step in range(EPOCHS*STEPS):
        selected=[rng.choice(rng.choice(rng.choice(episodes)).tolist()) for _ in range(4)]
        for pool in negatives:
            selected.extend(rng.choice(rng.choice(pool).tolist()) for _ in range(2))
        yield selected,extra.choices(list(auxiliary.index),k=2)


def predict(model, data, size):
    with torch.inference_mode():
        return np.concatenate([model(torch.stack([tensor(path,size) for path in batch]).to(DEVICE))
                               .sigmoid().cpu().numpy().ravel()
                               for batch in np.array_split(data.path.to_numpy(),max(1,(len(data)+31)//32))])


def threshold(data,score):
    p,r,t=precision_recall_curve(data.target,score,sample_weight=data.evaluation_weight)
    return float(t[np.lexsort((t,p[:-1],np.minimum(p[:-1],r[:-1])))[-1]])


def run():
    assert int(check_output(["du","-sk","."]).split()[0])*1024+1e9<115e9
    roles=pd.read_csv(ROOT/"binary-roles.csv")
    original=pd.read_csv("datasets/galar/main/manifest.csv")
    mapping=pd.read_csv("datasets/galar/main/label_map.csv")
    findings=mapping.loc[mapping.role=="finding","source_label"]
    original["ordinary"]=original[findings].eq(0).all(axis=1)
    data=roles.merge(original[["sha256","path","ordinary"]],on="sha256",validate="one_to_one")
    data["source"]="Galar"
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from main import records,CACHE
    old_meta=pd.read_csv("reports/v3/validation.csv").set_index("sha256",verify_integrity=True)
    old_scores=np.load("reports/v3/predictions.npz")
    old_classes=json.loads(Path("reports/v3/config.json").read_text())["classes"]
    reports=[]; curves=[]; predictions=[]; pr=[]; exposure=[]
    selected_models={}
    for label in TARGETS:
        subset=data[data[label].isin([0,1])].copy()
        subset["target"]=subset[label].astype(int)
        train=subset[subset.role=="train"].copy()
        train["step"]=0
        train=checkpoint_exposure(train,0,label)
        assert train.loc[train.target==1,"episode_id"].notna().all()
        aux=pd.DataFrame([dict(sha256=r["sha256"],path=str(CACHE/r["sha256"]),source="Kvasir",
                               study_id=r["group_id"],target=1) for r in records()
                          if r["fold"]==1 and r["source"]=="Kvasir-Capsule" and label in r["labels"]])
        aux.index=np.arange(len(data),len(data)+len(aux))
        lookup=pd.concat([train,aux])
        cal=subset[subset.role=="calibration"]
        check=subset[subset.role=="check"]
        scores={}
        for name,size,joint in [("galar224",224,False),("galar320",320,False),("joint224",224,True)]:
            tag=f"{label}-{name}"
            torch.manual_seed(SEED)
            model=model_for("yolo",1).eval()
            opt=torch.optim.AdamW(model.parameters(),lr=.0003)
            best=-1
            draws=[]
            start=0
            for step,(base,extra) in enumerate(batches(train,aux,SEED),1):
                if step==STEPS+1:
                    model.requires_grad_(True)
                    opt.param_groups[0]["lr"]=.0001
                ids=base+extra if joint else base
                batch=lookup.loc[ids]
                x=torch.stack([tensor(path,size) for path in batch.path]).to(DEVICE)
                if step%2==0:
                    x=x.flip([-1])
                y=torch.tensor(batch.target.to_numpy(),dtype=torch.float32,device=DEVICE)
                loss=torch.nn.functional.binary_cross_entropy_with_logits(model(x).ravel(),y,reduction="none")
                objective=loss[:8].mean()+(.25*loss[8:].mean() if joint else 0)
                opt.zero_grad()
                objective.backward()
                opt.step()
                draws.extend((step,slot,index) for slot,index in enumerate(ids))
                if step%STEPS==0:
                    frame=predict(model,cal,size)
                    ap=average_precision_score(cal.target,frame,sample_weight=cal.evaluation_weight)
                    curves.append([label,name,step//STEPS,ap,average_precision_score(cal.target,frame),float(objective.detach())])
                    print(tag,step//STEPS,ap,flush=True)
                    if ap>best:
                        best,start=ap,step
                        torch.save(model.state_dict(),OUT/f"{tag}.pt")
            model.load_state_dict(torch.load(OUT/f"{tag}.pt",map_location="cpu"))
            journal=pd.DataFrame(draws,columns=["step","slot","index"]).join(
                lookup[["sha256","source","study_id","target","episode_id"]],on="index")
            journal.to_csv(OUT/f"{tag}-draws.csv",index=False)
            prefix=journal[journal.step<=start]
            prefix.to_csv(OUT/f"{tag}-checkpoint.csv",index=False)
            for (source,target),g in prefix.groupby(["source","target"]):
                pool=lookup[(lookup.source==source)&(lookup.target==target)]
                exposure.append([label,name,start,source,target,len(g),g.sha256.nunique(),len(pool),
                                 g.study_id.nunique(),pool.study_id.nunique(),g.episode_id.nunique(),pool.episode_id.nunique()])
            scores[name]=(predict(model,cal,size),model,size,best)
        chosen=max(scores,key=lambda key:scores[key][3])
        selected_models[label]=chosen
        old_col=old_classes.index(label)
        for frame in (cal,check):
            ix=old_meta.index.get_indexer(frame.sha256)
            assert (ix>=0).all() and np.array_equal(old_scores["target"][ix,old_col],frame.target)
        scores["v3"]=(old_scores["score"][old_meta.index.get_indexer(cal.sha256),old_col],None,224,0)
        for name,(cal_score,model,size,_) in scores.items():
            if model is not None:
                model.load_state_dict(torch.load(OUT/f"{label}-{name}.pt",map_location="cpu"))
                score=predict(model,check,size)
            else:
                score=old_scores["score"][old_meta.index.get_indexer(check.sha256),old_col]
            cut=threshold(cal,cal_score)
            hit=score>=cut
            for mode,weight in [("raw",np.ones(len(check))),("weighted",check.evaluation_weight.to_numpy())]:
                truth=check.target.to_numpy().astype(bool)
                tp,fp,fn,tn=[weight[m].sum() for m in (hit&truth,hit&~truth,~hit&truth,~hit&~truth)]
                ordinary=check.ordinary.to_numpy()
                reports.append([label,name,mode,cut,tp,fp,fn,tn,tp/(tp+fp) if tp+fp else np.nan,
                                tp/(tp+fn),average_precision_score(truth,score,sample_weight=weight),
                                np.average(truth,weights=weight),weight[ordinary&hit].sum()/weight[ordinary].sum()])
                p,r,t=precision_recall_curve(truth,score,sample_weight=weight)
                pr.append(pd.DataFrame(dict(class_id=label,model=name,mode=mode,precision=p,recall=r,threshold=[*t,np.nan])))
            predictions.append(check.assign(class_id=label,model=name,score=score,decision=hit,threshold=cut))
    pd.DataFrame(curves,columns="class_id model epoch weighted_AP AP last_batch_BCE".split()).to_csv(OUT/"curves.csv",index=False)
    pd.DataFrame(exposure,columns="class_id model step source target draws unique_sha available_sha groups available_groups episodes available_episodes".split()).to_csv(OUT/"exposure.csv",index=False)
    pd.DataFrame(reports,columns="class_id model mode threshold TP FP FN TN precision recall AP prevalence ordinary_FPR".split()).to_csv(OUT/"metrics.csv",index=False)
    pd.concat(predictions).to_csv(OUT/"predictions.csv.gz",index=False)
    pd.concat(pr).to_csv(OUT/"pr.csv.gz",index=False)
    (OUT/"selection.json").write_text(json.dumps(selected_models,indent=2))


if __name__=="__main__":
    run()
