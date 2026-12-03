from quality import *
import time
import resource
assert json.loads((OUT/"diagnostics.json").read_text())["errors"]==0
pilot={}
for name,joint,size in [("yolo",False,224),("yolo",True,224),("resnet",True,224),("yolo",True,320)]:
    tag=f"pilot-{name}-{int(joint)}-{size}"
    pilot[tag]=experiment(name,joint,size,2,64,tag)
winner=max(pilot,key=pilot.get)
_,name,joint,size=winner.split("-")
config=dict(pilot=pilot,name=name,joint=bool(int(joint)),size=int(size),max_epochs=12,steps=192,patience=3,
    criterion="weighted macro AP of Galar findings on fixed 2200 Dresden validation images; highest epoch",
    threshold="full Dresden validation max min(precision,recall), then precision then threshold",
    uncertainty="negative below half threshold, uncertain between half threshold and threshold; only positive decisions count toward recall",
    classes=D.classes,seed=SEED)
(OUT/"config.json").write_text(json.dumps(config,indent=2))
start=time.monotonic()
experiment(name,config["joint"],int(size),12,192,"best")
m=model_for(name,len(D.classes)).eval()
m.load_state_dict(torch.load(OUT/"best.pt",map_location="cpu"))
scores=predict(m,name,V,int(size))
np.savez_compressed(OUT/"predictions.npz",score=scores,target=Y[V])
print("main plus inference seconds",time.monotonic()-start,"peak RSS bytes",resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
