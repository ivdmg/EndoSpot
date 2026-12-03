"""Inference without loading development data."""
import argparse
import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"v2"))
from run_joint import model_for,normalize,DEVICE,tensor,torch,np,pd
out=Path("reports/v3")
def load():
    cfg=json.loads((out/"config.json").read_text())
    model=model_for(cfg["name"],len(cfg["classes"])).eval()
    model.load_state_dict(torch.load(out/"best.pt",map_location="cpu"))
    return model,cfg
def predict(model,cfg,paths):
    with torch.no_grad():
        x=torch.stack([tensor(path,cfg["size"]) for path in paths]).to(DEVICE)
        return model(normalize(x,cfg["name"])).sigmoid().cpu().numpy()
if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+")
    args=parser.parse_args()
    model,cfg=load()
    thresholds=pd.read_csv(out/"thresholds.csv").threshold.to_numpy()
    frames=[]
    for path in args.paths:
        scores=predict(model,cfg,[path])[0]
        states=np.where(np.isnan(thresholds),"unavailable",np.where(scores>=thresholds,"positive",np.where(scores>=thresholds/2,"uncertain","negative")))
        frames.append(pd.DataFrame(dict(path=path,class_id=cfg["classes"],score=scores,decision=states)))
    pd.concat(frames,ignore_index=True).to_csv(sys.stdout,index=False)
