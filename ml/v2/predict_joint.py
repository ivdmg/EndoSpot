"""Apply the frozen model and thresholds to image paths."""
import csv
import json
import sys

from run_joint import OUT, DEVICE, EPOCHS, model_for, normalize, np, tensor, torch


def run(paths):
    name = json.loads((OUT/"selection.json").read_text())["winner"]
    state = torch.load(OUT/f"{name}-{EPOCHS}.pt",map_location="cpu")
    model = model_for(name,len(state["classes"])).eval()
    model.load_state_dict(state["state"])
    with np.load(OUT/f"{name}-predictions.npz") as archive:
        thresholds = archive["threshold"]
    writer = csv.writer(sys.stdout)
    writer.writerow(["path","class_id","score","threshold","decision"])
    with torch.inference_mode():
        for start in range(0,len(paths),8):
            batch = paths[start:start+8]
            x = torch.stack([tensor(p) for p in batch]).to(DEVICE)
            for path,scores in zip(batch,model(normalize(x,name)).sigmoid().cpu().numpy()):
                for label,score,cut in zip(state["classes"],scores,thresholds):
                    writer.writerow([path,label,float(score),float(cut) if np.isfinite(cut) else "",
                                     int(score>=cut) if np.isfinite(cut) else ""])


if __name__=="__main__":
    run(sys.argv[1:])
