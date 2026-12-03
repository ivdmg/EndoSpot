"""Single closed run from the project root. Report generation uses saved scores."""
import sys
from tempfile import TemporaryDirectory
from pathlib import Path
sys.path.insert(0, str(Path("ml").resolve()))
import main
from train import CLASSES, D, csv, json, np, torch, extract, targets
from PIL import Image
from ultralytics import YOLO
import train

out = Path("reports/evaluation")
config = json.loads((out/"inference.json").read_text())
assert config["class_ids"] == CLASSES
limits = {(r["method"], r["class_id"]): r["threshold"] for r in
          csv.DictReader((out/"thresholds.csv").open())}
manifest = list(csv.DictReader((D/"manifest.csv").open()))
members = {r["member"]: r for r in manifest}
for pair in csv.DictReader(open("scripts/data/reviewed_pairs.csv")):
    assert members[pair["left"]]["group_id"] == members[pair["right"]]["group_id"]
rows = {}
boxes = {}
for r in manifest:
    if r["split"] != "test":
        continue
    k = r["sha256"]
    row = rows.setdefault(k, dict(r, labels=set(), complete=True))
    row["labels"].add(r["class_id"])
    row["complete"] &= r["detector_loss"] == "1"
    if r["detector_loss"] == "1":
        boxes.setdefault(k, set()).update((CLASSES.index(r["class_id"]), *b) for b in json.loads(r["boxes_xyxy"]))
frames = list(rows.values())
assert not (out/"predictions.csv").exists()
torch.set_num_threads(1)
with TemporaryDirectory() as tmp:
    main.CACHE = train.CACHE = Path(tmp)
    main.prepare(frames)
    x, colors = extract(frames)
    head = torch.nn.Linear(1280,len(CLASSES))
    state = torch.load(config["head"], map_location="cpu")
    assert state["classes"] == CLASSES
    head.load_state_dict(state["head"])
    scores = head(x).detach().sigmoid().numpy()
    with (out/"predictions.csv").open("x") as f:
        writer = csv.writer(f)
        writer.writerow("sha256 source member video_id group_id split method class_id assignment score threshold decision".split())
        for i,r in enumerate(frames):
            for j,c in enumerate(CLASSES):
                methods = {"yolo":float(scores[i,j]), "constant":config["constant"][j]}
                if c == "blood_fresh":
                    methods["color"] = colors[i]
                for method,s in methods.items():
                    t = limits[method,c]
                    writer.writerow([r[k] for k in ("sha256","source","member","video_id","group_id","split")] +
                                    [method,c,int(c in r["labels"]),s,t,int(s>=float(t)) if t else ""])
    detector = YOLO("models/main/localization/final/weights/last.pt")
    eligible = [k for k in boxes if rows[k]["complete"]]
    with (out/"boxes.jsonl").open("x") as f:
        for start in range(0,len(eligible),8):
            batch = eligible[start:start+8]
            images = [Image.open(Path(tmp)/k).convert("RGB") for k in batch]
            results = detector.predict(images,imgsz=320,conf=.001,iou=.7,device="cpu",verbose=False)
            for k,res in zip(batch,results,strict=True):
                print(json.dumps(dict(sha256=k,gt=sorted(boxes[k]),pred=res.boxes.data.tolist())),file=f)
    # Preserve one example of each error type per class for the gallery.
    import pandas as pd
    d = pd.read_csv(out/"predictions.csv")
    errors = d[(d.method=="yolo") & d.decision.notna() & (d.assignment!=d.decision)]
    gallery = out/"examples"
    gallery.mkdir(exist_ok=True)
    for (c,y),part in errors.groupby(["class_id","assignment"]):
        r = part.sort_values("sha256").iloc[0]
        (gallery/f"{c}-{'FN' if y else 'FP'}.jpg").write_bytes((Path(tmp)/r.sha256).read_bytes())
