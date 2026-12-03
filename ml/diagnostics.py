"""Paired validation probes and examples for the assignment task."""
from train import *
from PIL import ImageFilter
import pandas as pd


def run():
    model = backbone()
    rows = {r["sha256"]:r for r in records()}
    boxes = defaultdict(list)
    for r in csv.DictReader((D / "frame_index.csv").open()):
        if r["sha256"] in rows and r["detector_loss"] == "1":
            for l,t,right,b in json.loads(r["boxes_xyxy"]):
                if (right-l)*(b-t) <= .01*int(r["width"])*int(r["height"]):
                    boxes[r["sha256"]].append(r["class_id"])
    rng = random.Random(SEED)
    with (R / "probes.csv").open("w") as f:
        out = csv.writer(f)
        out.writerow(["fold","sha256","class_id","small_box","variant","assignment_score"])
        for fold in (0,1):
            head = torch.nn.Linear(1280,15)
            head.load_state_dict(torch.load(M / f"heldout{fold}.pt")["head"])
            keys = [k for k,r in rows.items() if r["fold"] == fold]
            small = sorted(set(keys)&boxes.keys())
            selected = rng.sample(keys,32) + rng.sample(small,min(32,len(small)))
            with torch.no_grad():
                for k in dict.fromkeys(selected):
                    with Image.open(CACHE / k) as im:
                        im = im.convert("RGB")
                    w,h = im.size
                    variants = [("full224",im,224),("full320",im,320),
                                ("center80",im.crop((w//10,h//10,w-w//10,h-h//10)),224),
                                ("grayscale",ImageOps.grayscale(im).convert("RGB"),224),
                                ("blur2",im.filter(ImageFilter.GaussianBlur(2)),224)]
                    for tag,image,size in variants:
                        arr = np.asarray(ImageOps.pad(image,(size,size),method=Image.Resampling.BILINEAR)).copy()
                        x = torch.from_numpy(arr).permute(2,0,1).float()[None]/255
                        score = head(features(model,x)).sigmoid()[0]
                        for label in sorted(rows[k]["labels"]):
                            out.writerow([fold,k,label,label in boxes.get(k,[]),tag,score[CLASSES.index(label)].item()])
    thresholds = pd.read_csv(R / "thresholds.csv").query("method == 'yolo'").set_index("class_id")
    samples = {}
    for part in pd.read_csv(R / "oof.csv.gz",chunksize=50000):
        cut = part.class_id.map(thresholds.threshold)
        for name,mask in [("TP",(part.assignment == 1)&(part.score>=cut)),("FN",(part.assignment == 1)&(part.score<cut))]:
            result = part[(part.method == "yolo") & mask]
            if name not in samples and len(result):
                samples[name] = result.iloc[0].to_dict()
        if len(samples)==2:
            break
    (R / "examples.json").write_text(json.dumps(samples,indent=2))


if __name__ == "__main__":
    run()
