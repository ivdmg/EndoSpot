"""Budgeted localization pilot on development annotations."""
import os

os.environ.setdefault("YOLO_OFFLINE", "true")
from main import *
import yaml


def run():
    torch.set_num_threads(3)
    root = (M / "localization").resolve()
    rows = {r["sha256"]:r for r in records()}
    boxes = defaultdict(set)
    # Join annotation metadata only to the two development allowlists.
    for r in csv.DictReader((D / "frame_index.csv").open()):
        key = r["sha256"]
        if key in rows and r["detector_loss"] == "1":
            for box in json.loads(r["boxes_xyxy"]):
                boxes[key].add((CLASSES.index(r["class_id"]), *box))
    kept = defaultdict(int)
    samples = [[], []]
    for key in sorted(boxes):
        fold = rows[key]["fold"]
        if all(kept[fold,b[0]] >= 12 for b in boxes[key]):
            continue
        image = root / "images" / f"dev{fold}" / (key+".jpg")
        label = root / "labels" / f"dev{fold}" / (key+".txt")
        image.parent.mkdir(parents=True, exist_ok=True)
        label.parent.mkdir(parents=True, exist_ok=True)
        if not image.exists():
            os.link(CACHE / key, image)
        with Image.open(image) as im:
            w,h = im.size
        with label.open("w") as f:
            for c,l,t,r,b in sorted(boxes[key]):
                cx,cy,bw,bh = (l+r)/(2*w),(t+b)/(2*h),(r-l)/w,(b-t)/h
                assert np.allclose([(cx-bw/2)*w,(cy-bh/2)*h,(cx+bw/2)*w,(cy+bh/2)*h],[l,t,r,b])
                print(c,cx,cy,bw,bh,file=f)
                kept[fold,c] += 1
        samples[fold].append(key)
    with (R / "detector-oof.jsonl").open("w") as out:
        for name,train,val in [("heldout0",[1],0),("heldout1",[0],1),("final",[0,1],0)]:
            cfg = root / (name+".yaml")
            cfg.write_text(yaml.safe_dump(dict(path=str(root),train=[f"images/dev{i}" for i in train],val=f"images/dev{val}",names=CLASSES)))
            torch.manual_seed(SEED)
            model = YOLO("yolo11n.yaml")
            model.train(data=str(cfg),project=str(root),name=name,exist_ok=True,device="cpu",workers=0,
                        imgsz=320,batch=8,epochs=1,optimizer="AdamW",lr0=.001,seed=SEED,
                        pretrained=False,amp=False,plots=False,mosaic=0,translate=0,scale=0,
                        fliplr=0,auto_augment=None,val=False,verbose=False)
            if name != "final":
                paths = [str(root / "images" / f"dev{val}" / (k+".jpg")) for k in samples[val]]
                for j in range(0,len(paths),8):
                    for result in model.predict(paths[j:j+8],imgsz=320,conf=.001,iou=.7,verbose=False):
                        k = Path(result.path).stem
                        print(json.dumps(dict(sha256=k,fold=val,gt=sorted(boxes[k]),pred_xyxy_conf_cls=result.boxes.data.tolist())),file=out)


if __name__ == "__main__":
    run()
