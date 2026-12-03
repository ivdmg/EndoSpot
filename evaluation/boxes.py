import json
from pathlib import Path
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

def summarize(path, classes):
    images, anns, preds = [], [], []
    categories = [dict(id=i+1,name=c) for i,c in enumerate(classes)]
    for i,line in enumerate(path.read_text().splitlines(),1):
        row=json.loads(line)
        images.append(dict(id=i))
        for c,x,y,r,b in row["gt"]:
            anns.append(dict(id=len(anns)+1,image_id=i,category_id=c+1,
                             bbox=[x,y,r-x,b-y],area=(r-x)*(b-y),iscrowd=0))
        for x,y,r,b,s,c in row["pred"]:
            preds.append(dict(image_id=i,category_id=int(c)+1,bbox=[x,y,r-x,b-y],score=s))
    truth=COCO()
    truth.dataset=dict(images=images,annotations=anns,categories=categories)
    truth.createIndex()
    pred=COCO()
    pred.dataset=dict(images=images,categories=categories,annotations=[])
    pred.createIndex()
    if preds:
        pred=truth.loadRes(preds)
    ev=COCOeval(truth,pred,"bbox")
    ev.evaluate()
    ev.accumulate()
    p=ev.eval["precision"][:,:,:,0,-1]
    def mean(v):
        return float(v[v>=0].mean()) if (v>=0).any() else None
    return dict(frames=len(images),boxes=len(anns),predictions=len(preds),mAP50=mean(p[0]),mAP50_95=mean(p),
                classes={c:dict(AP50=mean(p[0,:,i]),AP50_95=mean(p[:,:,i])) for i,c in enumerate(classes)})
