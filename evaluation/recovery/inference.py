"""Verify frozen inference and gradient behavior on development images."""
import hashlib
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps

sys.path.insert(0, str(Path("ml/v3").resolve()))
import quality
from run_joint import DEVICE, model_for, masked_loss, normalize, tensor

OUT = Path("reports/recovery")
V2 = Path("reports/v2/joint")
V3 = Path("reports/v3")
torch.set_num_threads(2)
meta = pd.read_csv(V2/"validation.csv")
limits = []
for _, group in meta.groupby("source"):
    limits.extend(group.sample(min(len(group),16), random_state=42).index)
ids = sorted(limits)
paths = meta.path.iloc[ids].tolist()
for k,path in zip(ids,paths):
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==meta.sha256[k]


def independent_input(path, size, name):
    with Image.open(path) as image:
        resized = ImageOps.contain(image.convert("RGB"), (size,size), Image.Resampling.BILINEAR)
        canvas = Image.new("RGB",(size,size))
        canvas.paste(resized,(round((size-resized.width)*.5),round((size-resized.height)*.5)))
        rgb = np.array(canvas, dtype=np.float32).transpose(2,0,1)/np.float32(255)
    if name=="resnet":
        rgb = (rgb-np.array([.485,.456,.406],np.float32)[:,None,None])/np.array([.229,.224,.225],np.float32)[:,None,None]
    return torch.from_numpy(rgb)


output=[]
for tag, name, folder, ckpt, npz in [
    ("v2_yolo","yolo",V2,"yolo-4.pt","yolo-predictions.npz"),
    ("v2_resnet","resnet",V2,"resnet-4.pt","resnet-predictions.npz"),
    ("v3","yolo",V3,"best.pt","predictions.npz"),
]:
    config=json.loads((folder/"config.json").read_text())
    checkpoint=torch.load(folder/ckpt,map_location="cpu",weights_only=True)
    model=model_for(name,len(config["classes"])).eval()
    initial=model.state_dict()
    parameters=dict(model.named_parameters())
    if tag.startswith("v2"):
        assert checkpoint["classes"]==config["classes"]
        checkpoint=checkpoint["state"]
        frozen=[k for k,p in parameters.items() if not p.requires_grad]
        assert all(torch.equal(initial[k].cpu(),checkpoint[k]) for k in frozen)
    bn=[k for k in initial if "running_" in k or "num_batches_tracked" in k]
    assert bn and all(torch.equal(initial[k].cpu(),checkpoint[k]) for k in bn)
    model.load_state_dict(checkpoint,strict=True)
    size=config["size"]
    expected=torch.stack([independent_input(p,size,name) for p in paths])
    actual=normalize(torch.stack([tensor(p,size) for p in paths]),name)
    torch.testing.assert_close(expected,actual,atol=1e-7,rtol=0)
    with torch.inference_mode():
        pred=model(expected.to(DEVICE)).sigmoid().cpu().numpy()
    delta=np.abs(pred-np.load(folder/npz)["score"][ids]).max()
    assert delta<.002
    print(tag, "48 sampled images (16/source); max score delta",float(delta),"unchanged BN buffers",len(bn))
    output.append(dict(model=tag,frames=len(ids),max_score_delta=float(delta),unchanged_BN_buffers=len(bn)))
pd.DataFrame(output).to_csv(OUT/"inference-check.csv",index=False)

# The factory sets eval on backbone only. Verify consequences of calling train().
diagnostic=json.loads((V3/"diagnostics.json").read_text())
ix=diagnostic["ids"]
for name in ("yolo","resnet"):
    torch.manual_seed(quality.SEED)
    m=model_for(name,len(quality.D.classes)).eval()
    x=quality.inputs(ix,224,name)
    y=quality.labels(ix)
    bn=lambda: {k:v.clone() for k,v in m.named_buffers() if "running_" in k or "num_batches_tracked" in k}
    before=bn()
    m.requires_grad_(True)
    z=m(x)
    loss=masked_loss(z,y.float(),y>=0)
    grad,=torch.autograd.grad(loss,z,retain_graph=True)
    assert torch.all(grad[y<0]==0) and torch.all(grad[y==1]<0) and torch.all(grad[y==0]>0)
    el=torch.nn.functional.binary_cross_entropy_with_logits(z,y.clamp_min(0).float(),reduction="none")
    norms={}
    for mask,source in [(quality.S[ix],"Galar"),(~quality.S[ix],"Kvasir")]:
        known=torch.tensor(mask,device=DEVICE)[:,None]&(y>=0)
        g=torch.autograd.grad(el[known].sum()/(y>=0).sum(),list(m.parameters()),retain_graph=True)
        norms[source]=float(torch.stack([v.square().sum() for v in g]).sum().sqrt())
    assert all(torch.equal(v,bn()[k]) for k,v in before.items())
    with torch.no_grad():
        train_z=m.train()(x)
    assert any(not torch.equal(v,bn()[k]) for k,v in before.items())
    print(name,"gradient norms",norms,"train/eval mean logit delta",float((train_z.detach()-z.detach()).abs().mean()))

# Re-run the actual memorization control in temporary output.
with TemporaryDirectory() as tmp:
    quality.OUT=Path(tmp)
    quality.diagnostics()
    rerun=json.loads((Path(tmp)/"diagnostics.json").read_text())
    print("memorization control",rerun["steps"],rerun["loss"],rerun["errors"])

# Re-evaluate each saved pilot checkpoint on the same frozen slice and original labels.
import random
from sklearn.metrics import average_precision_score

subset=np.array(sorted(random.Random(quality.SEED).sample(list(np.flatnonzero(~quality.T&quality.S)),2200)))
configuration=json.loads((V3/"config.json").read_text())
pilots=[]
for tag,reported in configuration["pilot"].items():
    _,name,_,size=tag.split("-")
    model=model_for(name,len(quality.D.classes)).eval()
    model.load_state_dict(torch.load(V3/f"{tag}.pt",map_location="cpu",weights_only=True),strict=True)
    score=quality.predict(model,name,subset,int(size))
    truth=quality.Y[subset]
    aps=[]
    for j in quality.F:
        known=truth[:,j]>=0
        if len(np.unique(truth[known,j]))==2:
            aps.append(average_precision_score(truth[known,j],score[known,j],sample_weight=quality.W[subset][known]))
    actual=float(np.mean(aps))
    np.testing.assert_allclose(actual,reported,rtol=1e-6)
    pilots.append(dict(pilot=tag,classes=len(aps),reported=reported,replayed=actual))
    print(tag,"checkpoint replay AP",actual)
pd.DataFrame(pilots).to_csv(OUT/"pilot-replay.csv",index=False)
