"""Measure the additive gradients of the two sources on the same mixed batch."""
from quality import *
diagnostic=json.loads((OUT/"diagnostics.json").read_text())
ids=diagnostic["ids"]
report={}
for name in ["yolo","resnet"]:
    torch.manual_seed(SEED)
    m=model_for(name,len(D.classes)).eval()
    m.requires_grad_(True)
    y=labels(ids); x=inputs(ids,224,name)
    z=m(x)
    element=torch.nn.functional.binary_cross_entropy_with_logits(z,y.clamp_min(0).float(),reduction="none")
    params=list(m.parameters())
    norm={}
    for source,rows in [("Kvasir",~S[ids]),("Galar",S[ids])]:
        mask=torch.tensor(rows,device=DEVICE)[:,None] & (y>=0)
        g=torch.autograd.grad(element[mask].sum()/(y>=0).sum(),params,retain_graph=True)
        norm[source]=dict(all=float(torch.stack([p.square().sum() for p in g]).sum().sqrt()),
                          first_conv=float(g[0].norm()),head=float(g[-2].norm()))
    before={k:v.clone() for k,v in m.named_buffers() if "running_" in k}
    with torch.no_grad(): m(x)
    assert all(torch.equal(v,dict(m.named_buffers())[k]) for k,v in before.items())
    report[name]=dict(grad_L2=norm,normalized_input_mean=x.mean((0,2,3)).tolist(),BN_buffers_fixed=len(before))
(OUT/"source-gradients.json").write_text(json.dumps(report,indent=2))
