from main import *
import gzip
from sklearn.metrics import average_precision_score, precision_recall_curve


def predict_batch(paths, weights=M / "best.pt", size=224):
    state = torch.load(weights, map_location="cpu")
    model = backbone()
    head = torch.nn.Linear(1280, len(CLASSES))
    head.load_state_dict(state["head"])
    assert state["classes"] == CLASSES
    with torch.no_grad():
        x = torch.stack([tensor(path, size) for path in paths])
        return head(features(model, x)).sigmoid().numpy()


def extract(rows):
    model = backbone()
    vectors, colors = [], []
    with torch.no_grad():
        for start in range(0, len(rows), 8):
            x = torch.stack([tensor(CACHE / r["sha256"]) for r in rows[start:start+8]])
            vectors.append(features(model, x))
            colors.extend((x[:,0] - x[:,1:].amax(1)).relu().mean((1,2)).tolist())
    return torch.cat(vectors), np.array(colors)


def fit(x, y, indices, path):
    torch.manual_seed(SEED)
    head = torch.nn.Linear(x.shape[1], y.shape[1])
    opt = torch.optim.AdamW(head.parameters(), lr=.001)
    for epoch in range(3):
        for batch in indices[torch.randperm(len(indices))].split(8):
            opt.zero_grad()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(head(x[batch]), y[batch])
            loss.backward()
            opt.step()
    torch.save(dict(head=head.state_dict(), classes=CLASSES), path)
    return head


def run():
    torch.set_num_threads(1)
    rows = records()
    prepare(rows)
    y = targets(rows)
    fold = np.array([r["fold"] for r in rows])
    start = time.monotonic()
    x, color = extract(rows)
    print("feature_seconds", time.monotonic()-start, "MPS_driver_bytes", torch.mps.driver_allocated_memory(), flush=True)
    scores = {name: np.zeros(y.shape) for name in ("yolo", "constant")}
    for f in (0, 1):
        train = torch.tensor(np.flatnonzero(fold != f))
        val = np.flatnonzero(fold == f)
        assert not ({rows[i]["group_id"] for i in val} & {rows[i]["group_id"] for i in train})
        head = fit(x, y, train, M / f"heldout{f}.pt")
        scores["yolo"][val] = head(x[val]).sigmoid().detach().numpy()
        scores["constant"][val] = y[train].mean(0).numpy()
    fit(x, y, torch.arange(len(rows)), M / "best.pt")
    with gzip.open(R / "oof.csv.gz", "wt") as data, (R / "thresholds.csv").open("w") as summary:
        out, stats = csv.writer(data), csv.writer(summary)
        out.writerow(["method","sha256","source","member","group_id","fold","class_id","assignment","presence","score"])
        stats.writerow(["method","class_id","threshold","tp","fp","fn","precision","recall","F2","AP","status"])
        for c, label in enumerate(CLASSES):
            methods = {name: arr[:,c] for name, arr in scores.items()}
            if label == "blood_fresh":
                methods["color"] = color
            truth = y[:,c].numpy().astype(int)
            for name, s in methods.items():
                for r, a, prob in zip(rows, truth, s):
                    out.writerow([name,r["sha256"],r["source"],r["member"],r["group_id"],r["fold"],label,a,"positive" if a else "unknown",prob])
                if any(truth[fold == f].sum() == 0 for f in (0,1)):
                    stats.writerow([name,label,*[""]*8,"missing positive fold"])
                    continue
                p, rec, t = precision_recall_curve(truth,s)
                p, rec = p[:-1], rec[:-1]
                f2 = 5*p*rec / np.maximum(4*p+rec, 1e-30)
                idx = np.lexsort((t,rec,f2))[-1]
                hit = s >= t[idx]
                tp = int(truth[hit].sum())
                stats.writerow([name,label,t[idx],tp,hit.sum()-tp,truth.sum()-tp,p[idx],rec[idx],f2[idx],average_precision_score(truth,s),"ok"])


if __name__ == "__main__":
    run()
