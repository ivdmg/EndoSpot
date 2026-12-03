"""Verify development coverage and freeze the handoff."""
from main import *
import pandas as pd
import platform
from importlib.metadata import version


def run():
    rows = records()
    keys = {r["sha256"]:(r["fold"],r["group_id"],r["labels"]) for r in rows}
    seen = set()
    for chunk in pd.read_csv(R/"oof.csv.gz",chunksize=30000):
        for r in chunk.itertuples():
            fold,group,labels = keys[r.sha256]
            assert (fold,group)==(r.fold,r.group_id)
            assert (r.class_id in labels)==bool(r.assignment)
            assert r.presence == ("positive" if r.assignment else "unknown")
            assert 0 <= r.score <= 1 and r.class_id in CLASSES
            assert r.method in ("yolo","constant") or (r.method,r.class_id)==("color","blood_fresh")
            key = (r.sha256,r.class_id,r.method)
            assert key not in seen
            seen.add(key)
    assert len(seen)==len(keys)*31
    (R/"versions.json").write_text(json.dumps(dict(python=sys.version,platform=platform.platform(),
        packages={n:version(n) for n in ["ultralytics","torch","torchvision","pillow","numpy","scikit-learn","pandas"]}),indent=2))
    (R/"inference.json").write_text(json.dumps(dict(target="author assignment",class_ids=CLASSES,
        backbone="models/yolo11n-cls.pt",head=str(M/"best.pt"),thresholds=str(R/"thresholds.csv"),
        constant=targets(rows).mean(0).tolist(),color="mean(relu(R-max(G,B))) on preprocessed RGB",
        preprocessing="PIL RGB black letterbox bilinear 224; float32 / 255",activation="sigmoid",
        folds=[0,1],seed=SEED,epochs=3,comparison=["yolo","constant","blood_fresh color"]),indent=2))
    files = [Path(p) for p in ["models/yolo11n-cls.pt","datasets/derived/classes.csv","datasets/derived/manifest.csv",
        "datasets/derived/splits/dev0.csv","datasets/derived/splits/dev1.csv","evaluation/protocol.md",
        "evaluation/author-label.md","tasks/requirements-macos-arm64.txt","notebooks/02-photo.ipynb"]]
    files += list(Path("ml").glob("*.py")) + list(M.glob("*.pt")) + list((M/"localization").glob("*/weights/last.pt"))
    files += [p for p in R.iterdir() if p.is_file() and p.name != "SHA256SUMS"]
    with (R/"SHA256SUMS").open("w") as f:
        for p in sorted(files):
            print(hashlib.sha256(p.read_bytes()).hexdigest(),p,sep="  ",file=f)
    print("verified OOF rows",len(seen))


if __name__=="__main__":
    run()
