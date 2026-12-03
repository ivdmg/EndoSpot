"""Check the frozen validation package against the accepted data."""
import json

from run_joint import OUT, np, pd
from joint import Development


def run():
    data = Development()
    meta = pd.read_csv(OUT/"validation.csv")
    rows = [r for r in data.rows if r[4]=="validation"]
    assert list(meta.sha256)==[r[3] for r in rows] and meta.sha256.is_unique
    assert list(meta.group)==[r[2] for r in rows]
    assert np.allclose(meta.weight,[r[5] for r in rows])
    assert json.loads((OUT/"config.json").read_text())["classes"]==data.classes
    galar = meta.source=="Galar v2"
    assert galar.sum()==12482
    assert abs(meta.weight[galar].sum()-662338)<1e-6
    expected = np.array([[r[6].get(c,-1) for c in data.classes] for r in rows])
    for name in ("yolo","resnet"):
        with np.load(OUT/f"{name}-predictions.npz") as a:
            assert np.array_equal(a["target"],expected)
            assert a["score"].shape==expected.shape
            assert np.isfinite(a["score"]).all()
    print(f"Verified {len(rows)} validation frames, {len(data.classes)} outputs per model")


if __name__=="__main__":
    run()
