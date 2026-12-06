"""How often does each finding occur in each GI segment? (Bayesian prior study)

Question from the project: once we know the segment (stomach / small bowel /
colon), should the pathology probabilities be re-weighted by how often that
finding occurs there? This script measures the empirical P(finding | segment)
on the annotated Kvasir-Capsule frames and writes the table used to answer.

Note: Kvasir-Capsule labelled frames are selected around annotations, not a
random sample of each study, so these are indicative priors, not epidemiology.

Run from project root:  .venv/bin/python ml/organ/segment_priors.py
"""
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent.parent
INDEX = PROJECT / "datasets" / "derived" / "frame_index.csv"
META = PROJECT / "datasets" / "derived" / "sources" / "metadata.json"
REP = PROJECT / "reports" / "organ"

LANDMARK_CLASSES = {"pylorus", "ileocecal_valve"}
EXCLUDE = {"reduced_mucosal_view", "ampulla_of_vater"}


def segments_from_metadata():
    meta = json.loads(META.read_text(encoding="utf-8"))
    seg = {}
    for vid, rec in meta.items():
        pyl, icv = [], []
        for s in rec.get("segments", {}).values():
            name = s["metadata"]["name"].lower()
            if name.startswith("pylorus"):
                pyl.extend(s["seen"])
            elif name.startswith("ileocecal"):
                icv.extend(s["seen"])
        if not pyl:
            continue
        seg[vid] = dict(pyl=(min(a for a, _ in pyl), max(b for _, b in pyl)),
                        icv=(min(a for a, _ in icv), max(b for _, b in icv)) if icv else None)
    return seg


def main():
    seg = segments_from_metadata()
    counts = defaultdict(Counter)          # segment -> finding -> frames
    segment_frames = Counter()
    for r in csv.DictReader(INDEX.open()):
        if r["source"] != "Kvasir-Capsule":
            continue
        vid = r["video_id"]
        if vid not in seg:
            continue
        f = int(r["frame_number"])
        cls = r["class_id"]
        if cls in LANDMARK_CLASSES:
            continue
        if f <= seg[vid]["pyl"][1]:
            s = "stomach"
        elif seg[vid]["icv"] and f >= seg[vid]["icv"][0]:
            s = "colon"
        else:
            s = "small_bowel"
        segment_frames[s] += 1
        if cls not in EXCLUDE:
            counts[s][cls] += 1

    findings = sorted({c for s in counts for c in counts[s]})
    totals = {s: sum(counts[s].values()) for s in counts}
    table = {}
    for s in ("stomach", "small_bowel", "colon"):
        for cls in findings:
            table.setdefault(cls, {})[s] = dict(
                n=counts[s][cls],
                p=counts[s][cls] / totals[s] if totals[s] else 0.0)

    # crude empirical odds ratio small_bowel vs rest, to see which findings are
    # actually segment-specific in this dataset
    others = {c: counts["stomach"][c] + counts["colon"][c] for c in findings}
    rows = []
    for cls in findings:
        a = counts["small_bowel"][cls]
        b = totals["small_bowel"] - a
        c_ = others[cls]
        d_ = (totals["stomach"] + totals["colon"]) - c_
        oratio = ((a + 0.5) / (b + 0.5)) / ((c_ + 0.5) / (d_ + 0.5))
        rows.append(dict(class_id=cls, **{s: table[cls][s]["n"] for s in
                                          ("stomach", "small_bowel", "colon")},
                         p_small_bowel=round(table[cls]["small_bowel"]["p"], 4),
                         odds_ratio_small_bowel=round(oratio, 2)))

    rows.sort(key=lambda r: -r["small_bowel"])
    REP.mkdir(parents=True, exist_ok=True)
    with (REP / "segment_priors.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    (REP / "segment_priors.json").write_text(json.dumps(
        dict(segment_frames=dict(segment_frames), counts={s: dict(counts[s])
                                                          for s in counts},
             table=table, rows=rows), ensure_ascii=False, indent=2))

    print("frames per segment:", dict(segment_frames))
    print(f"{'finding':24s} {'stomach':>8s} {'small':>8s} {'colon':>8s} "
          f"{'P(small)':>9s} {'OR':>7s}")
    for r in rows:
        print(f"{r['class_id']:24s} {r['stomach']:8d} {r['small_bowel']:8d} "
              f"{r['colon']:8d} {r['p_small_bowel']:9.3f} "
              f"{r['odds_ratio_small_bowel']:7.2f}")

    # worked example of the re-weighting for one finding
    cls = "blood_fresh"
    if cls in table:
        prior = {s: table[cls][s]["p"] for s in ("stomach", "small_bowel", "colon")}
        print(f"\nwork: p({cls} | segment) =", {k: round(v, 4) for k, v in prior.items()})
        print("reweight: p'(c|frame) ∝ p_model(c|frame) · P(c|segment)/P(c)")


if __name__ == "__main__":
    main()
