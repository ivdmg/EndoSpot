"""Evaluate the GI-landmark model on unseen studies + measure boundary accuracy.

Frame metrics answer "does it recognise the pylorus / ileocecal valve"; the
boundary metrics answer the question the timeline actually cares about: how far
from the annotated transition does the predicted boundary land.

Run from project root:  .venv/bin/python ml/organ/evaluate.py
"""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from boundaries import pick_boundary
from dataset import (CLASSES, device, get_transforms, load_rows,
                     predict_rows_with_features)

PROJECT = Path(__file__).resolve().parent.parent.parent
DATA = PROJECT / "datasets" / "organ"
OUT = PROJECT / "models" / "organ"
REP = PROJECT / "reports" / "organ"
LANDMARKS = ("pylorus", "ileocecal_valve")
MIN_CONF = 0.35     # kept for reporting how many boundaries are below threshold
TOL = (10, 50, 200)  # frame tolerances reported


def confusion(preds, targets, n):
    m = np.zeros((n, n), dtype=int)
    for p, t in zip(preds, targets):
        m[t, p] += 1
    return m


def main():
    ckpt = torch.load(OUT / "best.pt", map_location="cpu")
    from dataset import build_model
    model = build_model(ckpt["arch"], num_classes=len(ckpt["classes"]))
    model.load_state_dict(ckpt["state_dict"])
    dev = device()
    model.to(dev).eval()
    size = ckpt.get("size", 224)

    rows = load_rows(DATA / "test.csv")
    res, feats = predict_rows_with_features(model, rows, size=size, batch=32,
                                            workers=0, dev=dev)
    preds = [int(np.argmax(p)) for _, p in res]
    targets = [int(y) for y, _ in res]
    acc = float(np.mean([p == t for p, t in zip(preds, targets)]))

    per_class, f1s = [], []
    for c, name in enumerate(CLASSES):
        tp = sum(1 for p, t in zip(preds, targets) if p == c and t == c)
        fp = sum(1 for p, t in zip(preds, targets) if p == c and t != c)
        fn = sum(1 for p, t in zip(preds, targets) if p != c and t == c)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        f1s.append(f1)
        per_class.append(dict(class_id=name, support=sum(1 for t in targets if t == c),
                              precision=round(prec, 4), recall=round(rec, 4),
                              f1=round(f1, 4)))
    macro = float(np.mean(f1s))

    print(f"frames={len(rows)} acc={acc:.4f} macroF1={macro:.4f}")
    for row in per_class:
        print(f"  {row['class_id']:16s} n={row['support']:5d} "
              f"P={row['precision']:.3f} R={row['recall']:.3f} F1={row['f1']:.3f}")

    meta = json.loads((DATA / "dataset.json").read_text(encoding="utf-8"))
    landmarks = meta["landmarks"]

    # group test rows by video, preserving frame order
    by_video = defaultdict(list)
    for i, row in enumerate(rows):
        by_video[row["video_id"]].append((row["frame_number"], res[i][1], feats[i]))
    for vid in by_video:
        by_video[vid].sort(key=lambda x: x[0])

    # one predicted boundary per landmark per study (probability x scene change)
    pred_by_video = {}
    for vid, seq in by_video.items():
        frames = np.array([f for f, _, _ in seq])
        fv = np.stack([f for _, _, f in seq])
        found = {}
        for landmark in LANDMARKS:
            col = CLASSES.index(landmark)
            probs = np.array([p[col] for _, p, _ in seq])
            k, conf, _score = pick_boundary(probs, fv, landmark)
            if k is not None:
                found[landmark] = (int(frames[k]), float(conf))
        pred_by_video[vid] = found

    boundary_rows = []
    for vid, seq in by_video.items():
        gt = landmarks.get(vid, {})
        if not gt:
            continue
        frames = np.array([f for f, _, _ in seq])
        found = pred_by_video[vid]
        for landmark, gt_range in (("pylorus", gt.get("pylorus")),
                                   ("ileocecal_valve", gt.get("icv"))):
            if not gt_range:
                continue
            gt_mid = 0.5 * (gt_range[0] + gt_range[1])
            if not (frames[0] <= gt_mid <= frames[-1]):
                continue  # annotated transition lies outside the sampled frames
            gt_lo, gt_hi = gt_range
            hit_pred = found.get(landmark)
            if hit_pred is None:
                boundary_rows.append(dict(
                    video_id=vid, landmark=landmark, gt_start=gt_lo, gt_end=gt_hi,
                    gt_mid=round(gt_mid, 1), pred_frame=None, pred_conf=0.0,
                    err_frames=None, err_pct_span=None, hit=False,
                    span_frames=int(frames[-1] - frames[0]),
                    n_frames=int(len(frames)),
                ))
                continue
            pred_frame, peak = hit_pred
            err = pred_frame - gt_mid
            boundary_rows.append(dict(
                video_id=vid, landmark=landmark, gt_start=gt_lo, gt_end=gt_hi,
                gt_mid=round(gt_mid, 1),
                pred_frame=pred_frame, pred_conf=round(peak, 4),
                err_frames=int(round(err)), err_pct_span=round(
                    100.0 * abs(err) / max(1, int(frames[-1] - frames[0])), 2),
                hit=bool(gt_lo <= pred_frame <= gt_hi),
                span_frames=int(frames[-1] - frames[0]),
                n_frames=int(len(frames)),
            ))

    # deduplicate: one row per (video, landmark) — both landmark names share the
    # same per-video loop, so nothing to dedupe, but keep the sort stable.
    boundary_rows.sort(key=lambda r: (r["landmark"], r["video_id"]))
    with (REP / "boundaries.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(boundary_rows[0].keys()))
        w.writeheader()
        w.writerows(boundary_rows)

    summary = {}
    for landmark in ("pylorus", "ileocecal_valve"):
        sub = [r for r in boundary_rows if r["landmark"] == landmark]
        if not sub:
            continue
        errs = np.array([abs(r["err_frames"]) for r in sub
                         if r["err_frames"] is not None])
        summary[landmark] = dict(
            videos=len(sub),
            hit_rate=round(float(np.mean([r["hit"] for r in sub])), 4),
            median_abs_err=int(np.median(errs)),
            mean_abs_err=round(float(errs.mean()), 1),
            hit_at={f"+-{tol}": round(float(np.mean(errs <= tol)), 4) for tol in TOL},
            mean_conf=round(float(np.mean([r["pred_conf"] for r in sub])), 4),
            below_min_conf=int(sum(1 for r in sub if r["pred_conf"] < MIN_CONF)),
        )
        print(f"\n{landmark}: videos={len(sub)} in-window={summary[landmark]['hit_rate']:.2%} "
              f"median_err={summary[landmark]['median_abs_err']}f "
              f"mean_err={summary[landmark]['mean_abs_err']}f "
              f"hit@50={summary[landmark]['hit_at']['+-50']:.2%}")

    # segment-level timeline accuracy from predicted boundaries
    seg_names = ["stomach", "small_bowel", "colon"]
    correct = total = 0
    ious = {name: [] for name in seg_names}
    for vid, seq in by_video.items():
        gt = landmarks.get(vid, {})
        if not gt:
            continue
        frames = np.array([f for f, _, _ in seq])
        pred = {k: v[0] for k, v in pred_by_video.get(vid, {}).items()}
        gt_pyl, gt_icv = gt.get("pylorus"), gt.get("icv")
        gt_seg, pr_seg = [], []
        for f in frames:
            if gt_pyl and f <= gt_pyl[1]:
                g = 0
            elif gt_icv and f >= gt_icv[0]:
                g = 2
            else:
                g = 1
            if "pylorus" in pred and f <= pred["pylorus"]:
                p = 0
            elif "ileocecal_valve" in pred and f >= pred["ileocecal_valve"]:
                p = 2
            else:
                p = 1
            gt_seg.append(g)
            pr_seg.append(p)
            correct += int(g == p)
            total += 1
        for ci, name in enumerate(seg_names):
            inter = sum(1 for g, p in zip(gt_seg, pr_seg) if g == ci and p == ci)
            union = sum(1 for g, p in zip(gt_seg, pr_seg) if g == ci or p == ci)
            if union:
                ious[name].append(inter / union)
    seg_acc = correct / max(1, total)
    seg_iou = {name: round(float(np.mean(v)), 4) if v else None
               for name, v in ious.items()}

    m = confusion(preds, targets, len(CLASSES))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5.6, 4.6))
        im = ax.imshow(m, cmap="Greys")
        labels = ["другое", "пилорус", "илеоц. клапан"]
        ax.set_xticks(range(len(labels)), labels, rotation=20)
        ax.set_yticks(range(len(labels)), labels)
        ax.set_xlabel("предсказано")
        ax.set_ylabel("истина")
        for i in range(len(labels)):
            for j in range(len(labels)):
                ax.text(j, i, str(m[i, j]), ha="center", va="center",
                        color="white" if m[i, j] > m.max() * 0.5 else "#333", fontsize=9)
        ax.set_title("Landmark-модель, тест (9 исследований)")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        fig.savefig(REP / "confusion.png", dpi=150)
        plt.close(fig)
    except Exception as exc:  # pragma: no cover
        print("confusion plot skipped:", exc)

    out = dict(
        n_frames=len(rows), accuracy=round(acc, 4), macro_f1=round(macro, 4),
        per_class=per_class, confusion=m.tolist(),
        segment_accuracy=round(seg_acc, 4),
        segment_iou=seg_iou,
        boundary_summary=summary,
        config={k: v for k, v in ckpt.get("config", {}).items()},
        boundaries=boundary_rows,
    )
    (REP / "test_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(f"\nsegment timeline accuracy={seg_acc:.4f}")
    print(f"wrote {REP/'test_results.json'}, boundaries.csv, confusion.png")


if __name__ == "__main__":
    main()
