"""Audit the archived binary experiment and summarize Dresden lesion support."""
import json
from pathlib import Path
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

ROOT = Path("reports/recovery")
ARCHIVE = ROOT / "binary"
OUT = ROOT / "lesion-quality"
DATA = Path("datasets/galar/main")
TARGETS = ("ulcer", "angiectasia")


def audit_design():
    manifest = pd.read_csv(DATA / "manifest.csv")
    findings = pd.read_csv(DATA / "label_map.csv").query("role == 'finding'").source_label.tolist()
    roles = pd.read_csv(ROOT / "binary-roles.csv")
    pd.testing.assert_frame_equal(manifest[roles.columns.drop("role")], roles.drop(columns="role"))
    assert roles.study_id.between(1, 60).all() and roles.study_id.nunique() == 60
    assert roles.groupby("study_id").role.nunique().eq(1).all()
    assert roles.sha256.is_unique
    assert roles.groupby("role").study_id.nunique().to_dict() == {
        "train": 48, "calibration": 6, "check": 6
    }
    assert (manifest.split.eq("train") == roles.role.eq("train")).all()
    assert manifest.assign(role=roles.role).groupby("pixel_sha256").role.nunique().eq(1).all()
    ordinary = manifest.set_index("sha256")[findings].eq(0).all(axis=1)
    records = []
    with ZipFile(DATA.parent / "labels.zip") as archive:
        for study, selected in roles[roles.role.ne("train")].groupby("study_id"):
            full = pd.read_csv(archive.open(f"{study}.csv"))
            np.testing.assert_array_equal(full.set_index("frame").loc[selected.frame, list(TARGETS)],
                                          selected[list(TARGETS)])
            bits = full[findings].to_numpy() @ (1 << np.arange(len(findings)))
            bins = full.frame // max(1, (full.frame.max() + 1) // 32)
            rng = np.random.default_rng(20261127 + study)
            weights = pd.Series(np.nan, index=full.frame, dtype=float)
            for (_, pattern), stratum in full.groupby([bins, bits]):
                quota = min(len(stratum), 16 if pattern else 24)
                indices = rng.choice(stratum.index, quota, replace=False)
                weights.loc[full.frame.loc[indices]] = len(stratum) / quota
            weights = weights.dropna()
            assert set(weights.index) == set(selected.frame)
            np.testing.assert_allclose(weights.loc[selected.frame], selected.evaluation_weight)
            assert np.isclose(weights.sum(), len(full))
            records.append(dict(study_id=study, role=selected.role.iloc[0], sampled=len(selected),
                                label_rows=len(full), min_weight=weights.min(), max_weight=weights.max()))
    pd.DataFrame(records).to_csv(OUT / "weights.csv", index=False)
    return roles, ordinary


def support(roles):
    episodes = pd.read_csv(ROOT / "galar-episodes.csv")
    rows = []
    for (role, study), group in roles.groupby(["role", "study_id"]):
        for label in TARGETS:
            positive = group[group[label].eq(1)]
            catalog = episodes[(episodes.study_id == study) & (episodes.class_id == label)]
            represented = sum(positive.frame.between(e.first_frame, e.last_frame).any()
                              for e in catalog.itertuples())
            rows.append(dict(role=role, study_id=study, class_id=label,
                             positive=len(positive), negative=group[label].eq(0).sum(),
                             unknown=(~group[label].isin([0, 1])).sum(),
                             episodes_sampled=represented, episodes_catalog=len(catalog),
                             positive_weight=positive.evaluation_weight.sum(min_count=1)
                             if len(positive) else (0 if role != "train" else np.nan)))
    pd.DataFrame(rows).to_csv(OUT / "support-by-study.csv", index=False)


def divide(a, b):
    return a / b if b else np.nan


def measures(group, weight, rank=True):
    truth = group.target.eq(1).to_numpy()
    hit = group.decision.to_numpy()
    tp, fp, fn, tn = [weight[m].sum() for m in (hit & truth, hit & ~truth, ~hit & truth, ~hit & ~truth)]
    ordinary = group.ordinary.to_numpy()
    result = dict(TP=tp, FP=fp, FN=fn, TN=tn, precision=divide(tp, tp + fp),
                  recall=divide(tp, tp + fn), prevalence=divide(tp + fn, weight.sum()),
                  ordinary_FPR=divide(weight[ordinary & hit].sum(), weight[ordinary].sum()))
    result["ordinary_FP"] = weight[ordinary & hit].sum()
    result["ordinary_total"] = weight[ordinary].sum()
    result["AP"] = (average_precision_score(truth, group.score, sample_weight=weight)
                    if rank and truth.any() and not truth.all() else np.nan)
    return result


def main():
    OUT.mkdir(exist_ok=True)
    roles, ordinary = audit_design()
    support(roles)
    archived = pd.read_csv(ARCHIVE / "predictions.csv.gz").assign(role="check")
    assert archived.ordinary.eq(archived.sha256.map(ordinary)).all()
    historical_metrics = pd.read_csv(ARCHIVE / "metrics.csv").set_index(["class_id", "model", "mode"])
    historical_pr = pd.read_csv(ARCHIVE / "pr.csv.gz")
    tables = [archived]
    cal = OUT / "calibration-predictions.csv.gz"
    if cal.exists():
        tables.append(pd.read_csv(cal))
    data = pd.concat(tables, ignore_index=True)
    assert not data.duplicated(["role", "class_id", "model", "sha256"]).any()
    data["ordinary"] = data.sha256.map(ordinary)
    data["score"] = data.score.astype("float32")
    assert np.isfinite(data.score).all() and data.score.between(0, 1).all()
    metrics, curves, frontier, by_study, leave_one = [], [], [], [], []
    for (role, label, model), group in data.groupby(["role", "class_id", "model"]):
        expected = roles[roles.role.eq(role) & roles[label].isin([0, 1])].set_index("sha256")
        assert set(expected.index) == set(group.sha256)
        expected = expected.loc[group.sha256]
        np.testing.assert_array_equal(group.target, expected[label])
        np.testing.assert_array_equal(group.study_id, expected.study_id)
        np.testing.assert_allclose(group.evaluation_weight, expected.evaluation_weight)
        assert group.threshold.nunique() == 1
        cut = group.threshold.iloc[0]
        assert (group.score.to_numpy() >= np.float32(cut)).tolist() == group.decision.tolist()
        for mode in ("raw", "weighted"):
            key = dict(role=role, class_id=label, model=model, mode=mode)
            weights = pd.Series(1., index=group.index) if mode == "raw" else group.evaluation_weight
            p, r, t = precision_recall_curve(group.target, group.score, sample_weight=weights)
            curve = pd.DataFrame(dict(**key, precision=p, recall=r, threshold=np.r_[t.astype(float), np.nan]))
            summary = measures(group, weights.to_numpy())
            metrics.append(dict(**key, threshold=cut, **summary))
            curves.append(curve)
            if role == "check":
                original = historical_metrics.loc[(label, model, mode)]
                historical_keys = [metric for metric in summary if metric in original.index]
                np.testing.assert_allclose([summary[metric] for metric in historical_keys],
                                           original[historical_keys], rtol=1e-9, equal_nan=True)
                old_pr = historical_pr[(historical_pr.class_id == label) &
                                       (historical_pr.model == model) & (historical_pr["mode"] == mode)]
                np.testing.assert_allclose(curve[["precision", "recall", "threshold"]],
                                           old_pr[["precision", "recall", "threshold"]],
                                           rtol=1e-7, equal_nan=True)
            actual = curve.iloc[:-1].assign(min_PR=np.minimum(p[:-1], r[:-1]))
            best = actual.sort_values(["min_PR", "precision", "threshold"]).iloc[-1]
            frontier.append(dict(**key, best_threshold=best.threshold, precision=best.precision,
                                 recall=best.recall, max_min_PR=best.min_PR,
                                 max_precision_at_recall_90=actual.loc[actual.recall.ge(.9), "precision"].max(),
                                 max_recall_at_precision_90=actual.loc[actual.precision.ge(.9), "recall"].max(),
                                 count_90_90=int((actual.min_PR >= .9).sum())))
            for study, part in group.groupby("study_id"):
                by_study.append(dict(**key, study_id=study, **measures(part, weights.loc[part.index].to_numpy())))
                rest = group[group.study_id.ne(study)]
                leave_one.append(dict(**key, omitted_study=study,
                                      **measures(rest, weights.loc[rest.index].to_numpy())))
    if cal.exists():
        reproduced = pd.DataFrame(metrics).query("role == 'calibration' and model != 'v3'")
        epochs = pd.read_csv(ARCHIVE / "curves.csv")
        chosen = json.loads((ARCHIVE / "selection.json").read_text())
        for (label, model), frame in epochs.groupby(["class_id", "model"]):
            best_epoch = frame.sort_values(["weighted_AP", "epoch"], ascending=[False, True]).iloc[0]
            replayed = reproduced[(reproduced.class_id == label) & (reproduced.model == model)]
            np.testing.assert_allclose(replayed.set_index("mode").loc[["raw", "weighted"], "AP"],
                                       best_epoch[["AP", "weighted_AP"]].to_numpy(dtype=float), rtol=1e-5)
        weighted = reproduced[reproduced["mode"].eq("weighted")]
        selection = weighted.loc[weighted.groupby("class_id").AP.idxmax()].set_index("class_id").model
        assert selection.to_dict() == chosen
    for name, rows in (("metrics", metrics), ("operating-points", frontier),
                       ("by-study", by_study), ("leave-one-study-out", leave_one)):
        pd.DataFrame(rows).to_csv(OUT / f"{name}.csv", index=False)
    loo = pd.DataFrame(leave_one)
    interval = loo.groupby(["role", "class_id", "model", "mode"])[["precision", "recall", "AP"]].agg(["min", "max", "count"])
    interval.columns = ["_".join(column) for column in interval.columns]
    interval.to_csv(OUT / "study-ranges.csv")
    all_curves = pd.concat(curves, ignore_index=True)
    all_curves.to_csv(OUT / "pr.csv.gz", index=False)
    for role, subset in all_curves.groupby("role"):
        fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
        for (label, mode), ax in zip(subset.groupby(["class_id", "mode"]).groups, axes.flat):
            panel = subset[(subset.class_id == label) & (subset["mode"] == mode)]
            for model, frame in panel.groupby("model"):
                actual = frame[frame.threshold.notna()]
                ax.step(actual.recall, actual.precision, where="post", lw=1.2, label=model)
            ax.axhline(.9, color="0.6", ls=":")
            ax.axvline(.9, color="0.6", ls=":")
            ax.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="Recall", ylabel="Precision", title=f"{label} · {mode}")
            ax.legend(loc="upper right")
        fig.savefig(OUT / f"pr-{role}.png", dpi=150)
        plt.close(fig)
    print("Dresden strata, roles, labels, weights, archived metrics and PR verified")


if __name__ == "__main__":
    main()
