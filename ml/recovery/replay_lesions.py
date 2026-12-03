"""Replay binary checkpoints on frozen Dresden roles without training."""
import json
from pathlib import Path

from train_binary import DEVICE, ROOT, TARGETS, model_for, np, pd, predict, threshold, torch

OUT = ROOT / "lesion-quality"
ARCHIVE = ROOT / "binary"


def main():
    roles = pd.read_csv(ROOT / "binary-roles.csv")
    assert roles.study_id.between(1, 60).all()
    assert roles.groupby("study_id").role.nunique().eq(1).all()
    manifest = pd.read_csv("datasets/galar/main/manifest.csv", usecols=["sha256", "path"])
    opened = roles[roles.role.isin(["calibration", "check"])].merge(
        manifest, validate="one_to_one"
    )
    old_rows = pd.read_csv("reports/v3/validation.csv").set_index("sha256", verify_integrity=True)
    old = np.load("reports/v3/predictions.npz")
    old_classes = json.loads(Path("reports/v3/config.json").read_text())["classes"]
    archived = pd.read_csv(ARCHIVE / "predictions.csv.gz")
    results = []
    for label in TARGETS:
        known = opened[opened[label].isin([0, 1])].assign(target=lambda d: d[label].astype(int))
        cal = known[known.role.eq("calibration")]
        check = known[known.role.eq("check")]
        for variant in ("v3", "galar224", "galar320", "joint224"):
            if variant == "v3":
                col = old_classes.index(label)
                indices = old_rows.index.get_indexer(known.sha256)
                assert (indices >= 0).all() and np.array_equal(old["target"][indices, col], known.target)
                scores = dict(zip(known.sha256, old["score"][indices, col]))
                cal_score = cal.sha256.map(scores).to_numpy()
                check_score = check.sha256.map(scores).to_numpy()
            else:
                model = model_for("yolo", 1).eval()
                model.load_state_dict(torch.load(ARCHIVE / f"{label}-{variant}.pt", map_location="cpu"))
                size = int(variant[-3:])
                cal_score = predict(model, cal, size)
                check_score = predict(model, check, size)
            cut = threshold(cal, cal_score)
            prior = archived[(archived.class_id == label) & (archived.model == variant)].set_index("sha256").loc[check.sha256]
            error = np.max(np.abs(prior.score.to_numpy() - check_score))
            flips = np.count_nonzero(prior.decision.to_numpy() != (check_score >= cut))
            print(label, variant, DEVICE, f"max_score_error={error:.9g}", f"threshold_delta={cut-prior.threshold.iloc[0]:.9g}", f"decision_flips={flips}", flush=True)
            results.append(cal.assign(class_id=label, model=variant, score=cal_score.astype("float64"),
                                      threshold=cut, decision=cal_score >= cut).drop(columns="path"))
    pd.concat(results).to_csv(OUT / "calibration-predictions.csv.gz", index=False)


if __name__ == "__main__":
    main()
