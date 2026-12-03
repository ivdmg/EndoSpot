"""Freeze Galar development roles and summarize checkpoint exposure."""
from itertools import combinations
from pathlib import Path

import pandas as pd

OUT = Path("reports/recovery")
TARGETS = ("ulcer", "angiectasia")


def freeze():
    data = pd.read_csv("datasets/galar/main/manifest.csv")
    assert data.study_id.between(1, 60).all()
    assert data.groupby("study_id").split.nunique().max() == 1
    assert data.sha256.is_unique
    held = data[data.split == "validation"]
    groups = sorted(held.study_id.unique())

    def rank(ids):
        calibration = held.study_id.isin(ids)
        counts = [held.loc[mask & held[c].eq(y), "study_id"].nunique()
                  for c in TARGETS for y in (0, 1) for mask in (calibration, ~calibration)]
        return (min(counts), counts[3],
                sum(min(a,b) for a,b in zip(counts[::2],counts[1::2])),
                min(int((mask & held[c].eq(1)).sum())
                    for c in TARGETS for mask in (calibration, ~calibration)))

    calibration = max(combinations(groups, len(groups)//2), key=rank)
    data["role"] = data.split.map({"train":"train","validation":"check"})
    data.loc[data.study_id.isin(calibration), "role"] = "calibration"
    assert data.groupby("study_id").role.nunique().max() == 1
    data[["sha256","study_id","frame","role","evaluation_weight",*TARGETS]].to_csv(
        OUT/"binary-roles.csv",index=False)
    records = []
    for role, frame in data.groupby("role"):
        for label in TARGETS:
            for value in (0,1):
                subset=frame[frame[label].eq(value)]
                records.append([role,label,value,len(subset),subset.study_id.nunique()])
    support=pd.DataFrame(records,columns=["role","class_id","target","frames","studies"])
    assert support.studies.min() > 0
    support.to_csv(OUT/"binary-support.csv",index=False)


def checkpoint_exposure(draws, checkpoint_step, class_id):
    """Prefix audit. Draws carries step, slot, sha256, group, source and target."""
    selected = draws[draws.step <= checkpoint_step].copy()
    episodes = pd.read_csv(OUT/"galar-episodes.csv")
    for row in episodes[episodes.class_id.eq(class_id)].itertuples():
        mask = (selected.study_id.eq(row.study_id) & selected.target.eq(1)
                & selected.frame.between(row.first_frame,row.last_frame))
        selected.loc[mask,"episode_id"] = f"{row.study_id}/{row.episode}"
    return selected


if __name__ == "__main__":
    freeze()
