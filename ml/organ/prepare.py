"""Build the GI-segment (organ) frame dataset from Kvasir-Capsule annotations.

Kvasir-Capsule annotates two anatomical landmarks per study — Pylorus and
Ileocecal valve — with exact frame ranges (datasets/derived/sources/metadata.json).
Because frames are sequential inside one capsule study, every labelled frame can
be assigned to a GI segment from its frame number alone:

    frame <  pylorus          -> stomach   (oesophagus + stomach)
    pylorus <= frame <  ICV   -> small_bowel
    frame >= ICV              -> colon

Frames that are themselves landmark frames (pylorus / ileocecal_valve image
classes) keep a dedicated label so the model can learn to fire exactly on the
transition; the timeline then snaps segment boundaries to those detections.

Splits are grouped by video_id — frames of one study never straddle two splits.
Three studies are reserved for the web demo and excluded from train/val/test.

Run from project root:  .venv/bin/python ml/organ/prepare.py
"""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent.parent
KVASIR = PROJECT / "datasets" / "kvasir"
IMG = KVASIR / "images"
INDEX = PROJECT / "datasets" / "derived" / "frame_index.csv"
META = PROJECT / "datasets" / "derived" / "sources" / "metadata.json"
OUT = PROJECT / "datasets" / "organ"

CLASSES = ["stomach", "small_bowel", "colon", "pylorus", "ileocecal_valve"]
CLASS_RU = {
    "stomach": "Желудок",
    "small_bowel": "Тонкая кишка",
    "colon": "Толстая кишка",
    "pylorus": "Пилорус",
    "ileocecal_valve": "Илеоцекальный клапан",
}

# Held out for the web demo (never used for fitting or for reported metrics).
DEMO_VIDEOS = {"d369e4f163df4aba", "eb0203196e284797", "dac1e27f7e4d4ef5"}
SEED = 20261206
N_TEST, N_VAL = 9, 4


def load_landmarks():
    meta = json.loads(META.read_text(encoding="utf-8"))
    out = {}
    for vid, rec in meta.items():
        pyl, icv = [], []
        for seg in rec.get("segments", {}).values():
            name = seg["metadata"]["name"].lower()
            if name.startswith("pylorus"):
                pyl.extend(seg["seen"])
            elif name.startswith("ileocecal"):
                icv.extend(seg["seen"])
        if not pyl:
            continue
        out[vid] = {
            "pylorus": (min(a for a, _ in pyl), max(b for _, b in pyl)),
            "icv": (min(a for a, _ in icv), max(b for _, b in icv)) if icv else None,
        }
    return out


def organ_label(video_id, frame, pts, class_id):
    if class_id == "pylorus":
        return "pylorus"
    if class_id == "ileocecal_valve":
        return "ileocecal_valve"
    pyl = pts["pylorus"]
    icv = pts["icv"]
    if frame <= pyl[1]:
        return "stomach"
    if icv is not None and frame >= icv[0]:
        return "colon"
    return "small_bowel"


def split_videos(landmarks):
    """Video-level split, stratified by 'reaches the colon' (pylorus+ICV present)."""
    import random
    rng = random.Random(SEED)
    colon = sorted(v for v in landmarks if landmarks[v]["icv"] is not None
                   and v not in DEMO_VIDEOS)
    small = sorted(v for v in landmarks if landmarks[v]["icv"] is None
                   and v not in DEMO_VIDEOS)
    rng.shuffle(colon)
    rng.shuffle(small)
    test = colon[:7] + small[:2]
    val = colon[7:10] + small[2:3]
    train = colon[10:] + small[3:]
    return train, val, test


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    landmarks = load_landmarks()
    train_v, val_v, test_v = split_videos(landmarks)
    assign = {}
    for split, vids in (("train", train_v), ("val", val_v), ("test", test_v)):
        for v in vids:
            assign[v] = split
    for v in DEMO_VIDEOS:
        assign[v] = "demo"
    print(f"videos: train={len(train_v)} val={len(val_v)} test={len(test_v)} "
          f"demo={len(DEMO_VIDEOS)}")

    rows, missing = [], 0
    for r in csv.DictReader(INDEX.open()):
        if r["source"] != "Kvasir-Capsule":
            continue
        vid = r["video_id"]
        if vid not in landmarks:
            continue
        split = assign.get(vid)
        if split is None:
            continue
        path = IMG / r["class_id"] / r["filename"]
        if not path.exists():
            missing += 1
            continue
        rows.append(dict(
            filename=r["filename"], class_id=r["class_id"], video_id=vid,
            frame_number=int(r["frame_number"]), split=split,
            organ=organ_label(vid, int(r["frame_number"]), landmarks[vid],
                              r["class_id"]),
        ))
    if missing:
        print(f"WARNING: {missing} indexed frames missing on disk")

    per_split = defaultdict(Counter)
    per_video = defaultdict(Counter)
    for r in rows:
        per_split[r["split"]][r["organ"]] += 1
        per_video[r["video_id"]][r["organ"]] += 1

    for split in ("train", "val", "test", "demo"):
        c = per_split[split]
        total = sum(c.values())
        print(f"\n[{split}] {total} frames")
        for cls in CLASSES:
            print(f"  {cls:16s} {c[cls]:6d}  {100 * c[cls] / max(1, total):5.1f}%")

    with (OUT / "all.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["filename", "class_id", "video_id",
                                           "frame_number", "split", "organ"])
        w.writeheader()
        w.writerows(rows)
    for split in ("train", "val", "test", "demo"):
        with (OUT / f"{split}.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["filename", "class_id", "video_id",
                                               "frame_number", "organ"])
            w.writeheader()
            for r in rows:
                if r["split"] == split:
                    w.writerow({k: r[k] for k in w.fieldnames})

    report = {
        "classes": CLASSES, "class_ru": CLASS_RU,
        "videos": {"train": train_v, "val": val_v, "test": test_v,
                   "demo": sorted(DEMO_VIDEOS)},
        "frames": {s: dict(per_split[s]) for s in per_split},
        "per_video": {v: dict(per_video[v]) for v in per_video},
        "landmarks": landmarks,
    }
    (OUT / "dataset.json").write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                       encoding="utf-8")
    print(f"\nwrote {OUT/'all.csv'} and dataset.json")


if __name__ == "__main__":
    main()
