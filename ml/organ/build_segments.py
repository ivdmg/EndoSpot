"""Attach model-predicted GI segments to the demo manifest.

The demo MP4s are assembled from Kvasir-Capsule held-out frames plus the annotated
landmark frames of the same studies (those frames belong to classes the 6-class
pathology model never trained on). For every demo we

  1. run the landmark model frame by frame and keep the penultimate features,
  2. score each candidate boundary as smoothed landmark probability x scene-change,
  3. keep the best pylorus (first 60%) and ileocecal valve (last 15%),
  4. cut the timeline into stomach -> small bowel -> colon.

Run from project root AFTER ml/demo/build_videos.py:
    .venv/bin/python ml/organ/build_segments.py
"""
import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from boundaries import pick_boundary
from gate import drop_gastric_episodes, label_stomach
from tertiles import split_small_bowel
from dataset import CLASSES, build_model, device, get_transforms

PROJECT = Path(__file__).resolve().parent.parent.parent
DATA = PROJECT / "web" / "data"
TEST_CSV = PROJECT / "datasets" / "kvasir" / "mvp6_test.csv"
INDEX = PROJECT / "datasets" / "derived" / "frame_index.csv"
WEIGHTS = PROJECT / "models" / "organ" / "best.pt"
SEGMENTS_RU = {"stomach": "Желудок", "small_bowel": "Тонкая кишка",
               "colon": "Толстая кишка"}
BOUNDARY_RU = {"pylorus": "Пилорус", "ileocecal_valve": "Илеоцекальный клапан"}


def kvasir_frames(video_id):
    """Same frame list/order as ml/demo/build_videos.py (test frames + landmarks)."""
    rows, seen = [], set()
    for r in csv.DictReader(TEST_CSV.open()):
        fn = r["filename"]
        if fn.startswith(("SEE-AI__", "KID__", "AIIMS__", "WCEBleedGen__")):
            continue
        if fn.split("_")[0] != video_id:
            continue
        frame = int(fn.rsplit("_", 1)[1].split(".")[0])
        rows.append((frame, fn))
        seen.add(fn)
    for r in csv.DictReader(INDEX.open()):
        if r["video_id"] != video_id or r["class_id"] not in ("pylorus", "ileocecal_valve"):
            continue
        if r["filename"] in seen:
            continue
        rows.append((int(r["frame_number"]), r["filename"]))
    rows.sort()
    return rows


def main():
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    organ_meta = json.loads((PROJECT / "datasets" / "organ" / "dataset.json")
                            .read_text(encoding="utf-8"))
    landmarks = organ_meta["landmarks"]
    ckpt = torch.load(WEIGHTS, map_location="cpu")
    model = build_model(ckpt["arch"], num_classes=len(ckpt["classes"]))
    model.load_state_dict(ckpt["state_dict"])
    dev = device()
    model.to(dev).eval()
    tf = get_transforms(False, ckpt.get("size", 224))

    lookup = {}
    for p in (PROJECT / "datasets" / "kvasir" / "images").glob("*/*.jpg"):
        lookup[p.name] = p

    for study in manifest:
        frames = kvasir_frames(study["video_id"])
        paths = [lookup[fn] for _, fn in frames if fn in lookup]
        frames = frames[:len(paths)]
        fps = study["fps"]

        feats = []
        handle = model.fc.register_forward_hook(
            lambda mod, inp, out: feats.append(inp[0].detach().float().cpu()))
        probs = []
        with torch.no_grad():
            for start in range(0, len(paths), 32):
                x = torch.stack([tf(Image.open(p).convert("RGB"))
                                 for p in paths[start:start + 32]]).to(dev)
                probs.extend(model(x).softmax(1).cpu().numpy())
        handle.remove()
        probs = np.array(probs)
        feat_arr = torch.cat(feats).numpy().reshape(len(paths), -1)

        times = np.array([i * 1000.0 / fps for i in range(len(frames))])
        numbers = np.array([f for f, _ in frames])
        boundaries = []
        for kind in ("pylorus", "ileocecal_valve"):
            k, conf, _score = pick_boundary(probs[:, CLASSES.index(kind)],
                                            feat_arr, kind)
            if k is None:
                continue
            boundaries.append(dict(kind=kind, name_ru=BOUNDARY_RU[kind],
                                   t_ms=int(round(times[k])),
                                   frame=int(numbers[k]), conf=round(conf, 3)))
        boundaries.sort(key=lambda b: b["t_ms"])

        dur = study["duration_ms"]
        cuts = [0] + [b["t_ms"] for b in boundaries] + [dur]
        kinds = ["stomach", "small_bowel", "colon"][:len(cuts) - 1]
        if not boundaries:
            cuts, kinds = [0, dur], ["small_bowel"]
        segments = []
        for kind, start, end in zip(kinds, cuts[:-1], cuts[1:]):
            if end - start < 1:
                continue
            segments.append(dict(id=kind, name_ru=SEGMENTS_RU[kind],
                                 start_ms=int(start), end_ms=int(end)))
        # small bowel -> proximal / middle / distal tertile (Lewis-score style)
        segments = split_small_bowel(segments, boundaries)
        segments = label_stomach(segments)
        # small-bowel capsule does not score gastric findings: drop them, and
        # say so, instead of letting gastric folds look like bleeding.
        study["episodes"], suppressed = drop_gastric_episodes(study["episodes"], segments)
        if suppressed:
            print(f"   gastric findings suppressed: {suppressed}")
            study["gastric_note"] = "Находки в желудке не показаны: отдел транзитный."

        study["segments"] = segments
        study["boundaries"] = boundaries
        print(f"{study['id']}: {len(frames)} frames -> "
              f"{[(s['id'], s['start_ms'], s['end_ms']) for s in segments]}")
        for b in boundaries:
            print(f"   {b['kind']} @ {b['t_ms']}ms frame={b['frame']} conf={b['conf']}")

        # ground-truth check against the annotated window centre (not shown in UI)
        gt = landmarks.get(study["video_id"], {})
        for kind, key in (("pylorus", "pylorus"), ("ileocecal_valve", "icv")):
            if not gt.get(key):
                continue
            center = 0.5 * (gt[key][0] + gt[key][1])
            idx = next((i for i, (num, _) in enumerate(frames) if num >= center), None)
            if idx is None:
                continue
            gt_ms = int(round(idx * 1000.0 / fps))
            hit = next((b for b in boundaries if b["kind"] == kind), None)
            if hit:
                print(f"   GT {kind} @ {gt_ms}ms | predicted @ {hit['t_ms']}ms "
                      f"| error {abs(hit['t_ms'] - gt_ms)}ms")
            else:
                print(f"   GT {kind} @ {gt_ms}ms | NOT DETECTED")

    (DATA / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", DATA / "manifest.json")


if __name__ == "__main__":
    main()
