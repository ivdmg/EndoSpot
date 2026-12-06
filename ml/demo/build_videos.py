"""Build the 2 demo videos and precompute per-frame model predictions.

Assembles real Kvasir-Capsule held-out frames into ~3-min MP4s, runs the trained
6-class model on every frame, and writes episodes.json / frames.json for the web app.

Run from project root:  .venv/bin/python ml/demo/build_videos.py
"""
import csv
import json
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, "ml/kvasir_cls")
from dataset import CLASSES as CLASSES6, build_model, device, get_transforms  # noqa: E402

# Overridden from the checkpoint after loading: the model now has a `stomach`
# class, and the label list must come from the weights, not from the module.
CLASSES = list(CLASSES6)
CONTEXT_CLASSES = {"normal_clean_mucosa", "stomach"}

PROJECT = Path(__file__).resolve().parent.parent.parent
IMG = PROJECT / "datasets" / "kvasir" / "images"
MEDIA = PROJECT / "web" / "media"
DATA = PROJECT / "web" / "data"
# The validated 6-class findings model. The 7-class gastric variant exists
# (models/kvasir_cls/gi7_best.pt) but does not transfer from Galar to Kvasir;
# see reports/kvasir_cls_gi7/RESULTS.md.
WEIGHTS = PROJECT / "models" / "kvasir_cls" / "best.pt"

# Two demo videos (held-out Kvasir split_1 recordings) + one study that starts
# before the pylorus, so the timeline can show the stomach -> small bowel transition.
DEMOS = [
    {"id": "bleeding", "video_id": "d369e4f163df4aba",
     "title": "Кровотечение в тонкой кишке", "target_sec": 175},
    {"id": "erosion", "video_id": "eb0203196e284797",
     "title": "Эрозия слизистой тонкой кишки", "target_sec": 150},
    {"id": "segments", "video_id": "dac1e27f7e4d4ef5",
     "title": "Желудок → тонкая кишка: без ложных находок", "target_sec": 150},
]
CONF = 0.5       # min confidence for a frame to count as a finding
MAX_GAP_MS = 6000    # merge same-class episodes separated by <= this gap
MIN_EPISODE_MS = 0  # keep short single-frame findings (per architecture spec)
NAMES_RU = {
    "normal_clean_mucosa": "Нормальная чистая слизистая", "bleeding": "Кровотечение",
    "polyp": "Полип", "ulcer": "Язва", "erosion": "Эрозия", "angiectasia": "Ангиоэктазия",
    "stomach": "Желудок",
}


def kvasir_frames(video_id):
    """Held-out frames of one study plus its annotated landmark frames.

    Pylorus / ileocecal-valve frames are not part of the 6-class pathology set at
    all (they were dropped before training), so adding them keeps the demo honest
    while giving the timeline its real segment transitions.
    """
    rows, seen = [], set()
    for r in csv.DictReader((PROJECT / "datasets" / "kvasir" / "mvp6_test.csv").open()):
        fn = r["filename"]
        if fn.startswith(("SEE-AI__", "KID__", "AIIMS__", "WCEBleedGen__")):
            continue
        if fn.split("_")[0] != video_id:
            continue
        frame = int(fn.rsplit("_", 1)[1].split(".")[0])
        rows.append((frame, fn, r["class_id"]))
        seen.add(fn)
    index = PROJECT / "datasets" / "derived" / "frame_index.csv"
    for r in csv.DictReader(index.open()):
        if r["video_id"] != video_id or r["class_id"] not in ("pylorus", "ileocecal_valve"):
            continue
        if r["filename"] in seen:
            continue
        rows.append((int(r["frame_number"]), r["filename"], r["class_id"]))
    rows.sort()
    return rows


def build_mp4(frames, out_path, fps):
    tmp = Path(tempfile.mkdtemp())
    try:
        for i, (_, fn, _) in enumerate(frames):
            src = next(iter(IMG.glob(f"*/{fn}")), None)
            if src is None:
                continue
            shutil.copy(src, tmp / f"{i:05d}.jpg")
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps),
               "-i", str(tmp / "%05d.jpg"), "-c:v", "libx264", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", str(out_path)]
        subprocess.run(cmd, check=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _smooth_classes(per_frame, half=3):
    """Majority filter over ±half frames to remove per-frame flicker."""
    from collections import Counter
    classes = [c for _, c, _ in per_frame]
    n = len(classes)
    out = []
    for i in range(n):
        lo, hi = max(0, i - half), min(n, i + half + 1)
        out.append(Counter(classes[lo:hi]).most_common(1)[0][0])
    return out


def merge_episodes(per_frame, fps):
    """Smooth flicker, then merge consecutive same-class findings into episodes."""
    ms = lambda idx: int(round(idx * 1000 / fps))
    sm = _smooth_classes(per_frame)
    confs = [cf for _, _, cf in per_frame]
    episodes, cur = [], None
    for i, (idx, _cls, _cf) in enumerate(per_frame):
        cls = sm[i]
        t = ms(idx)
        if cls not in CONTEXT_CLASSES:
            if cur and cur["class_id"] == cls:
                cur["end_ms"] = t
                if confs[i] >= cur["_peak_conf"]:
                    cur["_peak_conf"] = confs[i]
                    cur["peak_ms"] = t
            else:
                if cur:
                    episodes.append(cur)
                cur = dict(class_id=cls, start_ms=t, end_ms=t, peak_ms=t,
                           _peak_conf=confs[i])
        else:
            if cur:
                episodes.append(cur)
                cur = None
    if cur:
        episodes.append(cur)

    out = []
    for e in episodes:
        if e["end_ms"] - e["start_ms"] < MIN_EPISODE_MS:
            continue
        out.append(dict(
            id=f"ep{len(out):02d}", class_id=e["class_id"],
            name_ru=NAMES_RU.get(e["class_id"], e["class_id"]),
            start_ms=e["start_ms"], end_ms=e["end_ms"], peak_ms=e["peak_ms"],
            score=round(e["_peak_conf"], 3),
            duration_ms=e["end_ms"] - e["start_ms"],
        ))
    return out


def main():
    MEDIA.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(WEIGHTS, map_location="cpu")
    global CLASSES
    CLASSES = list(ckpt["classes"])
    model = build_model(ckpt["arch"], num_classes=len(CLASSES))
    model.load_state_dict(ckpt["state_dict"])
    dev = device()
    model.to(dev).eval()
    tf = get_transforms(False, ckpt.get("size", 224))

    manifest = []
    frames_out = {}
    for demo in DEMOS:
        frames = kvasir_frames(demo["video_id"])
        n = len(frames)
        fps = max(2.0, round(n / demo["target_sec"], 1))
        print(f"{demo['id']}: {n} frames, fps={fps} -> ~{n/fps:.0f}s", flush=True)
        build_mp4(frames, MEDIA / f"{demo['id']}.mp4", fps)

        # per-frame model inference (batched)
        per_frame = []
        prev_cls = None
        with torch.no_grad():
            batch = []
            for i, (_, fn, _) in enumerate(frames):
                src = next(iter(IMG.glob(f"*/{fn}")), None)
                if src is None:
                    per_frame.append((i, "normal_clean_mucosa", 0.0)); continue
                batch.append((i, src))
                if len(batch) == 32:
                    per_frame.extend(_predict(model, tf, dev, batch))
                    batch = []
            if batch:
                per_frame.extend(_predict(model, tf, dev, batch))

        eps = merge_episodes(per_frame, fps)
        # save a peak-frame thumbnail per episode (robust in the web modal)
        for ep in eps:
            peak_idx = min(n - 1, max(0, int(round(ep["peak_ms"] * fps / 1000))))
            _, pfn, _ = frames[peak_idx]
            psrc = next(iter(IMG.glob(f"*/{pfn}")), None)
            if psrc:
                thumb_name = f"thumb_{demo['id']}_{ep['id']}.jpg"
                shutil.copy(psrc, MEDIA / thumb_name)
                ep["thumb"] = f"/media/{thumb_name}"
        # frame-strip thumbnails (evenly spaced frames across the video)
        N_STRIP = 48
        strip = []
        for k in range(N_STRIP):
            fi = min(n - 1, int(round(k / N_STRIP * n)))
            sf = frames[fi][1]
            ssrc = next(iter(IMG.glob(f"*/{sf}")), None)
            if ssrc:
                sname = f"strip_{demo['id']}_{k:02d}.jpg"
                shutil.copy(ssrc, MEDIA / sname)
                strip.append(f"/media/{sname}")
        hist = defaultdict(int)
        for _, cls, _ in per_frame:
            hist[cls] += 1
        print(f"  predictions: {dict(hist)}")
        print(f"  episodes: {[(e['class_id'], e['start_ms'], e['end_ms']) for e in eps]}")

        manifest.append(dict(id=demo["id"], title=demo["title"],
                             video_id=demo["video_id"], duration_ms=int(n * 1000 / fps),
                             fps=fps, n_frames=n, episodes=eps, strip=strip))
        frames_out[demo["id"]] = [dict(t=int(round(idx * 1000 / fps)),
                                       class_id=cls, conf=round(float(c), 3))
                                  for idx, cls, c in per_frame]

    (DATA / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    (DATA / "frames.json").write_text(json.dumps(frames_out, ensure_ascii=False))
    print("wrote", DATA / "manifest.json", "and", DATA / "frames.json")


def _predict(model, tf, dev, batch):
    imgs = [Image.open(p).convert("RGB") for _, p in batch]
    x = torch.stack([tf(im) for im in imgs]).to(dev)
    probs = model(x).softmax(1).cpu().numpy()
    out = []
    for (i, _), row in zip(batch, probs):
        k = int(row.argmax())
        out.append((i, CLASSES[k], float(row[k])))
    return out


if __name__ == "__main__":
    main()
