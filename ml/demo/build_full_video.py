"""Build the 4th demo study from a FULL continuous Kvasir-Capsule recording.

Unlike the stitched demos, this one keeps the original video: a real customer-like
recording with a continuous stomach -> pylorus -> small bowel transition. Frames are
sampled at --fps for inference only; the player streams the full video.

Run from project root:
    .venv/bin/python ml/demo/build_full_video.py \
        --video-id d626f4f4a5ac4785 --id full \
        --title "Полное исследование: язва тонкой кишки" --fps 2
"""
import argparse
import json
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torchvision
from PIL import Image

PROJECT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT / "ml" / "organ"))
from boundaries import pick_boundary  # noqa: E402
from gate import label_stomach, drop_gastric_episodes  # noqa: E402
from tertiles import split_small_bowel  # noqa: E402

MEDIA = PROJECT / "web" / "media"
DATA = PROJECT / "web" / "data"
RAW = PROJECT / "datasets" / "raw" / "videos"
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

P_CLASSES = ["normal_clean_mucosa", "bleeding", "polyp", "ulcer", "erosion", "angiectasia"]
# Classes that are context, not findings: they close an episode and never open one.
CONTEXT_CLASSES = {"normal_clean_mucosa", "stomach"}
P_NAMES_RU = {
    "normal_clean_mucosa": "Нормальная чистая слизистая", "bleeding": "Кровотечение",
    "polyp": "Полип", "ulcer": "Язва", "erosion": "Эрозия", "angiectasia": "Ангиоэктазия",
    "stomach": "Желудок",
}
SEGMENTS_RU = {"stomach": "Желудок", "small_bowel": "Тонкая кишка",
               "colon": "Толстая кишка"}
BOUNDARY_RU = {"pylorus": "Пилорус", "ileocecal_valve": "Илеоцекальный клапан"}


def ffprobe(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries",
         "format=duration:stream=codec_name,pix_fmt,r_frame_rate,avg_frame_rate,width,height",
         "-of", "json", str(path)], capture_output=True, text=True, check=True).stdout
    info = json.loads(out)
    st = info["streams"][0]
    rate = st.get("avg_frame_rate") or st.get("r_frame_rate") or "0/1"
    num, den = (rate.split("/") + ["1"])[:2]
    fps = float(num) / float(den or 1)
    return dict(duration=float(info["format"]["duration"]), fps=fps,
                codec=st.get("codec_name"), pix_fmt=st.get("pix_fmt"),
                width=st["width"], height=st["height"])


def build_model(weights):
    ckpt = torch.load(weights, map_location="cpu")
    m = torchvision.models.resnet50(weights=None)
    m.fc = torch.nn.Linear(m.fc.in_features, len(ckpt["classes"]))
    m.load_state_dict(ckpt["state_dict"])
    m.eval()
    return m, ckpt


def transform(size):
    from torchvision import transforms as T
    return T.Compose([T.Resize((size, size)), T.ToTensor(), T.Normalize(MEAN, STD)])


def predict(model, paths, dev, tf, want_feats=False, batch=32):
    feats = []
    if want_feats:
        handle = model.fc.register_forward_hook(
            lambda mod, inp, out: feats.append(inp[0].detach().float().cpu()))
    probs = []
    with torch.no_grad():
        for i in range(0, len(paths), batch):
            x = torch.stack([tf(Image.open(p).convert("RGB"))
                             for p in paths[i:i + batch]]).to(dev)
            probs.extend(model(x).softmax(1).cpu().numpy())
    if want_feats:
        handle.remove()
        return np.array(probs), torch.cat(feats).numpy().reshape(len(paths), -1)
    return np.array(probs)


def merge_episodes(per_frame, fps):
    classes = [c for _, c, _ in per_frame]
    confs = [cf for _, _, cf in per_frame]
    n, half = len(classes), 3
    sm = []
    for i in range(n):
        lo, hi = max(0, i - half), min(n, i + half + 1)
        sm.append(Counter(classes[lo:hi]).most_common(1)[0][0])
    ms = lambda idx: int(round(idx * 1000 / fps))  # noqa: E731
    episodes, cur = [], None
    for i, (_, _, _) in enumerate(per_frame):
        cls, t, cf = sm[i], ms(i), confs[i]
        if cls not in CONTEXT_CLASSES:
            if cur and cur["class_id"] == cls:
                cur["end_ms"] = t
                if cf >= cur["_peak"]:
                    cur["_peak"], cur["peak_ms"] = cf, t
            else:
                if cur:
                    episodes.append(cur)
                cur = dict(class_id=cls, start_ms=t, end_ms=t, peak_ms=t, _peak=cf)
        elif cur:
            episodes.append(cur)
            cur = None
    if cur:
        episodes.append(cur)
    out = []
    for e in episodes:
        out.append(dict(id=f"ep{len(out):02d}", class_id=e["class_id"],
                        name_ru=P_NAMES_RU.get(e["class_id"], e["class_id"]),
                        start_ms=e["start_ms"], end_ms=e["end_ms"],
                        peak_ms=e["peak_ms"], score=round(e["_peak"], 3),
                        duration_ms=e["end_ms"] - e["start_ms"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video-id", required=True)
    ap.add_argument("--id", required=True)
    ap.add_argument("--title", required=True)
    ap.add_argument("--fps", type=float, default=2.0)
    ap.add_argument("--weights", type=Path,
                    default=PROJECT / "models" / "kvasir_cls" / "best.pt")
    ap.add_argument("--min-episode-ms", type=int, default=1500)
    ap.add_argument("--merge-gap-ms", type=int, default=6000)
    args = ap.parse_args()

    src = RAW / f"{args.video_id}.mp4"
    if not src.exists():
        raise SystemExit(f"missing full video: {src}")
    web_video = MEDIA / f"{args.id}.mp4"
    info = ffprobe(src)
    print("source:", info, flush=True)

    if not web_video.exists():
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src),
                        "-c", "copy", "-movflags", "+faststart", str(web_video)],
                       check=True)
        out = ffprobe(web_video)
        if out["codec"] != "h264":
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src),
                            "-c:v", "libx264", "-crf", "23", "-pix_fmt", "yuv420p",
                            "-movflags", "+faststart", str(web_video)], check=True)
        print("web video:", ffprobe(web_video), flush=True)

    frames_dir = Path("/Users/ivan/.hermes/cache/scratch") / f"full_{args.id}"
    if not frames_dir.exists() or not any(frames_dir.glob("*.jpg")):
        frames_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src),
                        "-vf", f"fps={args.fps}", "-q:v", "2",
                        str(frames_dir / "%05d.jpg")], check=True)
    paths = sorted(frames_dir.glob("*.jpg"))
    n = len(paths)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"frames={n} at {args.fps} fps, duration={info['duration']:.1f}s", flush=True)

    p_model, p_ck = build_model(args.weights)
    p_model.to(dev)
    tf = transform(p_ck.get("size", 224))
    probs = predict(p_model, paths, dev, tf)
    classes = [p_ck["classes"][int(np.argmax(p))] for p in probs]
    confs = [float(p.max()) for p in probs]
    per_frame = list(zip(range(n), classes, confs))
    raw_episodes = merge_episodes(per_frame, args.fps)

    # aggregate flicker: merge same-class gaps, drop sub-second blips
    merged = []
    for ep in raw_episodes:
        if (merged and merged[-1]["class_id"] == ep["class_id"]
                and ep["start_ms"] - merged[-1]["end_ms"] <= args.merge_gap_ms):
            prev = merged[-1]
            prev["end_ms"] = max(prev["end_ms"], ep["end_ms"])
            if ep["score"] > prev["score"]:
                prev["score"], prev["peak_ms"] = ep["score"], ep["peak_ms"]
        else:
            merged.append(dict(ep))
    episodes = [e for e in merged
                if e["end_ms"] - e["start_ms"] >= args.min_episode_ms]
    for i, ep in enumerate(episodes):
        ep["id"] = f"ep{i:02d}"
        ep["duration_ms"] = ep["end_ms"] - ep["start_ms"]
    print("findings:", dict(Counter(classes)),
          f"raw episodes={len(raw_episodes)} kept={len(episodes)}", flush=True)

    for old in MEDIA.glob(f"thumb_{args.id}_ep*.jpg"):
        old.unlink()
    for ep in episodes:
        idx = min(n - 1, max(0, int(round(ep["peak_ms"] / 1000 * args.fps))))
        thumb = MEDIA / f"thumb_{args.id}_{ep['id']}.jpg"
        shutil.copy(paths[idx], thumb)
        ep["thumb"] = f"/media/{thumb.name}"

    strip = []
    N_STRIP = 48
    for k in range(N_STRIP):
        fi = min(n - 1, int(round(k / N_STRIP * n)))
        name = f"strip_{args.id}_{k:02d}.jpg"
        shutil.copy(paths[fi], MEDIA / name)
        strip.append(f"/media/{name}")

    o_model, o_ck = build_model(PROJECT / "models" / "organ" / "best.pt")
    o_model.to(dev)
    otf = transform(o_ck.get("size", 224))
    oprobs, feats = predict(o_model, paths, dev, otf, want_feats=True)
    boundaries = []
    for kind in ("pylorus", "ileocecal_valve"):
        k, conf, _ = pick_boundary(oprobs[:, o_ck["classes"].index(kind)], feats, kind)
        if k is None:
            continue
        boundaries.append(dict(kind=kind, name_ru=BOUNDARY_RU[kind],
                               t_ms=int(round(k * 1000 / args.fps)),
                               frame=int(round(k * info["fps"] / args.fps)),
                               conf=round(conf, 3)))
    boundaries.sort(key=lambda b: b["t_ms"])

    dur_ms = int(round(info["duration"] * 1000))
    cuts = [0] + [b["t_ms"] for b in boundaries] + [dur_ms]
    kinds = ["stomach", "small_bowel", "colon"][:len(cuts) - 1]
    if not boundaries:
        cuts, kinds = [0, dur_ms], ["small_bowel"]
    segments = []
    for kind, start, end in zip(kinds, cuts[:-1], cuts[1:]):
        if end - start < 1:
            continue
        segments.append(dict(id=kind, name_ru=SEGMENTS_RU[kind],
                             start_ms=int(start), end_ms=int(end)))

    # Small bowel -> three tertiles by transit time (Lewis-score style). The
    # boundaries are the pylorus and the ileocaecal valve, both from the
    # landmark model; without both, the segment stays whole.
    segments = split_small_bowel(segments, boundaries)
    segments = label_stomach(segments)

    # Small-bowel capsule does not score gastric findings (Lewis starts at the
    # duodenum): drop them instead of reporting gastric folds as bleeding.
    episodes, suppressed = drop_gastric_episodes(episodes, segments)
    if suppressed:
        print(f"gastric findings suppressed: {suppressed}", flush=True)

    entry = dict(id=args.id, title=args.title, video_id=args.video_id,
                 duration_ms=dur_ms, fps=round(info["fps"], 2),
                 n_frames=int(round(info["duration"] * info["fps"])),
                 episodes=episodes, strip=strip, segments=segments,
                 boundaries=boundaries)
    if suppressed:
        entry["gastric_note"] = "Находки в желудке не показаны: отдел транзитный."
    manifest_path = DATA / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest = [s for s in manifest if s["id"] != args.id] + [entry]
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                             encoding="utf-8")
    frames_path = DATA / "frames.json"
    frames = json.loads(frames_path.read_text(encoding="utf-8"))
    frames[args.id] = [dict(t=int(round(i * 1000 / args.fps)),
                            class_id=classes[i], conf=round(confs[i], 3))
                       for i in range(n)]
    frames_path.write_text(json.dumps(frames, ensure_ascii=False), encoding="utf-8")

    print("segments:", [(s["id"], s["start_ms"], s["end_ms"]) for s in segments])
    print("boundaries:", [(b["kind"], b["t_ms"], b["conf"]) for b in boundaries])
    print("episodes:", len(episodes), "duration_ms:", dur_ms)

    organ_meta = json.loads((PROJECT / "datasets" / "organ" / "dataset.json")
                            .read_text(encoding="utf-8"))
    gt = organ_meta["landmarks"].get(args.video_id, {})
    for kind, key in (("pylorus", "pylorus"), ("ileocecal_valve", "icv")):
        if not gt.get(key):
            continue
        gt_ms = int(round(0.5 * (gt[key][0] + gt[key][1]) / info["fps"] * 1000))
        hit = next((b for b in boundaries if b["kind"] == kind), None)
        print(f"GT {kind} @ {gt_ms}ms | predicted "
              f"{hit['t_ms'] if hit else 'NOT DETECTED'}")


if __name__ == "__main__":
    main()
