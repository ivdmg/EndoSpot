"""Quick contact sheets for candidate full studies: pylorus and ileocaecal valve.

Uses the Kvasir-Capsule annotation windows as the search area and extracts frames
with ffmpeg, so we can look at the actual transitions before adding a study to
the demo.

Run from project root:  .venv/bin/python ml/demo/inspect_candidates.py
"""
import json
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

PROJECT = Path(__file__).resolve().parent.parent.parent
RAW = PROJECT / "datasets" / "raw" / "videos"
OUT = PROJECT / "reports" / "transitions"
TMP = Path("/Users/ivan/.hermes/cache/scratch/cand")
FONT = "/System/Library/Fonts/Supplemental/Arial.ttf"
CELL, GAP = 336, 4
STUDIES = ["5e59c7fdb16c4228", "64440803f87b4843"]


def meta_landmarks():
    meta = json.loads((PROJECT / "datasets" / "derived" / "sources" / "metadata.json")
                      .read_text(encoding="utf-8"))
    out = {}
    for vid, rec in meta.items():
        pyl = icv = None
        for s in rec["segments"].values():
            n = s["metadata"]["name"].lower()
            seen = s["seen"]
            if n.startswith("pylorus"):
                pyl = (min(a for a, _ in seen), max(b for _, b in seen))
            elif n.startswith("ileocecal"):
                icv = (min(a for a, _ in seen), max(b for _, b in seen))
        if pyl and icv:
            out[vid] = dict(pyl=pyl, icv=icv)
    return out


def grab(video, t0, t1, fps, tag):
    d = TMP / tag
    d.mkdir(parents=True, exist_ok=True)
    for f in d.glob("*.jpg"):
        f.unlink()
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{t0}", "-t", f"{t1 - t0}",
                    "-i", str(video), "-vf", f"fps={fps}", "-q:v", "3",
                    str(d / "%04d.jpg")], check=True)
    return sorted(d.glob("*.jpg")), d


def sheet(name, rows):
    """rows: list of (title, [(path, caption)])"""
    cols = max(len(r[1]) for r in rows)
    w = cols * (CELL + GAP) + GAP
    h = len(rows) * (CELL + 40) + 30
    img = Image.new("RGB", (w, h), (16, 16, 18))
    d = ImageDraw.Draw(img)
    d.text((4, 6), name, font=ImageFont.truetype(FONT, 16), fill=(235, 235, 240))
    y = 30
    for title, items in rows:
        d.text((4, y), title, font=ImageFont.truetype(FONT, 14), fill=(170, 172, 180))
        y += 18
        for i, (p, cap) in enumerate(items):
            x = GAP + i * (CELL + GAP)
            im = Image.open(p).convert("RGB").resize((CELL, CELL), Image.Resampling.LANCZOS)
            img.paste(im, (x, y))
            d.text((x + 2, y + CELL + 2), cap, font=ImageFont.truetype(FONT, 12),
                   fill=(200, 200, 205))
        y += CELL + 26
    path = OUT / f"cand_{name}.png"
    img.save(path)
    print("wrote", path, img.size)


def main():
    lm = meta_landmarks()
    for vid in STUDIES:
        video = RAW / f"{vid}.mp4"
        if not video.exists():
            print("skip", vid)
            continue
        L = lm[vid]
        fps = 30.0
        p0 = L["pyl"][0] / fps
        i0 = L["icv"][0] / fps
        pyl, _ = grab(video, max(0, p0 - 4), p0 + 5, 1.0, f"{vid}_pyl")
        icv, _ = grab(video, max(0, i0 - 4), i0 + 20, 0.5, f"{vid}_icv")
        rows = [
            (f"пилорус ~{p0:.0f} с", [(p, f"{p0 - 4 + i:.0f} с") for i, p in enumerate(pyl)]),
            (f"клапан ~{i0:.0f} с", [(p, f"{i0 - 4 + i * 2:.0f} с") for i, p in enumerate(icv)]),
        ]
        sheet(vid, rows)


if __name__ == "__main__":
    main()
