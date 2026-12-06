"""Pick the clearest reference frames for the transitions explainer.

Renders candidate grids (pylorus, ileocaecal valve, and the study's valve
window) so a human/vision pass can choose frames where the structure is
actually visible. Output: reports/transitions/candidates_*.png
"""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

PROJECT = Path(__file__).resolve().parent.parent.parent
KVASIR = PROJECT / "datasets" / "kvasir" / "images"
FRAMES = Path("/Users/ivan/.hermes/cache/scratch/full_full")
OUT = PROJECT / "reports" / "transitions"
CELL = 150
GAP = 6
COLS = 6
FONT = "/System/Library/Fonts/Supplemental/Arial.ttf"


def sheet(items, path, title):
    rows = (len(items) + COLS - 1) // COLS
    img = Image.new("RGB", (COLS * (CELL + GAP), rows * (CELL + 22) + 28), (18, 18, 20))
    d = ImageDraw.Draw(img)
    d.text((4, 4), title, font=ImageFont.truetype(FONT, 16), fill=(230, 230, 235))
    for i, (im, tag) in enumerate(items):
        x = (i % COLS) * (CELL + GAP)
        y = 28 + (i // COLS) * (CELL + 22)
        img.paste(im.resize((CELL, CELL), Image.Resampling.LANCZOS), (x, y))
        d.text((x + 3, y + CELL + 3), tag, font=ImageFont.truetype(FONT, 13),
               fill=(180, 182, 188))
    img.save(path)
    print("wrote", path, img.size)


def kvasir(cls, n=12):
    files = sorted((KVASIR / cls).glob("*.jpg"))
    step = max(1, len(files) // n)
    picks = files[::step][:n]
    return [(Image.open(p).convert("RGB"), p.stem.split("_")[-1]) for p in picks]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sheet(kvasir("pylorus"), OUT / "candidates_pylorus.png", "Kvasir pylorus (frame #)")
    sheet(kvasir("ileocecal_valve"), OUT / "candidates_icv.png", "Kvasir ileocecal_valve (frame #)")

    # study: 0.5 s steps across the predicted boundary at 1688.5 s
    items = []
    for k in range(-14, 14):
        t = 1688.5 + k * 0.5
        idx = int(round(t * 2)) + 1
        p = FRAMES / f"{idx:05d}.jpg"
        if p.exists():
            items.append((Image.open(p).convert("RGB"), f"{t:g}"))
    sheet(items, OUT / "candidates_study_icv.png", "29-min study around 1688.5 s")


if __name__ == "__main__":
    main()
