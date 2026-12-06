"""Visual explainer: how the pylorus and the ileocaecal valve actually look.

Frames were selected by eye from candidate grids (ml/demo/make_candidates.py):
  * Kvasir-Capsule reference frames are annotated by gastroenterologists, so they
    are ground truth for "this is the landmark";
  * the study frames are the model's own boundary windows.

Run from project root:  .venv/bin/python ml/demo/make_transition_sheet.py
"""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

PROJECT = Path(__file__).resolve().parent.parent.parent
KVASIR = PROJECT / "datasets" / "kvasir" / "images"
FRAMES = Path("/Users/ivan/.hermes/cache/scratch/full_full")
OUT = PROJECT / "reports" / "transitions"

FONT = "/System/Library/Fonts/Supplemental/Arial.ttf"
FONT_B = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
CELL, GAP, HEAD = 190, 10, 44
BG, FG, MUTED = (16, 16, 18), (238, 238, 240), (150, 152, 158)
ORANGE, GREEN = (196, 158, 96), (122, 183, 140)
WIDTH = 6 * (CELL + GAP) + GAP


def f(size, bold=False):
    return ImageFont.truetype(FONT_B if bold else FONT, size)


def study(t):
    idx = int(round(t * 2)) + 1
    im = Image.open(FRAMES / f"{idx:05d}.jpg").convert("RGB")
    return im.resize((CELL, CELL), Image.Resampling.LANCZOS)


def kvasir(cls, frame_no):
    files = list((KVASIR / cls).glob(f"*_{frame_no}.jpg"))
    if not files:
        raise SystemExit(f"no {cls} frame {frame_no}")
    return Image.open(files[0]).convert("RGB").resize((CELL, CELL), Image.Resampling.LANCZOS)


def row(items, title, color):
    """items: list of (image, caption, sub)"""
    h = HEAD + CELL + 40
    strip = Image.new("RGB", (WIDTH, h), BG)
    d = ImageDraw.Draw(strip)
    d.text((GAP, 6), title, font=f(17, True), fill=color)
    for i, (im, cap, sub) in enumerate(items):
        x = GAP + i * (CELL + GAP)
        strip.paste(im, (x, HEAD))
        d.text((x + 2, HEAD + CELL + 4), cap, font=f(14, True), fill=FG)
        if sub:
            d.text((x + 2, HEAD + CELL + 21), sub, font=f(12), fill=MUTED)
    return strip


def main():
    rows = []

    # ---- pylorus ---------------------------------------------------------
    rows.append(row([
        (study(255), "255 с", "желудок, жидкость"),
        (study(257), "257 с", "найден пилорус"),
        (study(259), "259 с", "уже кишка"),
        (kvasir("pylorus", 1313), "эталон", "кольцо + жёлчь"),
        (kvasir("pylorus", 2011), "эталон", "щель сфинктера"),
        (kvasir("pylorus", 9108), "эталон", "тангенциально"),
    ], "A. Желудок → тонкая кишка: ПИЛОРУС — кольцо-сфинктер, розовая гладкая слизистая", ORANGE))

    # ---- ileocaecal valve ------------------------------------------------
    rows.append(row([
        (kvasir("ileocecal_valve", 48811), "эталон", "тёмное устье, светлый край"),
        (kvasir("ileocecal_valve", 31397), "эталон", "губа клапана"),
        (kvasir("ileocecal_valve", 84325), "эталон", "папилла в слепой"),
        (study(1689.5), "1689,5 с", "светлая губа"),
        (study(1691), "1691 с", "щель клапана"),
        (study(1693), "1693 с", "слепая кишка"),
    ], "B. Тонкая кишка → толстая: ИЛЕОЦЕКАЛЬНЫЙ КЛАПАН — губа/папилла со щелью, часто в жёлчи",
        GREEN))

    # ---- what changes ----------------------------------------------------
    rows.append(row([
        (study(1680), "1680 с", "кишка: ворсинки, жёлчь"),
        (study(1689.5), "1689,5 с", "клапан: светлая губа"),
        (study(1695), "1695 с", "толстая: гаустры, коричневое"),
        (study(252), "252 с", "желудок: крупные складки"),
        (study(257), "257 с", "пилорус"),
        (study(262), "262 с", "кишка: мелкая складчатость"),
    ], "C. На что реально опирается модель: смена цвета, складок и сцены, а не один кадр",
        FG))

    notes = [
        "Пилорус: правильное кольцо или щель, вокруг — гладкая розовая слизистая желудка с крупными складками;",
        "          сразу после него складки становятся мелкими и частыми (ворсинчатыми), появляется жёлчь.",
        "Клапан: чаще виден как светлая губа/папилла с тёмной щелью, нередко в мутной жёлчи и пене;",
        "          после него — гаустры (широкие плоские складки), коричневое содержимое, капсула «кувыркается».",
        "Поэтому граница ищется по смене сцены (косинусное расстояние признаков до/после), а не по одному кадру:",
        "на этой записи клапан виден плохо, зато переход по сцене — отчётливый.",
    ]

    pad = 14
    h = sum(r.height + 12 for r in rows) + 26 * len(notes) + 30
    sheet = Image.new("RGB", (WIDTH, h), BG)
    d = ImageDraw.Draw(sheet)
    y = 0
    for strip in rows:
        sheet.paste(strip, (0, y))
        y += strip.height + 12
    y += 6
    for line in notes:
        d.text((GAP, y), line, font=f(13), fill=MUTED)
        y += 22

    path = OUT / "transitions.png"
    sheet.save(path, optimize=True)
    print("wrote", path, sheet.size)


if __name__ == "__main__":
    main()
