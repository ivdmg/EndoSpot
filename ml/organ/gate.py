"""Clinical gate: a small-bowel capsule study does not assess the stomach.

Why this is not a hack, but the way capsule reports are written
--------------------------------------------------------------
PillCam SB / Olympus EndoCapsule studies are scored from the first duodenal
image to the caecum: the Lewis score (ESGE/ECCO) starts at the duodenum, and the
report records the gastric transit time, not gastric findings. The stomach is a
transit organ for a small-bowel capsule, and its folds, foam, bile and food
residue are exactly what a small-bowel pathology classifier has never seen.

Measured on this project's 29-minute study: 48.8% of gastric frames were called
a finding by the 6-class model, with 0.94 confidence, while a visual review of
the frames found folds, foam, bile and food residue only (no blood, no clot).

An attempt to learn the stomach instead (`ml/kvasir_cls/train_gi7.py`) reached
95.4% on held-out Galar gastric frames but only 3.7% on this Kvasir study: the
Galar -> Kvasir appearance gap is bigger than the class is worth. So the shipped
demo keeps the validated 6-class findings model untouched and drops findings
inside the gastric segment, which keeps every small-bowel episode bit-identical
to the previously saved results.

Trade-off, stated honestly: a true gastric lesion in a small-bowel capsule study
would not be reported. That is the same limitation the clinical score has, and
the UI labels the segment "Желудок · транзит" so the reader knows it.
"""

STOMACH_LABEL = "Желудок"
STOMACH_NOTE = ("Капсула тонкой кишки проходит желудок транзитом: находки в нём "
                "не оцениваются (шкала Lewis начинается с двенадцатиперстной кишки).")


def label_stomach(segments):
    """Give the gastric segment an explicit transit label for the timeline."""
    for seg in segments:
        if seg.get("id") == "stomach":
            seg["name_ru"] = "Желудок"
            seg["short_ru"] = STOMACH_LABEL
    return segments


def drop_gastric_episodes(episodes, segments):
    """Remove findings whose peak falls inside the gastric segment.

    Returns (episodes, suppressed_count). Episode ids are renumbered so the
    list stays consistent with thumbnails and the UI.
    """
    span = next(((s["start_ms"], s["end_ms"]) for s in segments
                 if s.get("id") == "stomach"), None)
    if span is None:
        return episodes, 0
    lo, hi = span
    kept = [e for e in episodes if not (lo <= e.get("peak_ms", e["start_ms"]) < hi)]
    for i, ep in enumerate(kept):
        ep["id"] = f"ep{i:02d}"
    return kept, len(episodes) - len(kept)
