"""Split the small-bowel segment into the three tertiles used in clinical reports.

Lewis score (and the ESGE/ECCO scoring guidance) divides the small bowel into
three equal parts by capsule transit time from the first duodenal image to the
first caecal image. Endoscopists localise a finding as proximal / mid / distal
small bowel, and that localisation decides whether a deep enteroscopy is done
anterograde or retrograde — so the tertiles are a working clinical unit, not a
decoration.

The capsule gives no position, so the tertiles are derived from the detected
pylorus and ileocaecal valve and the recording time between them. Boundaries
are named honestly in the UI ("проксимальная треть"), never as "jejunum" or
"ileum": the two are visually contiguous and no public label set separates them.

Both builders (short stitched demos and the full continuous study) call this, so
the segments come out identical in shape and naming.
"""

TERTILES = ("sb_proximal", "sb_middle", "sb_distal")
TERTILE_RU = {
    "sb_proximal": "Тонкая кишка · проксимальная треть",
    "sb_middle": "Тонкая кишка · средняя треть",
    "sb_distal": "Тонкая кишка · дистальная треть",
}
TERTILE_SHORT_RU = {
    "sb_proximal": "Проксимальная треть",
    "sb_middle": "Средняя треть",
    "sb_distal": "Дистальная треть",
}
MIN_SPAN_MS = 60_000  # shorter than a minute is not worth splitting


def split_small_bowel(segments, boundaries):
    """Return a new segment list with `small_bowel` replaced by three tertiles.

    Falls back to the input when the small bowel is absent, too short, or when
    either anchor was not detected — a wrong split is worse than no split.
    """
    by_kind = {b["kind"]: b for b in (boundaries or [])}
    out = []
    for seg in segments:
        if seg["id"] != "small_bowel":
            out.append(dict(seg))
            continue
        start, end = int(seg["start_ms"]), int(seg["end_ms"])
        pyl = by_kind.get("pylorus")
        icv = by_kind.get("ileocecal_valve")
        lo = int(pyl["t_ms"]) if pyl else start
        hi = int(icv["t_ms"]) if icv else end
        lo, hi = max(start, lo), min(end, hi)
        if not (pyl and icv) or hi - lo < MIN_SPAN_MS:
            out.append(dict(seg))
            continue
        span = hi - lo
        cuts = [lo, lo + span / 3, lo + 2 * span / 3, hi]
        for i, key in enumerate(TERTILES):
            a, b = int(round(cuts[i])), int(round(cuts[i + 1]))
            if b - a < 1:
                continue
            out.append(dict(id=key, name_ru=TERTILE_RU[key], short_ru=TERTILE_SHORT_RU[key],
                            start_ms=a, end_ms=b, parent="small_bowel"))
    return out
