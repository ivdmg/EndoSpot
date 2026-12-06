"""Compare the full-study predictions before/after the 7-class model.

Answers the only question that matters for the demo: did the gastric false
positives go away without losing the real small-bowel findings?

Reads two snapshots of web/data (frames.json + manifest.json) and prints/writes
per-segment class shares, the gastric "finding" budget, and which episodes
survived, appeared or disappeared.

Run from project root:
    .venv/bin/python ml/demo/compare_full.py \
        --before reports/kvasir_cls_gi7/baseline/frames_before.json \
        --after web/data/frames.json \
        --manifest-before reports/kvasir_cls_gi7/baseline/manifest_before.json \
        --manifest-after web/data/manifest.json --study full
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent.parent
OUT = PROJECT / "reports" / "kvasir_cls_gi7"
CONTEXT = {"normal_clean_mucosa", "stomach"}


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def segment_of(segments, t_ms):
    for seg in segments:
        if seg["start_ms"] <= t_ms < seg["end_ms"]:
            return seg
    return segments[-1] if segments else None


def shares(rows, segments, key="class_id"):
    out = defaultdict(Counter)
    for row in rows:
        seg = segment_of(segments, row["t"])
        out[seg["id"] if seg else "?"][row[key]] += 1
    return out


def fmt_shares(counter, total):
    return ", ".join(f"{k} {v} ({v / max(1, total):.0%})"
                     for k, v in counter.most_common())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--before", required=True)
    ap.add_argument("--after", required=True)
    ap.add_argument("--manifest-before", required=True)
    ap.add_argument("--manifest-after", required=True)
    ap.add_argument("--study", default="full")
    args = ap.parse_args()

    before = load(args.before)[args.study]
    after = load(args.after)[args.study]
    man_b = {s["id"]: s for s in load(args.manifest_before)}[args.study]
    man_a = {s["id"]: s for s in load(args.manifest_after)}[args.study]
    segments = man_a["segments"]

    lines = [f"# Полное исследование: до и после правки ({args.study})", "",
             "Покадровые предсказания одинаковы намеренно: модель находок не "
             "менялась. Изменился уровень эпизодов — находки внутри желудочного "
             "сегмента больше не показываются (капсула тонкой кишки проходит "
             "желудок транзитом, шкала Lewis начинается с двенадцатиперстной).", "",
             "Отделы — из нового манифеста (пилорус/илеоцекальный клапан + тертили).", ""]
    sb, sa = shares(before, segments), shares(after, segments)
    for seg in segments:
        sid = seg["id"]
        b, a = sb.get(sid, Counter()), sa.get(sid, Counter())
        tb, ta = sum(b.values()), sum(a.values())
        lines += [f"## {seg['name_ru']} ({sid})",
                  f"- кадров: {tb}", f"- было: {fmt_shares(b, tb) or '—'}",
                  f"- стало: {fmt_shares(a, ta) or '—'}"]
        flagged_b = sum(v for k, v in b.items() if k not in CONTEXT)
        flagged_a = sum(v for k, v in a.items() if k not in CONTEXT)
        lines += [f"- кадров с находкой: было {flagged_b} "
                  f"({flagged_b / max(1, tb):.1%}), стало {flagged_a} "
                  f"({flagged_a / max(1, ta):.1%})", ""]

    eps_b = {e["id"]: e for e in man_b["episodes"]}
    eps_a = {e["id"]: e for e in man_a["episodes"]}
    lines += ["## Эпизоды", "",
              f"Было {len(eps_b)}, стало {len(eps_a)}.", ""]
    for label, eps in (("было", man_b["episodes"]), ("стало", man_a["episodes"])):
        lines.append(f"**{label}:** " + "; ".join(
            f"{e['class_id']} {e['start_ms'] // 1000}–{e['end_ms'] // 1000}с "
            f"({e['score']:.2f})" for e in eps) if eps else f"**{label}:** —")
        lines.append("")

    # overlap of finding types inside the small bowel only
    seg_by_id = {s["id"]: s for s in segments}
    def in_sb(ep):
        seg = segment_of(segments, ep["start_ms"])
        return seg is not None and seg["id"].startswith("sb_")

    sb_b = [e for e in man_b["episodes"] if in_sb(e)]
    sb_a = [e for e in man_a["episodes"] if in_sb(e)]
    lines += [f"В тонкой кишке: было {len(sb_b)}, стало {len(sb_a)}.", ""]

    text = "\n".join(lines)
    print(text)
    (OUT / "full_video_comparison.md").write_text(text, encoding="utf-8")
    print("wrote", OUT / "full_video_comparison.md")


if __name__ == "__main__":
    main()
