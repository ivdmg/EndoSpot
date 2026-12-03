"""Build the offline Dresden review bundle and its separate private key."""
import csv
import gzip
import hashlib
import json
import random
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RECOVERY = ROOT / "reports/recovery"
DATA = ROOT / "datasets/galar"
OUT = RECOVERY / "lesion-quality"
BINARY = RECOVERY / "binary"
SEED = 20261128
TARGETS = ("ulcer", "angiectasia")


def rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="") as stream:
        yield from csv.DictReader(stream)


def key(row):
    return int(row["study_id"]), int(row["frame"])


def inputs():
    frames = {}
    for folder in ("prepared", "main"):
        for row in rows(DATA / folder / "manifest.csv"):
            study, frame = key(row)
            if study <= 60 and (ROOT / row["path"]).is_file():
                frames[study, frame] = row
    steps = {int(r["study_id"]): int(r["nominal_frame_step"])
             for r in rows(RECOVERY / "galar-timeline.csv")}
    windows = {}
    for study, frame in sorted(frames):
        window = [(study, frame + offset * steps[study]) for offset in range(-2, 3)]
        if any(neighbor in frames for neighbor in (window[1], window[3])):
            windows[study, frame] = window
    return frames, windows


def select(frames, windows):
    rng = random.Random(SEED)
    selection = json.loads((BINARY / "selection.json").read_text())
    main = {key(r) for r in rows(DATA / "main/manifest.csv")}
    errors = defaultdict(dict)
    for row in rows(BINARY / "predictions.csv.gz"):
        target = row["class_id"]
        if target not in selection or row["model"] != selection[target] or row["source"] != "Galar":
            continue
        case = key(row)
        if case not in windows:
            continue
        assert int(frames[case][target]) == int(row["target"])
        assert frames[case]["sha256"] == row["sha256"]
        if row["decision"] == "True" and row["target"] == "0" and row["ordinary"] == "True":
            errors[target, "ordinary_fp"][case] = row
        if row["decision"] == "False" and row["target"] == "1":
            errors[target, "fn"][case] = row

    chosen = []
    for target in TARGETS:
        used = set()
        pools = defaultdict(dict)
        for case in sorted(main & windows.keys()):
            value = frames[case][target]
            if value in ("0", "1"):
                pools["random_positive" if value == "1" else "random_negative"][case] = {}
        for row in rows(RECOVERY / "galar-local-transitions.csv"):
            if row["class_id"] != target:
                continue
            study = int(row["study_id"])
            rising = row["left_value"] == "0" and row["right_value"] == "1"
            falling = row["left_value"] == "1" and row["right_value"] == "0"
            if rising or falling:
                case = study, int(row["right_frame"] if rising else row["left_frame"])
                if case in windows:
                    pools["onset" if rising else "offset"][case] = row
        for row in rows(RECOVERY / "galar-episodes.csv"):
            case = int(row["study_id"]), int(row["first_frame"])
            if row["class_id"] == target and int(row["positive_csv_rows"]) <= 5 and case in windows:
                if frames[case][target] == "1":
                    pools["small_candidate"][case] = row

        pools.update({kind: errors[target, kind] for kind in ("ordinary_fp", "fn")})
        for kind, count in (("small_candidate", 4), ("onset", 4), ("offset", 4),
                            ("ordinary_fp", 6), ("fn", 6),
                            ("random_positive", 8), ("random_negative", 8)):
            groups = defaultdict(list)
            for case in sorted(pools[kind]):
                groups[case[0]].append(case)
            studies = sorted(groups)
            rng.shuffle(studies)
            for group in groups.values():
                rng.shuffle(group)
            selected = 0
            while studies and selected < count:
                for study in studies[:]:
                    group = groups[study]
                    while group:
                        case = group.pop()
                        context = {frames[case]["pixel_sha256"]}
                        if context.isdisjoint(used):
                            chosen.append((target, kind, case, pools[kind][case]))
                            used.update(context)
                            selected += 1
                            break
                    if not group:
                        studies.remove(study)
                    if selected == count:
                        break
            print(target, kind, len(pools[kind]), selected)
    rng.shuffle(chosen)
    return chosen


def build():
    frames, windows = inputs()
    chosen = select(frames, windows)
    template = (OUT / "panel-template.html").read_text()
    public, private, provenance = [], [], []
    package = OUT / "expert"
    images = package / "frames"
    images.mkdir(parents=True, exist_ok=True)
    for sequence, (target, stratum, case, evidence) in enumerate(chosen, 1):
        case_id = f"D{sequence:03}"
        files = []
        for offset, neighbor in enumerate(windows[case], -2):
            if neighbor not in frames:
                files.append(None)
                provenance.append(dict(case_id=case_id, offset=offset, file="",
                                       study_id=neighbor[0], frame=neighbor[1]))
                continue
            row = frames[neighbor]
            name = f"frames/{case_id}_{offset + 2}.png"
            source = ROOT / row["path"]
            contents = source.read_bytes()
            assert hashlib.sha256(contents).hexdigest() == row["sha256"]
            (package / name).write_bytes(contents)
            files.append(name)
            provenance.append(dict(case_id=case_id, offset=offset, file=name,
                                   **{field: row[field] for field in
                                      ("study_id", "frame", "source_label_member", "member",
                                       "path", "sha256", "pixel_sha256")},
                                   source_label=row[target]))
        public.append(dict(case_id=case_id, target=target, frames=files))
        center = frames[case]
        private.append(dict(case_id=case_id, target=target, stratum=stratum, study_id=case[0],
                            frame=case[1], split=center["split"], source_label=center[target],
                            **{k: evidence.get(k, "") for k in
                               ("role", "model", "score", "threshold", "decision",
                                "left_frame", "right_frame", "episode")}))
    (package / "panel.html").write_text(template.replace("__CASES__", json.dumps(public)))
    (package / "manifest.json").write_text(json.dumps(public, indent=2) + "\n")
    missing = {(int(r["study_id"]), int(r["frame"])) for r in provenance if not r["file"]}
    indexed = {key(r): r for r in rows(DATA / "main/archive_inventory.csv") if key(r) in missing}
    blocks = {r["archive_id"]: r for r in rows(DATA / "main/release_availability.csv")}
    for row in provenance:
        if row["file"]:
            continue
        entry = indexed.get(key(row))
        row["context_status"] = "not_materialized" if entry else "not_indexed"
        if entry:
            row.update({field: entry[field] for field in ("archive_id", "member", "size", "crc32")})
            row["archive"] = blocks[entry["archive_id"]]["archive"]
            row["archive_md5"] = blocks[entry["archive_id"]]["archive_md5"]
    print("Context:", Counter(r.get("context_status", "included") for r in provenance))
    for name, records in (("manifest-private.csv", private), ("frame-provenance-private.csv", provenance)):
        with (OUT / name).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in records for k in row)))
            writer.writeheader()
            writer.writerows(records)
    paths = [package / "panel.html", package / "manifest.json", package / "Инструкция.md"]
    paths.extend(package / name for case in public for name in case["frames"] if name)
    with zipfile.ZipFile(OUT / "Dresden-expert.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for path in paths:
            archive.write(path, path.relative_to(package))
    print(Counter((row["target"], row["stratum"]) for row in private))


if __name__ == "__main__":
    build()
