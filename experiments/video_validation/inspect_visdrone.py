"""Inspect the official VID validation archive without changing prior experiments."""
from pathlib import Path
from collections import Counter, defaultdict
import argparse
import hashlib
import io
import json
import zipfile
from PIL import Image

parser = argparse.ArgumentParser()
parser.add_argument("archive", type=Path)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=True)

with zipfile.ZipFile(args.archive) as archive:
    bad = archive.testzip()
    if bad:
        raise RuntimeError(f"ZIP checksum failure: {bad}")
    names = archive.namelist()
    clips = defaultdict(list)
    for name in names:
        if "/sequences/" in name and name.lower().endswith((".jpg", ".jpeg")):
            clips[Path(name).parent.name].append(name)
    if not clips:
        raise RuntimeError("No sequence images found")
    annotations = {
        Path(name).stem: name for name in names
        if "/annotations/" in name and name.endswith(".txt")
    }
    summaries = []
    for clip in sorted(clips):
        images = sorted(clips[clip])
        image_ids = {int(Path(name).stem) for name in images}
        if clip not in annotations:
            raise RuntimeError(f"Missing annotations: {clip}")
        rows = []
        counts = Counter()
        for line in archive.read(annotations[clip]).decode("utf-8-sig").splitlines():
            if not line.strip():
                continue
            fields = line.strip().rstrip(",").split(",")
            if len(fields) != 10:
                raise RuntimeError(f"Unexpected annotation columns: {clip}: {line}")
            values = [float(value) for value in fields]
            if int(values[0]) not in image_ids:
                raise RuntimeError(f"Annotation references missing frame: {clip}")
            if values[4] < 0 or values[5] < 0:
                raise RuntimeError(f"Negative box dimensions: {clip}")
            rows.append(values)
            counts[int(values[7])] += 1
        with Image.open(io.BytesIO(archive.read(images[0]))) as image:
            image.load()
            size = list(image.size)
        summaries.append({
            "clip": clip, "frames": len(images), "first_frame": min(image_ids),
            "last_frame": max(image_ids),
            "contiguous_frame_ids": sorted(image_ids) == list(range(min(image_ids), max(image_ids) + 1)),
            "first_frame_width_height": size,
            "annotation_rows": len(rows), "category_row_counts": dict(counts),
            "validity_flag_counts": dict(Counter(int(row[6]) for row in rows)),
        })

    # Select by filename, before running a detector or looking at accuracy.
    first = sorted(clips)[0]
    selected = clips[first] + [annotations[first]]
    root = args.output / "pilot"
    for name in selected:
        if name == annotations[first]:
            dest = root / "annotations" / Path(name).name
        else:
            dest = root / "sequences" / first / Path(name).name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(archive.read(name))

    metadata_names = [n for n in names if n.lower().endswith((".ini", ".json", ".md", ".pdf"))]
    with args.archive.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    report = {
        "archive": str(args.archive.resolve()),
        "archive_bytes": args.archive.stat().st_size,
        "archive_sha256": digest,
        "source": "https://github.com/VisDrone/VisDrone-Dataset#task-2-object-detection-in-videos",
        "official_download_file_id": "1xuG7Z3IhVfGGKMe3Yj6RnrFHqo_d2a1B",
        "zip_crc": "passed", "clip_count": len(clips),
        "total_frames": sum(len(items) for items in clips.values()),
        "clips": summaries,
        "pilot_clip": first, "pilot_root": str(root.resolve()),
        "pilot_selection": "lexicographically first clip, selected before model evaluation",
        "metadata_files": metadata_names,
        "native_fps": None,
        "note": "Dataset inspection only. No inference, mAP, timing or original-FPS claim. Official ignore flags/regions must be respected. Class mapping proposal is not an evaluated result.",
    }
    (args.output / "inspection.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
