"""Build data/processed/columbia_manifest.csv from the Columbia Gaze Data Set.

Usage (from the project root):
    python -m scripts.prepare_columbia [DATASET_ROOT] [--glasses FILE] [--out FILE]
"""
import argparse
import csv
import logging
import re
from collections import Counter
from pathlib import Path
from typing import NamedTuple

from PIL import Image
from PIL.ExifTags import IFD, Base

from facemeasure.config import PROJECT_ROOT

log = logging.getLogger("prepare_columbia")

DEFAULT_ROOT = PROJECT_ROOT / "data" / "raw" / "Columbia Gaze Data Set"
DEFAULT_GLASSES = PROJECT_ROOT / "data" / "annotations" / "columbia_glasses.txt"
DEFAULT_OUT = PROJECT_ROOT / "data" / "processed" / "columbia_manifest.csv"

FILENAME_RE = re.compile(r"^(\d{4})_2m_(-?\d+)P_(-?\d+)V_(-?\d+)H\.jpg$")
SUBJECT_RE = re.compile(r"^\d{4}$")
EXIF_UNIT_INCH = 2
MM_PER_INCH = 25.4
INCLUDED_FOCAL_MM = 85

EXPECTED_IMAGES = 5880
EXPECTED_SUBJECTS = 56
EXPECTED_PER_SUBJECT = 105
EXPECTED_SIZE = (5184, 3456)
EXPECTED_FOCAL_COUNTS = {85: 5748}

COLUMNS = [
    "image_id", "path", "subject", "head_pose_deg", "gaze_v_deg", "gaze_h_deg",
    "focal_mm", "focal_px", "width", "height", "glasses", "included", "exclude_reason",
]


class NameInfo(NamedTuple):
    subject: str
    head_pose_deg: int
    gaze_v_deg: int
    gaze_h_deg: int


class ImageMeta(NamedTuple):
    focal_mm: float
    focal_px: float
    width: int
    height: int


def parse_filename(name: str) -> NameInfo:
    m = FILENAME_RE.match(name)
    if m is None:
        raise ValueError(f"file name does not match {FILENAME_RE.pattern}: {name!r}")
    subject, pose, gaze_v, gaze_h = m.groups()
    return NameInfo(subject, int(pose), int(gaze_v), int(gaze_h))


def focal_length_px(focal_mm: float, focal_plane_x_res: float, resolution_unit: int) -> float:
    """Focal length in pixels; EXIF FocalPlaneXResolution must be in pixels per inch (unit 2)."""
    if resolution_unit != EXIF_UNIT_INCH:
        raise ValueError(f"FocalPlaneResolutionUnit must be {EXIF_UNIT_INCH} (inches), got {resolution_unit}")
    return focal_mm * focal_plane_x_res / MM_PER_INCH


def parse_glasses_list(text: str) -> set[str]:
    """Subject ids from the glasses file; `#` starts a comment, blank lines are ignored."""
    ids = set()
    for lineno, line in enumerate(text.splitlines(), 1):
        entry = line.split("#", 1)[0].strip()
        if not entry:
            continue
        if not SUBJECT_RE.match(entry):
            raise ValueError(f"line {lineno}: expected a 4-digit subject id, got {entry!r}")
        ids.add(entry)
    return ids


def read_image_meta(path: Path) -> ImageMeta:
    with Image.open(path) as im:
        exif = im.getexif().get_ifd(IFD.Exif)
        width, height = im.size
    try:
        focal_mm = float(exif[Base.FocalLength])
        x_res = float(exif[Base.FocalPlaneXResolution])
        unit = int(exif[Base.FocalPlaneResolutionUnit])
    except KeyError as e:
        raise ValueError(f"{path}: missing EXIF tag {Base(e.args[0]).name}") from None
    try:
        return ImageMeta(focal_mm, focal_length_px(focal_mm, x_res, unit), width, height)
    except ValueError as e:
        raise ValueError(f"{path}: {e}") from None


def list_images(root: Path) -> list[Path]:
    """JPGs in the subject folders under `root`; anything else is skipped with a warning."""
    images = []
    for entry in sorted(root.iterdir()):
        if not entry.is_dir():
            log.warning("skipping non-folder entry %s", entry.relative_to(root))
            continue
        for f in sorted(entry.iterdir()):
            if f.is_file() and f.suffix.lower() == ".jpg":
                images.append(f)
            else:
                log.warning("skipping non-JPG %s", f.relative_to(root))
    return images


def build_row(path: Path, root: Path, glasses: set[str]) -> dict:
    info = parse_filename(path.name)
    meta = read_image_meta(path)
    included = meta.focal_mm == INCLUDED_FOCAL_MM
    return {
        "image_id": path.stem,
        "path": path.relative_to(root).as_posix(),
        "subject": info.subject,
        "head_pose_deg": info.head_pose_deg,
        "gaze_v_deg": info.gaze_v_deg,
        "gaze_h_deg": info.gaze_h_deg,
        "focal_mm": meta.focal_mm,
        "focal_px": round(meta.focal_px, 3),
        "width": meta.width,
        "height": meta.height,
        "glasses": info.subject in glasses,
        "included": included,
        "exclude_reason": "" if included else "focal",
    }


def _check(label: str, actual, expected) -> None:
    status = "OK" if actual == expected else f"MISMATCH (expected {expected})"
    print(f"  {label}: {actual}  {status}")


def integrity_report(rows: list[dict]) -> None:
    per_subject = Counter(r["subject"] for r in rows)
    sizes = Counter((r["width"], r["height"]) for r in rows)
    focals = Counter(r["focal_mm"] for r in rows)

    print("Integrity report")
    _check("total images", len(rows), EXPECTED_IMAGES)
    _check("subjects", len(per_subject), EXPECTED_SUBJECTS)
    odd = {s: n for s, n in sorted(per_subject.items()) if n != EXPECTED_PER_SUBJECT}
    _check("subjects without exactly 105 images", odd or "none", "none")
    _check("image sizes", dict(sizes), {EXPECTED_SIZE: len(rows)})
    print(f"  focal lengths (mm -> images): {dict(sorted(focals.items()))}")
    for mm, n in EXPECTED_FOCAL_COUNTS.items():
        _check(f"{mm} mm images", focals.get(mm, 0), n)
    print(f"  included: {sum(r['included'] for r in rows)}, "
          f"with glasses: {sum(r['glasses'] for r in rows)} images / "
          f"{len({r['subject'] for r in rows if r['glasses']})} subjects")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", nargs="?", type=Path, default=DEFAULT_ROOT, help="dataset root (subject folders)")
    parser.add_argument("--glasses", type=Path, default=DEFAULT_GLASSES)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    glasses = parse_glasses_list(args.glasses.read_text())
    if not glasses:
        log.warning("%s lists no subjects: every image gets glasses=False", args.glasses)

    rows = [build_row(p, args.root, glasses) for p in list_images(args.root)]

    unknown = glasses - {r["subject"] for r in rows}
    if unknown:
        log.warning("glasses list has subjects not in the dataset: %s", ", ".join(sorted(unknown)))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {args.out}")
    integrity_report(rows)


if __name__ == "__main__":
    main()
