"""Synthetic faces with known PD: data/synthetic/SERIES/truth.csv is the recipe, images/ is rendered from it.

Usage (from the project root; Blender setup is in data/synthetic/README.md):
    python -m scripts.synthetic.generate clean            # render the images missing for the rows of truth.csv
    python -m scripts.synthetic.generate clean --new 10   # add 10 random faces to the table and render them

`clean` is a frontal face in a studio, `mixed` varies everything a phone photo does. The images of `mixed` are made in
two steps: Blender writes renders/, then `degrade` turns them into the JPEG files of images/.
"""
import argparse
import csv
import json
import os
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from facemeasure.config import PROJECT_ROOT

from .degrade import degrade

SYNTHETIC = PROJECT_ROOT / "data" / "synthetic"
BLENDER_SCRIPT = Path(__file__).with_name("blender_render.py")
STEAM_BLENDER = Path.home() / ".steam/steam/steamapps/common/Blender/blender"
ADULT_PD_MM = (52, 76)

SHAPE = ("head_width", "head_height", "head_fat", "nose_width", "nose_length", "nose_bridge_width", "nose_tip")
# Left out because they cover an eye: bob01, bob02, braid01, short03.
HAIR = {
    "female": ("long01", "ponytail01", "afro01"),
    "male": ("short01", "short02", "short04", "afro01", "none"),
}
CLOTHES = {
    "female": ("female_casualsuit01", "female_casualsuit02", "female_elegantsuit01"),
    "male": (*(f"male_casualsuit{i:02d}" for i in range(1, 7)), "male_elegantsuit01", "male_worksuit01"),
}
ENVIRONMENTS = ("city", "courtyard", "forest", "interior", "night", "studio", "sunrise", "sunset")
PHOTO_SIZES = ((3024, 4032), (2448, 3264), (1920, 2560), (1440, 1920))
FULL_FRAME_DIAGONAL_MM = 43.27

TEXT_COLUMNS = ("image_id", "race", "gender", "age", "iris_color", "eyebrows", "eyelashes", "hair", "clothes",
                "environment")
INT_COLUMNS = ("seed", "width", "height", "jpeg_quality")
TRUTH = ("pd_mm", "iris_mm", "focal_px",
         *(f"iris_{side}_{name}_px" for side in "rl" for name in ("x", "y", "diameter")))


def clean_params(seed: int) -> dict:
    """Changing this function changes the face behind a seed; faces already in a truth.csv are not affected."""
    rng = np.random.default_rng(seed)
    race = ("african", "asian", "caucasian")[seed % 3]
    params = {
        "image_id": f"clean/{seed:04d}", "seed": seed, "race": race, "gender": ("female", "male")[seed // 3 % 2],
        "age": ("young", "middleage", "old")[rng.choice(3, p=(0.5, 0.35, 0.15))],
        "head_scale": float(rng.uniform(0.97, 1.15)), "eye_shift_mm": float(rng.uniform(-1.5, 3)),
    }
    params |= dict(zip(SHAPE, rng.uniform(-0.6, 0.6, len(SHAPE)).tolist()))
    colors = ("dark_brown", "brown") + (("hazel", "green", "blue", "grey") if race == "caucasian" else ())
    return params | {
        "weight": float(rng.uniform(0.35, 0.7)), "iris_color": str(rng.choice(colors)),
        "eyebrows": f"eyebrow{rng.integers(1, 13):03d}", "eyelashes": f"eyelashes{rng.integers(1, 5):02d}",
        "pupil_size": float(rng.uniform(0.25, 0.45)), "distance_mm": 1000.0,
    }


def mixed_params(seed: int) -> dict:
    """The face of `clean_params` with the same seed, in random conditions."""
    rng = np.random.default_rng([seed, 1])
    face = clean_params(seed)
    distance_mm = float(250 * (1200 / 250) ** (rng.uniform() ** 1.3))  # half of the photos are closer than 0.5 m
    width, height = PHOTO_SIZES[rng.choice(len(PHOTO_SIZES), p=(0.4, 0.25, 0.2, 0.15))]
    focal_35mm = rng.uniform(22, 30 if distance_mm < 600 else 52)
    light_kelvin = float(rng.uniform(2700, 7000))
    return face | {
        "image_id": f"mixed/{seed:04d}", "distance_mm": distance_mm,
        "yaw_deg": float(np.clip(rng.normal(0, 5), -20, 20)), "pitch_deg": float(np.clip(rng.normal(0, 5), -20, 20)),
        "roll_deg": float(np.clip(rng.normal(0, 4), -20, 20)),
        "hair": str(rng.choice(HAIR[face["gender"]])), "clothes": str(rng.choice(CLOTHES[face["gender"]])),
        "width": width, "height": height,
        "focal_px": float(focal_35mm / FULL_FRAME_DIAGONAL_MM * np.hypot(width, height)),
        "face_x": float(rng.uniform(0.42, 0.58)), "face_y": float(rng.uniform(0.38, 0.5)),
        "environment": str(rng.choice(ENVIRONMENTS)), "environment_deg": float(rng.uniform(0, 360)),
        "light_azimuth_deg": float(rng.uniform(-80, 80)), "light_elevation_deg": float(rng.uniform(-5, 60)),
        "light_watts": float(np.exp(rng.uniform(np.log(1), np.log(30)))), "light_size_m": float(rng.uniform(0.2, 1.5)),
        "light_kelvin": light_kelvin, "exposure_ev": float(rng.uniform(-1, 0.7)),
        # Squares: mostly weak, sometimes strong.
        "blur_px": float(2 * rng.uniform() ** 2), "noise": float(15 * rng.uniform() ** 2),
        "warmth": float(rng.uniform(0.92, 1.08)), "jpeg_quality": int(rng.integers(40, 98)),
    }


SERIES = {"clean": clean_params, "mixed": mixed_params}


def image_path(face: dict) -> Path:
    series, name = face["image_id"].split("/")
    return SYNTHETIC / series / "images" / f"{name}.{'jpg' if 'jpeg_quality' in face else 'png'}"


def render_path(face: dict) -> Path:
    """The Blender output; for series without `degrade` it is the image itself."""
    if "jpeg_quality" not in face:
        return image_path(face)
    series, name = face["image_id"].split("/")
    return SYNTHETIC / series / "renders" / f"{name}.png"


def read_truth(series: str) -> list[dict]:
    path = SYNTHETIC / series / "truth.csv"
    if not path.is_file():
        return []
    with path.open(newline="") as f:
        return [{k: v if k in TEXT_COLUMNS else int(v) if k in INT_COLUMNS else float(v) for k, v in row.items()}
                for row in csv.DictReader(f)]


def write_truth(series: str, rows: list[dict]) -> None:
    fields = [*(k for k in rows[0] if k not in TRUTH), *TRUTH]
    with (SYNTHETIC / series / "truth.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: r["seed"]))


def find_blender() -> str:
    for candidate in (os.environ.get("BLENDER"), shutil.which("blender"), STEAM_BLENDER):
        if candidate and Path(candidate).is_file():
            return str(candidate)
    raise FileNotFoundError("Blender not found: install it or set the BLENDER environment variable")


def render(faces: list[dict], workers: int) -> list[dict]:
    """Write the Blender output of `faces` and return the rows with the measured truth."""
    blender = find_blender()
    render_path(faces[0]).parent.mkdir(parents=True, exist_ok=True)

    def run(part: list[dict]) -> list[dict]:
        with tempfile.TemporaryDirectory() as folder:
            table = Path(folder) / "faces.json"
            table.write_text(json.dumps([without_measured(face) for face in part]))
            command = [blender, "-b", "--python-exit-code", "1", "-P", str(BLENDER_SCRIPT), "--", str(table), folder]
            with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as process:
                log = []
                for line in process.stdout:
                    if not line.startswith("["):  # MPFB log, full of harmless errors
                        log.append(line)
                    if line.startswith("FACE"):
                        print(line, end="", flush=True)
            if process.returncode:
                raise RuntimeError("Blender failed:\n" + "".join(log[-30:]))
            rows = []
            for face in part:
                name = render_path(face).stem
                save_render(Path(folder) / f"{name}.png", render_path(face))
                rows.append(without_measured(face) | json.loads((Path(folder) / f"{name}.json").read_text()))
            return rows

    parts = [faces[i::workers] for i in range(min(workers, len(faces)))]
    with ThreadPoolExecutor(len(parts)) as pool:
        return [row for rows in pool.map(run, parts) for row in rows]


def save_render(source: Path, target: Path) -> None:
    """Put the finer render of the eyes, if there is one, over the whole frame."""
    eyes_path = source.with_suffix(".eyes.png")
    if not eyes_path.is_file():
        shutil.move(source, target)
        return
    eyes = cv2.imread(str(eyes_path), cv2.IMREAD_UNCHANGED)
    image, inside = cv2.imread(str(source)), eyes[..., 3] > 0
    assert image.dtype == eyes.dtype == np.uint8
    image[inside] = eyes[inside, :3]
    cv2.imwrite(str(target), image)


def without_measured(face: dict) -> dict:
    return {k: v for k, v in face.items() if k not in TRUTH or (k == "focal_px" and "environment" in face)}


def write_image(face: dict) -> None:
    if "jpeg_quality" in face:
        image_path(face).parent.mkdir(parents=True, exist_ok=True)
        image_path(face).write_bytes(degrade(cv2.imread(str(render_path(face))), face))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("series", choices=SERIES)
    parser.add_argument("--new", type=int, default=0, metavar="N", help="random faces to add")
    parser.add_argument("--workers", type=int, default=2, help="parallel Blender processes")
    args = parser.parse_args()

    table = read_truth(args.series)
    missing = [row for row in table if not render_path(row).is_file()]
    if missing:
        for old, new in zip(sorted(missing, key=lambda r: r["seed"]),
                            sorted(render(missing, args.workers), key=lambda r: r["seed"])):
            if abs(old["pd_mm"] - new["pd_mm"]) > 0.01 or abs(old["iris_mm"] - new["iris_mm"]) > 0.01:
                print(f"WARNING {old['image_id']}: PD {new['pd_mm']:.3f} mm, the table says {old['pd_mm']:.3f}. "
                      "Different Blender or MPFB version?")
    if args.new:
        first = max((row["seed"] for row in table), default=-1) + 1
        new = render([SERIES[args.series](seed) for seed in range(first, first + args.new)], args.workers)
        for row in new:
            if ADULT_PD_MM[0] <= row["pd_mm"] <= ADULT_PD_MM[1]:
                table.append(row)
            else:
                print(f"dropped {row['image_id']}: PD {row['pd_mm']:.1f} mm")
                render_path(row).unlink()
        write_truth(args.series, table)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(write_image, table))
    print(f"{args.series}: {len(table)} faces, rendered {len(missing)} missing")


if __name__ == "__main__":
    main()
