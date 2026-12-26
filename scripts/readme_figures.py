"""Draw the README figures -> docs/images/. Only synthetic faces are shown: Columbia photos are of real people.

Usage (from the project root, after both evaluate scripts):
    python -m scripts.readme_figures
"""
import csv

import cv2
import matplotlib.pyplot as plt
import numpy as np

from facemeasure import build_detector, build_landmark_model, build_selector, load_config
from facemeasure.config import PROJECT_ROOT
from facemeasure.iris import fit_iris
from facemeasure.pipeline import pd_from_landmarks
from facemeasure.schemas import FACEMESH478_EYE_CONTOURS, FACEMESH478_NAMES, resolve_landmarks

OUT = PROJECT_ROOT / "docs" / "images"
HERO = "mixed/0020"
REFERENCE_UNCERTAINTY = 0.06  # upper end of the Columbia camera reference, docs/decisions.md

C_NETWORK, C_PIPELINE, C_FIT = "#257de0", "#f47230", "#00e0b4"
INK, MUTED, GRID, REJECTED = "#191919", "#666666", "#e6e6e6", "#b42a2a"
plt.rcParams.update({"font.size": 11, "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": "#bbbbbb",
                     "axes.spines.top": False, "axes.spines.right": False})


def read_table(name: str) -> list[dict]:
    with open(PROJECT_ROOT / "data" / "processed" / f"{name}.csv", newline="") as f:
        return list(csv.DictReader(f))


def read_photo(image_id: str) -> np.ndarray:
    series, number = image_id.split("/")
    path = PROJECT_ROOT / "data" / "synthetic" / series / "images" / f"{number}.jpg"
    return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)


def save(fig: plt.Figure, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    options = {"pil_kwargs": {"quality": 88}} if name.endswith(".jpg") else {}
    fig.savefig(OUT / name, dpi=150, facecolor="white", **options)
    plt.close(fig)


def draw_hero() -> None:
    cfg = load_config("columbia_facemesh")
    image = read_photo(HERO)
    face = build_selector(cfg.target_selector)(build_detector(cfg.detector)(image)).detection
    landmarks = build_landmark_model(cfg.landmark_model)(image, face)
    points = resolve_landmarks(landmarks.points, FACEMESH478_NAMES)
    result = pd_from_landmarks(image, landmarks)
    true_mm = next(float(r["pd_true_mm"]) for r in read_table("synthetic_mixed") if r["image_id"] == HERO)
    fits = {s: fit_iris(image, points[f"iris_nasal_{s}"], points[f"iris_temporal_{s}"],
                        landmarks.points[list(FACEMESH478_EYE_CONTOURS[s])]) for s in "rl"}
    pupils = np.array([points["pupil_r"], points["pupil_l"]])
    middle, width = pupils.mean(axis=0), np.linalg.norm(pupils[1] - pupils[0])

    fig = plt.figure(figsize=(12, 5.6), layout="constrained")
    fig.get_layout_engine().set(h_pad=0.1)
    grid = fig.add_gridspec(2, 2, width_ratios=[1, 1.12])
    ax = fig.add_subplot(grid[:, 0])
    ax.imshow(image)
    ax.set(xlim=middle[0] + np.array([-1.45, 1.45]) * width, ylim=middle[1] + np.array([1.65, -1.25]) * width)
    ax.plot(*pupils.T, "o-", color="white", lw=2, ms=6, mec=INK, mew=0.8)
    ax.annotate(f"{result.pd_mm:.1f} mm", middle, xytext=(0, 12), textcoords="offset points", ha="center",
                fontsize=17, fontweight="bold", color="white", bbox={"fc": INK, "ec": "none", "alpha": 0.8, "pad": 5})
    ax.set_title(f"Measured {result.pd_mm:.1f} mm, true PD {true_mm:.1f} mm", fontsize=13)
    ax.set_axis_off()

    angles = np.linspace(0, 2 * np.pi, 200)
    for row, (side, name) in enumerate((("r", "Right"), ("l", "Left"))):
        fit = fits[side]
        ax = fig.add_subplot(grid[row, 1])
        ax.imshow(image, interpolation="bicubic")
        d, (x, y) = fit.diameter_px, fit.center
        ax.set(xlim=(x - 1.3 * d, x + 1.3 * d), ylim=(y + 0.58 * d, y - 0.58 * d))
        ax.plot(x + d / 2 * np.cos(angles), y + d / 2 * np.sin(angles), color=C_FIT, lw=1.8)
        ax.scatter(*fit.edge_points.T, s=22, color=C_FIT, edgecolors=INK, linewidths=0.6, zorder=3)
        ax.set_title(f"{name} iris: {d:.0f} px = 11.7 mm", fontsize=13)
        ax.set_axis_off()
    save(fig, "how_it_works.jpg")


def draw_gallery() -> None:
    """Evenly spaced from the smallest to the largest error, so the choice does not flatter the pipeline."""
    rows = read_table("synthetic_mixed")
    measured = sorted((r for r in rows if r["pd_mm"]), key=lambda r: abs(float(r["pd_mm"]) - float(r["pd_true_mm"])))
    rejected = [r for r in rows if r["reject_reason"]]
    shown = [measured[i] for i in np.linspace(0, len(measured) - 1, 8).round().astype(int)]
    shown += [next(r for r in rejected if r["reject_reason"] == reason) for reason in ("iris_too_small", "iris_mismatch")]

    fig, axes = plt.subplots(2, 5, figsize=(12, 7.4), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.08, h_pad=0.1)
    for ax, row in zip(axes.flat, shown):
        ax.imshow(cv2.resize(read_photo(row["image_id"]), (450, 600), interpolation=cv2.INTER_AREA))
        true_mm = round(float(row["pd_true_mm"]), 1)
        if row["reject_reason"]:
            ax.set_title(f"✕ rejected\n{row['reject_reason'].replace('_', ' ')}", color=REJECTED, fontsize=11.5)
        else:
            pd_mm = round(float(row["pd_mm"]), 1)
            ax.set_title(f"true {true_mm:.1f} mm\nmeasured {pd_mm:.1f} ({pd_mm - true_mm:+.1f})", fontsize=11.5)
        ax.set_axis_off()
    save(fig, "synthetic_examples.jpg")


def draw_results() -> None:
    synthetic = [(float(r["pd_true_mm"]), float(r["pd_network_mm"]), float(r["pd_mm"]))
                 for name in ("synthetic_clean", "synthetic_mixed") for r in read_table(name) if r["pd_mm"]]
    columbia = [(float(r["pd_camera_mm"]), float(r["pd_network_mm"]), float(r["pd_mm"])) for r in read_table("columbia_pd")
                if r["head_pose_deg"] == "0" and r["glasses"] == "False" and r["included"] == "True" and r["pd_mm"]]
    limits = np.array([52, 76])
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.2), sharex=True, sharey=True, layout="constrained")
    for ax, data, title, xlabel in (
        (axes[0], synthetic, f"Synthetic faces, {len(synthetic)} photos", "true PD, mm"),
        (axes[1], columbia, f"Columbia Gaze, {len(columbia)} people", "PD from camera geometry, mm"),
    ):
        reference, network, pipeline = np.array(data).T
        if data is columbia:
            ax.fill_between(limits, limits * (1 - REFERENCE_UNCERTAINTY), limits * (1 + REFERENCE_UNCERTAINTY),
                            color="#efefef", lw=0, zorder=0, label="reference uncertainty, up to ±6%")
        ax.plot(limits, limits, color=MUTED, lw=1.5, ls=(0, (6, 4)), zorder=1, label="perfect match")
        ax.scatter(reference, network, s=58, marker="s", color=C_NETWORK, edgecolors="white", linewidths=1.2, zorder=2,
                   label="network only")
        ax.scatter(reference, pipeline, s=68, color=C_PIPELINE, edgecolors="white", linewidths=1.2, zorder=3,
                   label="full pipeline")
        ax.set(xlim=limits, ylim=limits, aspect="equal", xlabel=xlabel)
        ax.set_title(title, fontsize=14, fontweight="bold", loc="left")
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("measured PD, mm")
    handles, labels = axes[1].get_legend_handles_labels()
    order = [labels.index(n) for n in ("full pipeline", "network only", "perfect match", "reference uncertainty, up to ±6%")]
    fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="outside lower center", ncol=4, frameon=False)
    for data in (synthetic, columbia):
        outside = sum(not limits[0] <= v <= limits[1] for row in data for v in row)
        if outside:
            raise ValueError(f"{outside} values outside the plot, widen `limits`")
    save(fig, "results.png")


def main() -> None:
    draw_hero()
    draw_gallery()
    draw_results()
    print(f"Wrote {', '.join(sorted(p.name for p in OUT.iterdir()))} to {OUT}")


if __name__ == "__main__":
    main()
