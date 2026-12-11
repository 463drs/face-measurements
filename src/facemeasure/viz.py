"""Matplotlib drawing helpers.

Coordinates are image pixels, as everywhere in the package; axes are expected to show an image
via `show` (y axis pointing down).
"""
import matplotlib.patheffects as pe
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from .geometry import apply_affine
from .structures import CropResult, Detection

C_KPTS = "#6250d6"       # detector keypoints (e.g. YuNet's 5)

OUTLINE = [pe.withStroke(linewidth=3, foreground="black", alpha=0.6)]
"""Path effect that keeps thin marks visible on any photo."""


def show(ax: Axes, image: np.ndarray, title: str | None = None) -> None:
    ax.imshow(image)
    ax.set_axis_off()
    if title:
        ax.set_title(title)


def draw_box(ax: Axes, box, color: str, lw: float = 1.5, ls: str = "-",
             label: str | None = None, label_pos: str = "top") -> None:
    """`x1, y1, x2, y2` box; `label` is drawn on a filled tag at the box's top or bottom edge."""
    x1, y1, x2, y2 = box
    ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor=color,
                           lw=lw, ls=ls, path_effects=OUTLINE if lw >= 1.5 else None))
    if label:
        y, va = (y1, "bottom") if label_pos == "top" else (y2, "top")
        ax.text(x1, y, label, color="black" if color == "white" else "white", fontsize=8, va=va, ha="left",
                bbox=dict(facecolor=color, edgecolor="none", pad=1.5, alpha=0.85), clip_on=True)


def draw_detection(ax: Axes, det: Detection, color: str, lw: float = 1.5, label: str | None = None,
                   kpts: bool = True, kpt_size: float = 20, kpt_color: str = C_KPTS) -> None:
    """Detection box plus its keypoints (if any and `kpts`)."""
    draw_box(ax, det.box, color, lw=lw, label=label)
    if kpts and det.keypoints is not None:
        ax.scatter(*det.keypoints.T, s=kpt_size, marker="x", color=kpt_color, linewidths=1.5,
                   path_effects=OUTLINE, zorder=4)


def crop_outline(crop: CropResult) -> np.ndarray:
    """(5, 2) closed polyline of the crop's outer pixel edges, in source-image pixels.

    Pixel centers are integers, so the crop's edges are at -0.5 and size - 0.5.
    """
    size = crop.image.shape[0]
    lo, hi = -0.5, size - 0.5
    corners = np.array([[lo, lo], [hi, lo], [hi, hi], [lo, hi], [lo, lo]])
    return apply_affine(crop.inverse, corners)


def zoom_to(ax: Axes, box, image_shape: tuple[int, ...], margin: float = 0.35) -> None:
    """Set view limits to `box` (+ relative margin), clipped to the image."""
    h, w = image_shape[:2]
    x1, y1, x2, y2 = box
    mx, my = (x2 - x1) * margin, (y2 - y1) * margin
    ax.set_xlim(max(0, x1 - mx), min(w, x2 + mx))
    ax.set_ylim(min(h, y2 + my), max(0, y1 - my))  # y axis points down


def legend_below(fig: Figure, handles: list) -> None:
    """Legend under the panels; needs a figure created with layout="compressed" (or "constrained")."""
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), frameon=False)

