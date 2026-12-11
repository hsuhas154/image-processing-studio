"""Line-chart helpers: labels placed clear of the curves, and a check that they are.

A label touching or crossing a curve is hard to read and looks careless. Two helpers:

* :func:`label_line_ends` writes each curve's name just past one of its ends, in the empty band
  beside the plot that the axis limits are widened to make, and spreads the names vertically
  so they never overlap each other.
* :func:`label_collisions` draws the figure and reports every text or legend whose box (plus a
  margin) intersects a line or another text, in display pixels. Plotting code calls it after
  laying out a figure and refuses to save one that fails.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.transforms import Bbox

__all__ = ["CLEARANCE_PX", "label_collisions", "label_line_ends"]

#: Minimum gap, in display pixels, between a label and a line or another label.
CLEARANCE_PX = 3.0


def label_line_ends(
    ax: Axes,
    lines: Sequence,
    labels: Sequence[str],
    *,
    side: str = "left",
    room: float = 0.22,
    gap_px: float = 6.0,
    fontsize: float = 8.0,
) -> None:
    """Name each line just beyond its ``side`` end, in space added to the axis.

    ``room`` widens the x range by that share of the axes on ``side`` (log axes in decades
    of the log range); names closer than one text line apart vertically are spread apart.
    """
    if side not in ("left", "right"):
        raise ValueError(f"side must be 'left' or 'right'; got {side!r}.")
    if len(lines) != len(labels):
        raise ValueError(f"{len(lines)} lines but {len(labels)} labels.")
    low, high = ax.get_xlim()
    log = ax.get_xscale() == "log"
    span = (np.log10(high) - np.log10(low)) if log else (high - low)
    if side == "left":
        new = 10 ** (np.log10(low) - room * span) if log else low - room * span
        ax.set_xlim(new, high)
    else:
        new = 10 ** (np.log10(high) + room * span) if log else high + room * span
        ax.set_xlim(low, new)
    ends = []
    for line in lines:
        x, y = (np.asarray(v, dtype=float) for v in line.get_data())
        index = 0 if side == "left" else -1
        ends.append((x[index], y[index]))
    fig = ax.figure
    spacing = fontsize * 1.3  # points between neighbouring names, widened until none overlap
    for _ in range(8):
        texts = _place_names(ax, ends, labels, side, gap_px, fontsize, spacing)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        boxes = [t.get_window_extent(renderer) for t in texts]
        clear = not any(
            _expanded(a, CLEARANCE_PX).overlaps(b)
            for i, a in enumerate(boxes)
            for b in boxes[i + 1 :]
        )
        if clear:
            return
        for text in texts:
            text.remove()
        spacing *= 1.3
    raise RuntimeError("Could not place the line names without overlaps.")


def _place_names(ax, ends, labels, side, gap_px, fontsize, spacing):
    """Annotate each line end, offset in points so a later re-layout keeps the spacing."""
    fig = ax.figure
    fig.canvas.draw()
    to_points = 72.0 / fig.dpi
    anchors = [ax.transData.transform(end) for end in ends]
    order = np.argsort([a[1] for a in anchors])
    targets: dict[int, float] = {}
    previous = -np.inf
    for i in order:
        y_points = max(anchors[i][1] * to_points, previous + spacing)
        targets[i] = y_points
        previous = y_points
    texts = []
    for i, label in enumerate(labels):
        dy = targets[i] - anchors[i][1] * to_points
        dx = (-gap_px if side == "left" else gap_px) * to_points
        texts.append(
            ax.annotate(
                label,
                ends[i],
                xytext=(dx, dy),
                textcoords="offset points",
                ha="right" if side == "left" else "left",
                va="center",
                fontsize=fontsize,
                color="#333333",
            )
        )
    return texts


def _expanded(bbox: Bbox, pad: float) -> Bbox:
    return Bbox.from_extents(bbox.x0 - pad, bbox.y0 - pad, bbox.x1 + pad, bbox.y1 + pad)


def label_collisions(fig: Figure, pad_px: float = CLEARANCE_PX) -> list[str]:
    """Texts and legends that touch a line or another text (empty when the layout is clean).

    Tick labels, axis labels and titles are left out: they sit outside the plotting area by
    construction. Checked: texts and annotations added to axes or the figure, and legends.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = []
    for ax in fig.axes:
        for text in ax.texts:
            if text.get_text().strip():
                boxes.append((f"text {text.get_text()!r}", text.get_window_extent(renderer)))
        legend = ax.get_legend()
        if legend is not None:
            boxes.append(("axes legend", legend.get_window_extent(renderer)))
    for legend in fig.legends:
        boxes.append(("figure legend", legend.get_window_extent(renderer)))
    for text in fig.texts:
        if text.get_text().strip():
            boxes.append((f"figure text {text.get_text()!r}", text.get_window_extent(renderer)))

    problems = []
    lines = [line for ax in fig.axes for line in ax.lines if line.get_visible()]
    for name, box in boxes:
        padded = _expanded(box, pad_px)
        for line in lines:
            path = line.get_path().transformed(line.get_transform())
            if path.intersects_bbox(padded, filled=False):
                problems.append(f"{name} touches line {line.get_label()!r}")
    for i, (name_a, box_a) in enumerate(boxes):
        for name_b, box_b in boxes[i + 1 :]:
            if _expanded(box_a, pad_px).overlaps(box_b):
                problems.append(f"{name_a} overlaps {name_b}")
    return problems
