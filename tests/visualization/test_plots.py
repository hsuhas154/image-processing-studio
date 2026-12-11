import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from ipstudio.frequency.frequency_filters import FilterSpec
from ipstudio.visualization.plots import label_collisions, label_line_ends
from ipstudio.visualization.spectra import response_figure


def test_collisions_are_reported():
    fig, ax = plt.subplots()
    x = np.linspace(0, 1, 50)
    ax.plot(x, x, label="a")
    ax.plot(x, 1 - x, label="b")
    ax.text(0.5, 0.5, "on the lines")
    ax.legend(loc="center")
    problems = label_collisions(fig)
    assert any("touches line 'a'" in p for p in problems)
    assert any("legend" in p for p in problems)
    assert any("overlaps" in p for p in problems)
    plt.close(fig)


def test_a_clear_layout_passes():
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 0.2])
    ax.text(0.1, 0.9, "far away")
    assert label_collisions(fig) == []
    plt.close(fig)


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("log", [False, True])
def test_line_end_labels_never_touch_lines_or_each_other(side, log):
    fig, ax = plt.subplots(figsize=(4, 3))
    x = np.geomspace(1e-6, 1, 30) if log else np.linspace(0, 10, 30)
    # Four curves starting and ending close together: the names must spread apart.
    lines = [ax.plot(x, np.linspace(1, 3, 30) + 0.05 * k)[0] for k in range(4)]
    if log:
        ax.set_xscale("log")
    label_line_ends(ax, lines, [f"curve {k}" for k in range(4)], side=side)
    assert label_collisions(fig) == []
    plt.close(fig)


def test_response_figure_labels_are_clear():
    families = {
        name: FilterSpec("lowpass", name, 0.15, 2).response
        for name in ("ideal", "butterworth", "gaussian")
    }
    families["high-pass"] = FilterSpec("highpass", "gaussian", 0.15).response
    fig = response_figure(families)
    assert label_collisions(fig) == []
    plt.close(fig)
