"""Building blocks shared by the processing pages (Frequency Domain, Spatial Domain).

* :class:`Selection`, :func:`component_options` and :func:`choose_component`: which image (or
  tile-pair component) to process, with a key that identifies it in caches.
* :func:`run`: plan and execute a block operation under the shared memory policy, caching one
  result at a time across pages (a full-size result can be large; the planner budgets for one).
* :func:`difference_image` and :func:`show_downloads`: the change panel and the save buttons.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import streamlit as st

from ipstudio.app.components import settings_sidebar
from ipstudio.app.runs import RunOutput, run_operation, save_output
from ipstudio.core.blocks import BlockOperation
from ipstudio.core.planning import MemoryPolicy
from ipstudio.core.types import Raster
from ipstudio.io.image_io import encode_image
from ipstudio.io.tiling import TilePair
from ipstudio.visualization.display import to_uint8

__all__ = [
    "Selection",
    "choose_component",
    "component_options",
    "difference_image",
    "run",
    "show_downloads",
]


TRUE_COLOUR = ("red", "green", "blue")


@dataclass(frozen=True)
class Selection:
    """The image to process and a key identifying it.

    ``ms_band`` names the MS band when a single band of a tile pair's MS image was chosen;
    ``on_ms_grid`` tells an MS component from one on the PAN's finer grid.
    """

    key: str
    raster: Raster
    ms_band: str | None = None
    on_ms_grid: bool = False


def component_options(pair: TilePair, label: str = "") -> dict[str, Selection]:
    """Every component of a tile pair by its menu name: PAN, single bands and true colour.

    A sensor without a PAN band (Sentinel-2) keeps the high-resolution bands its synthetic PAN
    was made from apart from the MS image. They are offered too, named by their pixel size, and
    give the true colour that the MS bands lack.
    """
    options = {"PAN": Selection(f"{label}|PAN", pair.pan)}

    def add(name: str, raster: Raster, **where) -> None:
        options[name] = Selection(f"{label}|{name}", raster, **where)

    colour = f"({', '.join(TRUE_COLOUR)})"
    high = pair.hr_bands
    if high is not None:
        size = f"{high.transform.a:g} m" if high.crs and high.transform else "High-resolution"
        if set(TRUE_COLOUR) <= set(high.band_names):
            add(f"{size} true colour {colour}", high.select(TRUE_COLOUR))
        for name in high.band_names:
            add(f"{size} band: {name}", high.select([name]))
    for name in pair.ms.band_names:
        add(f"MS band: {name}", pair.ms.select([name]), ms_band=name, on_ms_grid=True)
    if set(TRUE_COLOUR) <= set(pair.ms.band_names):
        add(f"MS true colour {colour}", pair.ms.select(TRUE_COLOUR), on_ms_grid=True)
    return options


def choose_component(pair: TilePair, label: str) -> Selection:
    """Let the user pick one of the pair's components (:func:`component_options`)."""
    options = component_options(pair, label)
    return options[settings_sidebar().selectbox("Component", list(options))]


@st.cache_resource(max_entries=1, show_spinner="Processing...")
def _run_cached(
    signature: str, _raster: Raster, _operation, _policy: MemoryPolicy, max_side: int
) -> RunOutput:
    # One cached output at a time: a whole-image result can be large, and caching more would
    # hold memory the planner has not budgeted for. The signature lists every parameter.
    return run_operation(_raster, _operation, _policy, signature=signature, max_side=max_side)


def run(
    signature: str,
    raster: Raster,
    operation: BlockOperation,
    policy: MemoryPolicy,
    max_side: int,
) -> RunOutput:
    """Plan and execute ``operation`` on ``raster``; ``signature`` must list every parameter.

    The previous output is released before a new one is computed, so two full-size results are
    never alive at the same time, whichever page they came from.
    """
    if st.session_state.get("run_signature") != signature:
        _run_cached.clear()
        st.session_state["run_signature"] = signature
    return _run_cached(signature, raster, operation, policy, max_side)


def difference_image(diff: np.ndarray) -> np.ndarray:
    """Signed change shown around mid-grey, scaled by its 99th percentile of magnitude."""
    scale = float(np.percentile(np.abs(diff), 99)) or 1.0
    return np.clip(0.5 + 0.5 * diff / scale, 0.0, 1.0)


def show_downloads(
    selection: Selection,
    output: RunOutput,
    signature: str,
    show_result: Callable[[np.ndarray], np.ndarray],
    *,
    file_stem: str = "result",
) -> None:
    """Offer the preview as shown (PNG) and the unaltered full-resolution values (GeoTIFF)."""
    st.subheader("Save output")
    preview = to_uint8(show_result(output.preview))
    if preview.ndim == 3 and preview.shape[2] not in (1, 3):
        preview = preview[:, :, :3]
    cols = st.columns(2)
    cols[0].download_button(
        "Preview image (PNG)",
        encode_image(preview, ".png"),
        file_name=f"{file_stem}_preview.png",
        mime="image/png",
    )
    if cols[1].button("Save full-resolution values (GeoTIFF, float32)"):
        path = save_output(output, selection.raster, signature)
        size_mb = path.stat().st_size / 1e6
        st.success(f"Saved to {path} ({size_mb:.0f} MB).")
        if size_mb <= 500:
            st.download_button(
                "Download GeoTIFF", data=path.read_bytes, file_name=path.name, mime="image/tiff"
            )
        else:
            st.caption("Large file: copy it from the path above.")
