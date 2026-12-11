"""Features page: edges, corners, HOG, SIFT keypoints, and PAN/MS co-registration.

Every detector runs on the chosen component of a tile pair (PAN, one MS band or the MS true
colour; several bands combine as in each detector's module) or on an uploaded image, over a
central region of at most ``ANALYSIS_SIDE`` pixels. Results are drawn over the image in grey.

The registration view needs a tile pair: the PAN is carried onto the MS grid by both
georeferencings and the remaining displacement of the MS content is measured by phase
correlation and by SIFT + RANSAC. A known shift can be added to the MS image to check that it
is recovered.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from ipstudio.app.components import select_image_source
from ipstudio.app.processing import Selection, choose_component
from ipstudio.features.corners import corner_peaks, harris_response, shi_tomasi_response
from ipstudio.features.edges import (
    OPERATORS,
    canny,
    gradient,
    laplacian_of_gaussian,
    scaled_bands,
    zero_crossings,
)
from ipstudio.features.hog import cell_histograms, hog, hog_image
from ipstudio.features.registration import (
    Grid,
    agree,
    measure_displacement,
    resample_to_grid,
)
from ipstudio.features.sift import (
    difference_of_gaussians,
    gaussian_scale_space,
    scale_space_extrema,
    sift,
)
from ipstudio.frequency.phase_correlation import fourier_shift
from ipstudio.io.tiling import TilePair
from ipstudio.visualization.display import linear_stretch, percentile_limits

VIEWS = ("Edges", "Corners", "HOG", "SIFT keypoints", "Registration (PAN against MS)")
#: Side of the central region analysed (the detectors run on the full-resolution pixels).
ANALYSIS_SIDE = 1024
SIGMAS = (0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0)
QUANTILES = (0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98)
SHIFTS = tuple(round(v, 2) for v in np.arange(-2.0, 2.01, 0.05))
MARK = np.array([1.0, 0.25, 0.1])  # marks drawn over the grey image (orange-red)


def render() -> None:
    """Draw the Features page."""
    st.title("Features")
    source = select_image_source()
    if source is None:
        st.info("Choose a satellite tile pair or upload an image in the sidebar.")
        return
    selection = (
        choose_component(source.tile_pair, source.label)
        if source.tile_pair is not None
        else Selection(source.label, source.image)
    )
    view = st.sidebar.radio("Feature", VIEWS)
    if view == VIEWS[-1]:
        if source.tile_pair is None:
            st.info("Registration compares a tile pair's PAN with its MS image: choose a pair.")
            return
        _registration(source.tile_pair, selection)
        return
    image = central(np.asarray(selection.raster.data, dtype=np.float64), ANALYSIS_SIDE)
    st.caption(
        f"{selection.key}: {image.shape[1]} x {image.shape[0]} pixels analysed"
        f"{' (central region)' if image.shape[:2] != selection.raster.data.shape[:2] else ''}."
    )
    {"Edges": _edges, "Corners": _corners, "HOG": _hog, "SIFT keypoints": _sift}[view](image)


def central(data: np.ndarray, side: int) -> np.ndarray:
    """Return the central ``side x side`` region (or the whole image if smaller)."""
    height, width = data.shape[:2]
    top, left = max((height - side) // 2, 0), max((width - side) // 2, 0)
    return data[top : top + side, left : left + side]


def grey(image: np.ndarray) -> np.ndarray:
    """One band in ``[0, 1]`` for display (the bands' scaled mean for several bands)."""
    band = image if image.ndim == 2 else scaled_bands(image).mean(axis=2)
    lo, hi = percentile_limits(band, 1.0, 99.0)
    return linear_stretch(band, lo, hi)


def draw_points(
    base: np.ndarray, rows: np.ndarray, cols: np.ndarray, radius: np.ndarray | int = 3
) -> np.ndarray:
    """RGB copy of a grey image with a ring around each ``(row, col)``."""
    rgb = np.repeat(base[:, :, None], 3, axis=2) * 0.85
    radii = np.broadcast_to(np.asarray(radius, dtype=float), np.shape(rows))
    for r, c, rad in zip(np.rint(rows).astype(int), np.rint(cols).astype(int), radii, strict=True):
        angles = np.linspace(0, 2 * np.pi, max(int(8 * rad), 12), endpoint=False)
        rr = np.rint(r + rad * np.sin(angles)).astype(int)
        cc = np.rint(c + rad * np.cos(angles)).astype(int)
        keep = (rr >= 0) & (rr < base.shape[0]) & (cc >= 0) & (cc < base.shape[1])
        rgb[rr[keep], cc[keep]] = MARK
    return rgb


def draw_mask(base: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """RGB copy of a grey image with the mask's pixels coloured."""
    rgb = np.repeat(base[:, :, None], 3, axis=2) * 0.85
    rgb[mask] = MARK
    return rgb


def _pick(sb, label: str, options: tuple, value) -> float:
    return sb.select_slider(label, options=options, value=value)


def _edges(image: np.ndarray) -> None:
    sb = st.sidebar
    method = sb.radio("Detector", ("Canny", "Gradient magnitude", "Laplacian of Gaussian"))
    operator = sb.selectbox("Derivative operator", list(OPERATORS))
    base = grey(image)
    if method == "Canny":
        sigma = _pick(sb, "Smoothing sigma (px)", SIGMAS, 1.0)
        low = _pick(sb, "Low threshold (quantile of magnitude)", QUANTILES, 0.7)
        high = _pick(sb, "High threshold (quantile of magnitude)", QUANTILES, 0.9)
        if low >= high:
            st.warning("The low threshold must be below the high one.")
            return
        edges = canny(image, sigma, low, high, quantiles=True, operator=operator)
        result, caption = draw_mask(base, edges), "Canny edges"
        note = f"{edges.mean():.1%} of the pixels are edges."
    elif method == "Gradient magnitude":
        magnitude, _ = gradient(image, operator)
        lo, hi = percentile_limits(magnitude, 1.0, 99.0)
        result, caption = linear_stretch(magnitude, lo, hi), f"{operator} gradient magnitude"
        note = "Several bands combine by Di Zenzo's gradient (the structure tensor's eigenvalue)."
    else:
        sigma = _pick(sb, "Gaussian sigma (px)", SIGMAS, 2.0)
        threshold = _pick(
            sb,
            "Zero-crossing threshold (share of the response)",
            (0.0, 0.01, 0.02, 0.05, 0.1),
            0.02,
        )
        band = image if image.ndim == 2 else scaled_bands(image).mean(axis=2)
        crossings = zero_crossings(laplacian_of_gaussian(band, sigma), threshold)
        result, caption = draw_mask(base, crossings), "LoG zero crossings"
        note = f"{crossings.mean():.1%} of the pixels are zero crossings."
    cols = st.columns(2)
    cols[0].image(base, caption="Image", clamp=True, width="stretch")
    cols[1].image(result, caption=caption, clamp=True, width="stretch")
    st.caption(note)


def _corners(image: np.ndarray) -> None:
    sb = st.sidebar
    detector = sb.radio("Detector", ("Harris", "Shi-Tomasi"))
    sigma = _pick(sb, "Window sigma (px)", SIGMAS, 1.0)
    count = _pick(sb, "Strongest corners kept", (50, 100, 200, 300, 500, 1000), 300)
    spacing = _pick(sb, "Minimum spacing (px)", (2, 3, 5, 8, 12), 5)
    if detector == "Harris":
        k = _pick(sb, "Harris k", (0.04, 0.05, 0.06, 0.08, 0.1, 0.15), 0.05)
        response = harris_response(image, sigma, k)
    else:
        response = shi_tomasi_response(image, sigma)
    found = corner_peaks(response, min_distance=spacing, threshold_rel=0.0, max_corners=count)
    base = grey(image)
    shown = np.log1p(np.maximum(response, 0) / (np.percentile(np.abs(response), 99) or 1.0))
    cols = st.columns(2)
    cols[0].image(
        draw_points(base, found[:, 0], found[:, 1]),
        caption=f"{len(found)} {detector} corners",
        clamp=True,
        width="stretch",
    )
    cols[1].image(
        shown / (shown.max() or 1.0),
        caption="Corner response (log scale, positive part)",
        clamp=True,
        width="stretch",
    )
    st.caption("Corners are ranked by response alone, so detectors are compared at equal counts.")


def _hog(image: np.ndarray) -> None:
    sb = st.sidebar
    cell = _pick(sb, "Cell size (px)", (4, 6, 8, 12, 16), 8)
    block = _pick(sb, "Block size (cells)", (1, 2, 3, 4), 3)
    orientations = _pick(sb, "Orientation bins", (6, 8, 9, 12, 18), 9)
    histograms = cell_histograms(image, cell, orientations)
    descriptor = hog(image, cell, block, orientations)
    glyphs = hog_image(histograms, cell)
    base = grey(image)[: glyphs.shape[0], : glyphs.shape[1]]
    cols = st.columns(2)
    cols[0].image(base, caption="Image", clamp=True, width="stretch")
    cols[1].image(
        glyphs / (glyphs.max() or 1.0),
        caption="Cell histograms (lines along edges)",
        clamp=True,
        width="stretch",
    )
    st.caption(
        f"{histograms.shape[1]} x {histograms.shape[0]} cells of {cell} px, {orientations} "
        f"bins of {180 / orientations:g} degrees; descriptor of {descriptor.size} numbers "
        f"(blocks of {block} x {block} cells, L2-Hys)."
    )


def _sift(image: np.ndarray) -> None:
    sb = st.sidebar
    limit = _pick(sb, "Strongest keypoints shown", (100, 250, 500, 1000, 2000), 500)
    contrast = _pick(sb, "Contrast threshold", (0.01, 0.02, 0.03, 0.04, 0.06, 0.08), 0.04)
    found = sift(image, limit, contrast)
    base = grey(image)
    cols = st.columns(2)
    cols[0].image(
        draw_points(base, found.xy[:, 1], found.xy[:, 0], np.maximum(found.size / 2, 2)),
        caption=f"{len(found)} SIFT keypoints (ring: scale)",
        clamp=True,
        width="stretch",
    )
    pyramid = gaussian_scale_space(image, octaves=4)
    dog = difference_of_gaussians(pyramid)
    octave = cols[1].select_slider("Octave", options=list(range(len(dog))), value=1)
    level = cols[1].select_slider("Level", options=list(range(dog[octave].shape[0])), value=2)
    layer = dog[octave][level]
    limit_abs = np.percentile(np.abs(layer), 99.5) or 1.0
    cols[1].image(
        0.5 + 0.5 * np.clip(layer / limit_abs, -1, 1),
        caption=f"Difference of Gaussians, octave {octave}, level {level} (grey: 0)",
        clamp=True,
        width="stretch",
    )
    extrema = scale_space_extrema(dog, threshold=contrast)
    st.caption(
        f"Own scale space: {len(extrema)} extrema above the same contrast threshold, before "
        "OpenCV's sub-pixel refinement and edge rejection. Angles and 128-number descriptors "
        "come from OpenCV."
    )


def _registration_inputs(
    pair: TilePair, selection: Selection
) -> tuple[np.ndarray, np.ndarray, Grid, str]:
    ms = np.asarray(pair.ms.data, dtype=np.float64)
    if selection.ms_band is not None:
        moving, name = (
            ms[:, :, list(pair.ms.band_names).index(selection.ms_band)],
            f"MS {selection.ms_band}",
        )
    else:
        data = np.asarray(selection.raster.data, dtype=np.float64)
        if data.shape[:2] == ms.shape[:2] and data.ndim == 3:
            moving, name = scaled_bands(data).mean(axis=2), "MS true colour (mean)"
        else:
            moving, name = scaled_bands(ms).mean(axis=2), "all MS bands (mean)"
    ms_grid = Grid.from_affine(pair.ms.transform)
    pan = resample_to_grid(
        pair.pan.data, Grid.from_affine(pair.pan.transform), ms_grid, ms.shape[:2]
    )
    return pan, moving, ms_grid, name


def _registration(pair: TilePair, selection: Selection) -> None:
    pan, moving, grid, name = _registration_inputs(pair, selection)
    sb = st.sidebar
    right = _pick(sb, "Add a known shift: right (MS px)", SHIFTS, 0.0)
    down = _pick(sb, "Add a known shift: down (MS px)", SHIFTS, 0.0)
    if right or down:
        moving = fourier_shift(moving, down, right)
    found = measure_displacement(pan, moving, grid.pixel)
    table = pd.DataFrame(
        [
            {
                "method": d.method,
                "right (MS px)": round(d.right_px, 3),
                "down (MS px)": round(d.down_px, 3),
                "east (m)": round(d.east_m, 2),
                "north (m)": round(d.north_m, 2),
                "quality": round(d.quality, 2),
                "support": d.support,
            }
            for d in found
        ]
    )
    st.subheader(f"{name} against the PAN, on the MS grid ({grid.pixel:g} m)")
    st.dataframe(table, hide_index=True)
    status = "agree" if agree(found) else "differ by more than 0.5 px: treat both with caution"
    st.caption(
        "Displacement of the MS content relative to the PAN's (the PAN carried onto the MS grid "
        f"by both georeferencings). The two methods {status}. Quality: phase correlation peak "
        f"(0 to 1), or the share of SIFT matches that are inliers."
        + (f" Added shift: right {right:+.2f}, down {down:+.2f} MS px." if right or down else "")
    )
    first = found[0]
    aligned = fourier_shift(moving, -first.down_px, -first.right_px)
    lo_p, hi_p = percentile_limits(pan, 1.0, 99.0)
    p = linear_stretch(pan, lo_p, hi_p)

    def overlay(other: np.ndarray) -> np.ndarray:
        lo, hi = percentile_limits(other, 1.0, 99.0)
        o = linear_stretch(other, lo, hi)
        return np.dstack([p, o, p])

    cols = st.columns(2)
    for col, image, caption in (
        (cols[0], overlay(moving), "As georeferenced"),
        (cols[1], overlay(aligned), "MS moved back by the phase-correlation estimate"),
    ):
        crop = central(image, 128)
        col.image(
            np.kron(crop, np.ones((4, 4, 1))),
            caption=f"{caption} (centre, x4; PAN magenta, MS green)",
            clamp=True,
            width="stretch",
        )
