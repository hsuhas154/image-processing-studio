"""Features page: edges, corners, HOG, SIFT keypoints, and PAN/MS co-registration.

Every detector runs on the chosen component of a tile pair (PAN, one MS band or the MS true
colour; several bands combine as in each detector's module) or on an uploaded image, over a
central region of at most ``ANALYSIS_SIDE`` pixels. Results are drawn over the image, shown in
colour when it has three bands.

The registration view needs a tile pair: the PAN is carried onto the MS grid by both
georeferencings and the remaining displacement of the MS content is measured by phase
correlation and by SIFT + RANSAC. A known shift can be added to the MS image to check that it
is recovered. Products in sensor geometry (Pleiades Neo) have no map grid, so their
displacement is given in pixels only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from ipstudio.app.components import select_image_source, settings_sidebar, with_settings_export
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
    Displacement,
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
    to_uint8,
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
#: Weakest corner kept, as a share of the strongest one's contrast.
CORNER_CONTRASTS = (0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3)
#: A corner response grows as this power of the image contrast: Harris is a product of two
#: structure-tensor eigenvalues (each a squared gradient), Shi-Tomasi is one of them.
CONTRAST_POWER = {"Harris": 4, "Shi-Tomasi": 2}
MARK = np.array([1.0, 0.25, 0.1])  # marks over a grey image (orange-red)
MARK_ON_COLOUR = np.array([0.0, 1.0, 1.0])  # over a colour image (cyan: rare on the ground)


@with_settings_export("Features")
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
    view = settings_sidebar().radio("Feature", VIEWS)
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


def picture(image: np.ndarray) -> np.ndarray:
    """Return the image for display: three bands in colour, any other number in grey.

    Colour bands are stretched one by one, as in the Data Explorer's composites.
    """
    if image.ndim == 3 and image.shape[2] == 3:
        return linear_stretch(image, *percentile_limits(image, 2.0, 98.0, per_band=True))
    return grey(image)


def canvas(base: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return a darkened RGB copy of a grey or colour image, and the mark colour to use on it."""
    if base.ndim == 2:
        return np.repeat(base[:, :, None], 3, axis=2) * 0.85, MARK
    return base * 0.7, MARK_ON_COLOUR


def ring_radius(shape: tuple[int, ...]) -> int:
    """Return a ring radius, in image pixels, that looks about the same size for any image.

    Every image is shown equally wide, so a fixed radius would shrink on a large one until the
    rings can no longer be told apart (at 768 pixels, 3 gives rings 8 screen pixels wide).
    """
    return max(3, round(0.0078 * max(shape[:2])))


def draw_points(
    base: np.ndarray, rows: np.ndarray, cols: np.ndarray, radius: np.ndarray | int = 3
) -> np.ndarray:
    """Draw a ring around each ``(row, col)`` on an RGB copy of the image.

    Rings are two pixels thick on images that are not enlarged on screen.
    """
    rgb, mark = canvas(base)
    widths = (0, 1) if max(base.shape[:2]) >= 700 else (0,)
    radii = np.broadcast_to(np.asarray(radius, dtype=float), np.shape(rows))
    for r, c, rad in zip(np.rint(rows).astype(int), np.rint(cols).astype(int), radii, strict=True):
        angles = np.linspace(0, 2 * np.pi, max(int(8 * rad), 12), endpoint=False)
        rr = np.concatenate([np.rint(r + (rad - w) * np.sin(angles)) for w in widths]).astype(int)
        cc = np.concatenate([np.rint(c + (rad - w) * np.cos(angles)) for w in widths]).astype(int)
        keep = (rr >= 0) & (rr < base.shape[0]) & (cc >= 0) & (cc < base.shape[1])
        rgb[rr[keep], cc[keep]] = mark
    return rgb


def draw_mask(base: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Colour the mask's pixels on an RGB copy of the image."""
    rgb, mark = canvas(base)
    rgb[mask] = mark
    return rgb


def corners_by_contrast(
    response: np.ndarray, detector: str, *, count: int, spacing: int, contrast: float
) -> np.ndarray:
    """Return the strongest corners with at least ``contrast`` times the strongest's contrast.

    Both detectors get the same cut in contrast, although their responses grow differently with
    it (``CONTRAST_POWER``). Without one, an image with few corners is filled up with noise.
    """
    return corner_peaks(
        response,
        min_distance=spacing,
        threshold_rel=contrast ** CONTRAST_POWER[detector],
        max_corners=count,
    )


def contrast_view(response: np.ndarray, detector: str) -> np.ndarray:
    """Show a corner response as image contrast (its root), its top 0.5% white."""
    contrast = np.maximum(response, 0.0) ** (1.0 / CONTRAST_POWER[detector])
    return np.clip(contrast / (np.percentile(contrast, 99.5) or 1.0), 0.0, 1.0)


def glyph_view(glyphs: np.ndarray) -> np.ndarray:
    """Show HOG glyphs with the 95th percentile of the drawn lines white.

    Scaling by the single strongest cell would leave all the others nearly black.
    """
    drawn = glyphs[glyphs > 0]
    return np.clip(glyphs / np.percentile(drawn, 95), 0.0, 1.0) if drawn.size else glyphs


def _pick(sb, label: str, options: tuple, value) -> float:
    return sb.select_slider(label, options=options, value=value)


def _edges(image: np.ndarray) -> None:
    sb = settings_sidebar()
    method = sb.radio("Detector", ("Canny", "Gradient magnitude", "Laplacian of Gaussian"))
    if method != "Laplacian of Gaussian":  # which has its own second-derivative kernel
        operator = sb.selectbox("Derivative operator", list(OPERATORS))
    base = picture(image)
    several = image.ndim == 3
    combined = " The bands are combined by Di Zenzo's gradient." if several else ""
    if method == "Canny":
        sigma = _pick(sb, "Smoothing sigma (px)", SIGMAS, 1.0)
        low = _pick(sb, "Low threshold (quantile of magnitude)", QUANTILES, 0.7)
        high = _pick(sb, "High threshold (quantile of magnitude)", QUANTILES, 0.9)
        if low >= high:
            st.warning("The low threshold must be below the high one.")
            return
        edges = canny(image, sigma, low, high, quantiles=True, operator=operator)
        result, caption = draw_mask(base, edges), "Canny edges"
        note = f"{edges.mean():.1%} of the pixels are edges.{combined}"
    elif method == "Gradient magnitude":
        magnitude, _ = gradient(image, operator)
        lo, hi = percentile_limits(magnitude, 1.0, 99.0)
        result, caption = linear_stretch(magnitude, lo, hi), f"{operator} gradient magnitude"
        note = f"Brighter: steeper change; the top 1% is white.{combined}"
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
        if several:
            note += " Computed on the mean of the bands, each scaled by its spread."
    cols = st.columns(2)
    cols[0].image(base, caption="Image", clamp=True, width="stretch")
    cols[1].image(result, caption=caption, clamp=True, width="stretch")
    st.caption(note)


def _corners(image: np.ndarray) -> None:
    sb = settings_sidebar()
    detector = sb.radio("Detector", ("Harris", "Shi-Tomasi"))
    sigma = _pick(sb, "Window sigma (px)", SIGMAS, 1.0)
    count = _pick(sb, "Strongest corners kept", (50, 100, 200, 300, 500, 1000), 300)
    spacing = _pick(sb, "Minimum spacing (px)", (2, 3, 5, 8, 12), 5)
    contrast = _pick(
        sb, "Weakest corner (share of the strongest's contrast)", CORNER_CONTRASTS, 0.05
    )
    if detector == "Harris":
        k = _pick(sb, "Harris k", (0.04, 0.05, 0.06, 0.08, 0.1, 0.15), 0.05)
        response = harris_response(image, sigma, k)
    else:
        response = shi_tomasi_response(image, sigma)
    found = corners_by_contrast(response, detector, count=count, spacing=spacing, contrast=contrast)
    cols = st.columns(2)
    cols[0].image(
        draw_points(picture(image), found[:, 0], found[:, 1], ring_radius(image.shape)),
        caption=f"{len(found)} {detector} corners",
        clamp=True,
        width="stretch",
    )
    cols[1].image(
        contrast_view(response, detector),
        caption="Corner response, as image contrast (top 0.5% white)",
        clamp=True,
        width="stretch",
    )
    if len(found) < count:
        st.caption(
            f"Only {len(found)} corners, not {count}: no others are at least {spacing} px apart"
            + (f" with {contrast:g} times the strongest corner's contrast." if contrast else ".")
        )
    else:
        st.caption(f"The {count} strongest corners, at least {spacing} px apart.")


def _hog(image: np.ndarray) -> None:
    sb = settings_sidebar()
    cell = _pick(sb, "Cell size (px)", (4, 6, 8, 12, 16), 8)
    block = _pick(sb, "Block size (cells)", (1, 2, 3, 4), 3)
    orientations = _pick(sb, "Orientation bins", (6, 8, 9, 12, 18), 9)
    histograms = cell_histograms(image, cell, orientations)
    descriptor = hog(image, cell, block, orientations)
    glyphs = hog_image(histograms, cell)
    base = picture(image)[: glyphs.shape[0], : glyphs.shape[1]]
    cols = st.columns(2)
    cols[0].image(base, caption="Image", clamp=True, width="stretch")
    cols[1].image(
        glyph_view(glyphs),
        caption="Cell histograms (lines along edges)",
        clamp=True,
        width="stretch",
    )
    st.caption(
        f"{histograms.shape[1]} x {histograms.shape[0]} cells of {cell} px, {orientations} "
        f"bins of {180 / orientations:g} degrees; descriptor of {descriptor.size} numbers "
        f"(blocks of {block} x {block} cells, L2-Hys)."
        + (" Each pixel votes with its strongest band." if image.ndim == 3 else "")
    )


def _sift(image: np.ndarray) -> None:
    sb = settings_sidebar()
    limit = _pick(sb, "Strongest keypoints shown", (100, 250, 500, 1000, 2000), 500)
    contrast = _pick(sb, "Contrast threshold", (0.01, 0.02, 0.03, 0.04, 0.06, 0.08), 0.04)
    found = sift(image, contrast_threshold=contrast)
    strongest = np.argsort(-found.response, kind="stable")[:limit]
    # A blob with several dominant directions is one keypoint per direction, all in one place.
    places = np.unique(np.column_stack([found.xy, found.size])[strongest], axis=0)
    smallest = max(2, ring_radius(image.shape) - 1)
    cols = st.columns(2)
    cols[0].image(
        draw_points(
            picture(image), places[:, 1], places[:, 0], np.maximum(places[:, 2] / 2, smallest)
        ),
        caption=f"{len(strongest)} strongest of {len(found)} SIFT keypoints, in {len(places)} "
        f"places (ring radius: scale, at least {smallest} px)",
        clamp=True,
        width="stretch",
    )
    pyramid = gaussian_scale_space(to_uint8(image), octaves=4)  # the same input as OpenCV's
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
        "Left: a place with several dominant gradient directions holds one keypoint for each, so "
        "there can be fewer rings than keypoints. "
        f"Right: the own scale space, with {len(extrema)} extrema at the same contrast threshold. "
        "OpenCV's count on the left differs by design: it first doubles the image, which adds "
        "the smallest blobs, then refines positions and rejects extrema along edges."
        + (" Both use the mean of the bands, each scaled by its spread." if image.ndim == 3 else "")
    )


def _registration_inputs(
    pair: TilePair, selection: Selection
) -> tuple[np.ndarray, np.ndarray, Grid, str]:
    """PAN and MS component on the MS grid; without an MS component, the mean of all bands."""
    ms = np.asarray(pair.ms.data, dtype=np.float64)
    if selection.ms_band is not None:
        moving = np.asarray(selection.raster.data, dtype=np.float64)
        name = f"MS band {selection.ms_band}"
    elif selection.on_ms_grid:
        moving = scaled_bands(np.asarray(selection.raster.data, dtype=np.float64)).mean(axis=2)
        name = "MS true colour (mean)"
    else:
        moving, name = scaled_bands(ms).mean(axis=2), "Mean of all MS bands"
    ms_grid = Grid.from_affine(pair.ms.transform)
    pan = resample_to_grid(
        pair.pan.data, Grid.from_affine(pair.pan.transform), ms_grid, ms.shape[:2]
    )
    return pan, moving, ms_grid, name


def displacement_table(
    found: list[Displacement], ratio: int, *, georeferenced: bool
) -> pd.DataFrame:
    """Tabulate displacements in MS pixels, and in metres (or PAN pixels without a map grid)."""
    rows = []
    for d in found:
        row = {
            "method": d.method,
            "right (MS px)": round(d.right_px, 3),
            "down (MS px)": round(d.down_px, 3),
        }
        if georeferenced:
            row |= {"east (m)": round(d.east_m, 2), "north (m)": round(d.north_m, 2)}
        else:
            row |= {
                "right (PAN px)": round(d.right_px * ratio, 2),
                "down (PAN px)": round(d.down_px * ratio, 2),
            }
        rows.append(row | {"quality": round(d.quality, 2), "support": d.support})
    return pd.DataFrame(rows)


def _registration(pair: TilePair, selection: Selection) -> None:
    pan, moving, grid, name = _registration_inputs(pair, selection)
    sb = settings_sidebar()
    right = _pick(sb, "Add a known shift: right (MS px)", SHIFTS, 0.0)
    down = _pick(sb, "Add a known shift: down (MS px)", SHIFTS, 0.0)
    if right or down:
        moving = fourier_shift(moving, down, right)
    found = measure_displacement(pan, moving, grid.pixel)
    georeferenced = pair.ms.crs is not None
    pixel = f"{grid.pixel:g} m pixels" if georeferenced else f"1 pixel = {pair.ratio} PAN pixels"
    st.subheader(f"{name} against the PAN, on the MS grid ({pixel})")
    table = displacement_table(found, pair.ratio, georeferenced=georeferenced)
    decimals = {"MS px": "%.3f", "PAN px": "%.2f", "(m)": "%.2f", "quality": "%.2f"}
    st.dataframe(
        table,
        hide_index=True,
        column_config={
            column: st.column_config.NumberColumn(format=form)
            for column in table.columns
            for unit, form in decimals.items()
            if unit in column
        },
    )
    if not selection.on_ms_grid:
        st.caption(
            "The chosen component is on the PAN's grid, so the mean of all MS bands is compared. "
            "Choose an MS band to compare that one."
        )
    if not georeferenced:
        st.caption(
            "This product is in sensor geometry: it has no map grid, so displacements are in "
            "pixels along its rows and columns, not in metres east and north."
        )
    status = "agree" if agree(found) else "differ by more than 0.5 px: treat both with caution"
    by = "both georeferencings" if georeferenced else "the two pixel grids"
    added = f"right {right:+.2f}, down {down:+.2f} MS px"
    st.caption(
        f"Displacement of the MS content relative to the PAN's (the PAN carried onto the MS grid "
        f"by {by}). The two methods {status}. Quality: phase correlation peak (0 to 1), or the "
        "share of SIFT matches that are inliers."
        + (f" Added shift: {added}." if right or down else "")
    )
    first = found[0]
    aligned = fourier_shift(moving, -first.down_px, -first.right_px)
    p = grey(pan)

    def overlay(other: np.ndarray) -> np.ndarray:
        return np.dstack([p, grey(other), p])

    if right or down:
        before = f"With the added shift ({added})"
    else:
        before = "As georeferenced" if georeferenced else "As delivered"
    cols = st.columns(2)
    for col, image, caption in (
        (cols[0], overlay(moving), before),
        (cols[1], overlay(aligned), "MS moved back by the phase-correlation estimate"),
    ):
        crop = central(image, 128)
        col.image(
            np.kron(crop, np.ones((4, 4, 1))),
            caption=f"{caption}. PAN magenta, MS green; central {crop.shape[1]} x "
            f"{crop.shape[0]} MS pixels",
            clamp=True,
            width="stretch",
        )
