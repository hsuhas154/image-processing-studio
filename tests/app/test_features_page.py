"""Features page and shared component menu: what is offered, drawn and stated."""

import numpy as np
import pytest
from affine import Affine

from ipstudio.app.processing import component_options
from ipstudio.app.views import features
from ipstudio.core.types import Raster
from ipstudio.features.corners import harris_response, shi_tomasi_response
from ipstudio.features.registration import Displacement
from ipstudio.io.samples import available_tiles
from ipstudio.io.tiling import TilePair

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
TILES = {folder.name: f"{folder.name}/{name}" for folder, name in available_tiles()}


def _raster(names, size, pixel, rng, crs="EPSG:32631"):
    data = rng.uniform(0, 1000, size=(size, size, len(names)))
    data = data[:, :, 0] if len(names) == 1 else data
    return Raster(data, names, transform=Affine(pixel, 0, 0, 0, -pixel, 0), crs=crs)


def _pair(rng, ms_names, hr_names=None):
    return TilePair(
        _raster(("pan",), 64, 10.0, rng),
        _raster(ms_names, 32, 20.0, rng),
        2,
        (0, 0, 32, 32),
        (0, 0, 64, 64),
        (0.0, 0.0),
        "synthetic",
        _raster(hr_names, 64, 10.0, rng) if hr_names else None,
    )


def test_menu_offers_true_colour_from_the_high_resolution_bands(rng):
    pair = _pair(rng, ("red_edge1", "swir1"), ("blue", "green", "red", "nir"))
    options = component_options(pair, "tile")
    colour = options["10 m true colour (red, green, blue)"]
    np.testing.assert_array_equal(colour.raster.data, pair.hr_bands.data[:, :, [2, 1, 0]])
    assert not colour.on_ms_grid and colour.ms_band is None
    assert "10 m band: nir" in options and "MS true colour (red, green, blue)" not in options
    assert options["MS band: swir1"].ms_band == "swir1" and options["MS band: swir1"].on_ms_grid


def test_menu_keeps_the_ms_true_colour_of_a_native_pan_sensor(rng):
    options = component_options(_pair(rng, ("red", "green", "blue", "nir")), "tile")
    assert options["MS true colour (red, green, blue)"].on_ms_grid
    assert len({o.key for o in options.values()}) == len(options)


def test_three_bands_are_shown_and_marked_in_colour(rng):
    image = rng.uniform(0, 1, size=(40, 50, 3)) * [1.0, 10.0, 100.0]
    shown = features.picture(image)
    assert shown.shape == (40, 50, 3) and not np.allclose(shown[..., 0], shown[..., 1])
    assert features.picture(image[..., 0]).ndim == 2  # PAN and single bands stay grey
    assert features.picture(np.dstack([image, image[..., 0]])).ndim == 2  # four bands: grey
    mask = np.zeros((40, 50), dtype=bool)
    mask[3, 4] = True
    marked = features.draw_mask(shown, mask)
    np.testing.assert_array_equal(marked[3, 4], features.MARK_ON_COLOUR)
    np.testing.assert_allclose(marked[10, 10], shown[10, 10] * 0.7)


def test_rings_keep_their_size_on_screen():
    # every image is shown equally wide: the share of the width is the size on screen
    shares = [(2 * features.ring_radius((n, n)) + 1) / n for n in (512, 768, 1024)]
    assert min(shares) > 0.016 and max(shares) / min(shares) < 1.1
    assert features.ring_radius((256, 256)) == 3


def test_every_corner_gets_its_own_visible_ring():
    rows, cols = np.array([100.0, 100.0, 400.0]), np.array([100.0, 106.0, 700.0])
    radius = features.ring_radius((768, 768))
    marked = features.draw_points(np.zeros((768, 768)), rows, cols, radius)
    for r, c in zip(rows.astype(int), cols.astype(int), strict=True):
        top = marked[r - radius, c]
        np.testing.assert_array_equal(top, features.MARK)


def test_corner_cut_keeps_the_same_corners_for_both_detectors_and_drops_noise(rng):
    image = rng.normal(scale=0.2, size=(120, 120))  # weak texture everywhere
    image[40:80, 40:80] += 100.0  # one square: four corners
    for detector, response in (
        ("Harris", harris_response(image, 1.0)),
        ("Shi-Tomasi", shi_tomasi_response(image, 1.0)),
    ):
        kept = features.corners_by_contrast(response, detector, count=100, spacing=5, contrast=0.05)
        everything = features.corners_by_contrast(
            response, detector, count=100, spacing=5, contrast=0.0
        )
        assert len(kept) == 4 and len(everything) > 50, detector


def test_one_extreme_value_does_not_blacken_the_panels(rng):
    response = rng.uniform(0.5, 1.0, size=(100, 100))
    response[50, 50] = 1e9
    assert np.median(features.contrast_view(response, "Harris")) > 0.5
    glyphs = np.zeros((100, 100))
    glyphs[::4, ::4] = rng.uniform(0.5, 1.0, size=(25, 25))
    glyphs[0, 0] = 1e9
    view = features.glyph_view(glyphs)
    assert np.median(view[view > 0]) > 0.5 and view.max() == 1.0
    assert features.glyph_view(np.zeros((8, 8))).max() == 0.0


def test_displacements_are_in_metres_only_on_a_map_grid():
    found = [Displacement("phase correlation", 0.6, -1.2, 0.1, 0.2, 0.9, 100)]
    on_map = features.displacement_table(found, 4, georeferenced=True)
    assert on_map["east (m)"][0] == 0.6 and on_map["north (m)"][0] == -1.2
    sensor = features.displacement_table(found, 4, georeferenced=False)
    assert not [c for c in sensor.columns if "(m)" in c]
    assert sensor["right (PAN px)"][0] == 0.4 and sensor["down (PAN px)"][0] == 0.8


def _open(view: str) -> "AppTest":
    script = f"from ipstudio.app.views import {view}\n{view}.render()\n"
    return AppTest.from_string(script, default_timeout=180).run()


def _widget(app, kind: str, label: str):
    return next(w for w in getattr(app.sidebar, kind) if w.label == label)


def _captions(app) -> str:
    return " ".join(c.value for c in app.caption)


@pytest.mark.skipif("sentinel2_l1c" not in TILES, reason="Sentinel-2 tile not on this machine")
@pytest.mark.parametrize("view", ["features", "spatial_domain", "frequency_domain", "restoration"])
def test_every_page_processes_the_sentinel2_true_colour(view):
    app = _open(view)
    _widget(app, "selectbox", "Tile pair").select(TILES["sentinel2_l1c"]).run()
    _widget(app, "selectbox", "Component").select("10 m true colour (red, green, blue)").run()
    assert not app.exception


@pytest.mark.skipif("pleiades_neo" not in TILES, reason="Pleiades Neo tile not on this machine")
def test_registration_of_a_sensor_geometry_product_claims_no_metres():
    app = _open("features")
    _widget(app, "selectbox", "Tile pair").select(TILES["pleiades_neo"]).run()
    _widget(app, "radio", "Feature").set_value("Registration (PAN against MS)").run()
    assert not app.exception
    assert "4 PAN pixels" in app.subheader[0].value and " m pixels" not in app.subheader[0].value
    assert not [c for c in app.dataframe[0].value.columns if "(m)" in c]
    assert "sensor geometry" in _captions(app)


@pytest.mark.skipif("landsat8_9_oli" not in TILES, reason="Landsat 8 tile not on this machine")
def test_notes_and_controls_match_the_chosen_detector_and_component():
    app = _open("features")
    _widget(app, "selectbox", "Tile pair").select(TILES["landsat8_9_oli"]).run()
    _widget(app, "radio", "Detector").set_value("Gradient magnitude").run()
    assert "Di Zenzo" not in _captions(app)  # PAN: one band
    _widget(app, "selectbox", "Component").select("MS true colour (red, green, blue)").run()
    assert "Di Zenzo" in _captions(app)
    _widget(app, "radio", "Detector").set_value("Laplacian of Gaussian").run()
    assert "Derivative operator" not in [s.label for s in app.sidebar.selectbox]
    assert not app.exception


@pytest.mark.skipif("spot6_7" not in TILES, reason="SPOT 6 tile not on this machine")
def test_sift_draws_one_ring_per_place_and_says_how_many(monkeypatch):
    drawn = []
    original = features.draw_points
    monkeypatch.setattr(
        features,
        "draw_points",
        lambda *a: drawn.append(set(zip(*a[1:], strict=True))) or original(*a),
    )
    captions = []
    real_image = features.st.delta_generator.DeltaGenerator.image
    monkeypatch.setattr(
        features.st.delta_generator.DeltaGenerator,
        "image",
        lambda self, *a, **k: captions.append(k.get("caption", "")) or real_image(self, *a, **k),
    )
    app = _open("features")
    _widget(app, "selectbox", "Tile pair").select(TILES["spot6_7"]).run()
    _widget(app, "selectbox", "Component").select("MS true colour (red, green, blue)").run()
    _widget(app, "radio", "Feature").set_value("SIFT keypoints").run()
    assert not app.exception
    caption = next(c for c in reversed(captions) if "SIFT keypoints" in c)
    places = int(caption.split(" in ")[1].split()[0])
    assert caption.startswith("500 strongest of ") and places == len(drawn[-1]) < 500


@pytest.mark.skipif("sentinel2_l1c" not in TILES, reason="Sentinel-2 tile not on this machine")
def test_simulated_restoration_labels_its_input_as_degraded():
    app = _open("restoration")
    assert not app.exception
    html = " ".join(str(h.proto) for h in app.get("html"))
    assert "Degraded, 1:1" in html and "Original, 1:1" not in html
    assert "one band at a time" not in _captions(app)  # the PAN has only one
    _widget(app, "selectbox", "Tile pair").select(TILES["sentinel2_l1c"]).run()
    _widget(app, "selectbox", "Component").select("10 m true colour (red, green, blue)").run()
    assert "one band at a time, now red" in _captions(app)
    _widget(app, "selectbox", "Band").select("blue").run()
    assert "one band at a time, now blue" in _captions(app)
