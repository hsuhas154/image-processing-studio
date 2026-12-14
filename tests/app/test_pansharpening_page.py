"""Pan-Sharpening page: both scales, every method, and what it reports on real tiles."""

import pytest

from ipstudio.fusion.pansharpening import METHODS
from ipstudio.io.samples import available_tiles

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
TILES = {folder.name: f"{folder.name}/{name}" for folder, name in available_tiles()}
needs_tiles = pytest.mark.skipif(not TILES, reason="no tiles on this machine")
SCRIPT = "from ipstudio.app.views import pan_sharpening\npan_sharpening.render()\n"

PAIR = """
import numpy as np
from affine import Affine
from ipstudio.app.components import ImageSource
from ipstudio.app.views import pan_sharpening
from ipstudio.core.types import Raster
from ipstudio.fusion.resolution import Geometry, degrade_to_ms
from ipstudio.io.tiling import TilePair
from ipstudio.spatial.filters import gaussian_blur

rng = np.random.default_rng(4)
base, plants = (
    sum(gaussian_blur(rng.normal(size=(320, 320)), s) * s for s in (0.8, 2.0, 6.0))
    for _ in range(2)
)
scene = np.dstack([1200 + 200 * base, 1000 + 150 * base, 3000 + 300 * plants + 100 * base])
names = ("red", "green", "nir")
scale = {b: (1e-4, 0.0) for b in (*names, "pan")}
def raster(data, names, size):
    return Raster(data, names, transform=Affine(size, 0, 0, 0, -size, 0), crs="EPSG:32631",
                  attrs={"radiometry": {b: scale[b] for b in names}})
pair = TilePair(
    pan=raster(scene[:, :, :2].mean(axis=2), ("pan",), 1.0),
    ms=raster(degrade_to_ms(scene, Geometry(4, (0.0, 0.0), 2.0)), names, 4.0),
    ratio=4, ms_window=(0, 0, 80, 80), pan_window=(0, 0, 320, 320),
    ms_center_offset_pan_px=(0.0, 0.0), sensor="made up",
)
pan_sharpening.select_image_source = lambda: ImageSource("made", tile_pair=pair)
pan_sharpening.render()
"""


def _widget(app, kind, label):
    return next(w for w in getattr(app.sidebar, kind) if w.label == label)


def _metrics(app):
    return {m.label: m.value for m in app.metric}


def test_a_made_up_pair():
    app = AppTest.from_string(PAIR, default_timeout=120).run()
    assert not app.exception
    assert "blurred by 2.0" in app.caption[0].value or "blurred by 1.9" in app.caption[0].value
    assert next(iter(_metrics(app))) == "QNR"
    reduced, full = (d.value for d in app.dataframe)
    assert len(reduced) == len(full) == len(METHODS)
    by_error = reduced.set_index("method")["ERGAS"]
    assert by_error["MTF filter, regression (shown)"] < 0.8 * by_error["Interpolated MS"]
    views = _widget(app, "selectbox", "Show as").options
    assert views[:2] == ["False colour (vegetation red)", "NDVI"]
    for view in views:
        _widget(app, "selectbox", "Show as").select(view).run()
        assert not app.exception, view
    _widget(app, "radio", "Scale").set_value("Reduced resolution (answer known)").run()
    assert not app.exception
    assert _metrics(app)["ERGAS (error)"] == f"{by_error['MTF filter, regression (shown)']:.2f}"


def test_every_method_and_strength():
    app = AppTest.from_string(PAIR, default_timeout=120).run()
    for method in _widget(app, "selectbox", "Method").options:
        _widget(app, "selectbox", "Method").select(method).run()
        assert not app.exception, method
        offered = [s.label for s in app.sidebar.slider]
        assert ("Strength of the detail" in offered) == (method != "Interpolated MS")
    _widget(app, "selectbox", "Method").select("PCA").run()
    _widget(app, "slider", "Strength of the detail").set_value(0.0).run()
    assert not app.exception and not any(m.delta for m in app.metric)
    # The table is for strength 1, so no row is the one in the pictures.
    assert not any("(shown)" in m for m in app.dataframe[0].value["method"])


def test_composites_of_invisible_bands_say_what_they_show():
    app = AppTest.from_string(PAIR, default_timeout=120).run()
    notes = [c.value for c in app.caption if "not natural colours" in c.value]
    assert (
        len(notes) == 1 and "'nir' is shown as red, 'red' as green and 'green' as blue" in notes[0]
    )
    _widget(app, "selectbox", "Show as").select("Band: red").run()
    assert not any("not natural colours" in c.value for c in app.caption)


def test_an_upload_is_not_a_pair():
    script = PAIR.replace('ImageSource("made", tile_pair=pair)', 'ImageSource("u", image=pair.ms)')
    app = AppTest.from_string(script, default_timeout=120).run()
    assert not app.exception and "tile pair" in app.info[0].value


@needs_tiles
@pytest.mark.parametrize("sensor", sorted(TILES))
def test_every_sensor(sensor):
    app = AppTest.from_string(SCRIPT, default_timeout=300).run()
    _widget(app, "selectbox", "Tile pair").select(TILES[sensor]).run()
    assert not app.exception and not app.warning
    reduced = app.dataframe[0].value.set_index("method")
    assert reduced["ERGAS"].idxmin() != "Interpolated MS"
    assert ("NDVI error" in reduced) == (sensor != "sentinel2_l1c")
