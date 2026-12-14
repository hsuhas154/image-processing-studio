"""Image Fusion page: both kinds of pair, what it offers and what it reports."""

import numpy as np
import pytest

from ipstudio.fusion.methods import METHODS
from ipstudio.io.samples import available_tiles

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
TILES = {folder.name: f"{folder.name}/{name}" for folder, name in available_tiles()}
BANDS = "Two bands (no reference)"
needs_tiles = pytest.mark.skipif(not TILES, reason="no tiles on this machine")

UPLOAD = """
import numpy as np
from ipstudio.app.components import ImageSource
from ipstudio.app.views import image_fusion
from ipstudio.core.types import Raster
from ipstudio.spatial.filters import gaussian_blur

rng = np.random.default_rng(4)
bands = [gaussian_blur(rng.normal(size=(300, 280)), s) * 100 * s + 500 for s in (1.0, 2.0, 3.0)]
data = np.dstack(bands)[:, :, :{count}]
data = data[:, :, 0] if {count} == 1 else data
raster = Raster(data, ("red", "green", "nir")[:{count}])
image_fusion.select_image_source = lambda: ImageSource("upload", image=raster)
image_fusion.render()
"""


def _widget(app, kind, label):
    return next(w for w in getattr(app.sidebar, kind) if w.label == label)


def _metrics(app):
    return {m.label: m.value for m in app.metric}


def test_focus_pair_of_an_upload_scores_every_method():
    app = AppTest.from_string(UPLOAD.format(count=3), default_timeout=120).run()
    assert not app.exception
    table = app.dataframe[0].value
    assert len(table) == len(METHODS)
    values = table["PSNR (dB)"].to_numpy()
    assert values[2:].min() > values[:2].max() and values.argmax() == len(METHODS) - 1
    assert _metrics(app)["PSNR"] == f"{values[-1]:.1f} dB"
    for method in METHODS:
        _widget(app, "selectbox", "Method").select(method).run()
        assert not app.exception, method
        labels = [s.label for s in app.sidebar.select_slider]
        assert ("Levels" in labels) == ("," in method)
        assert ("Energy window (coefficients)" in labels) == method.endswith("energy")
        assert f"{method} (shown)" in list(app.dataframe[0].value["method"])
        assert ("set in the sidebar" in app.caption[-1].value) == method.endswith("energy")


def test_two_bands_of_an_upload():
    app = AppTest.from_string(UPLOAD.format(count=3), default_timeout=120).run()
    _widget(app, "radio", "Image pair").set_value(BANDS).run()
    assert not app.exception
    assert _widget(app, "selectbox", "First band").value == "red"
    assert _widget(app, "selectbox", "Second band").value == "nir"
    assert "PSNR" not in _metrics(app) and "Edges kept of nir" in _metrics(app)


def test_two_bands_need_two_bands():
    app = AppTest.from_string(UPLOAD.format(count=1), default_timeout=120).run()
    _widget(app, "radio", "Image pair").set_value(BANDS).run()
    assert not app.exception and "one band" in app.info[0].value


@needs_tiles
@pytest.mark.parametrize("sensor", sorted(TILES))
def test_every_sensor_offers_red_and_near_infrared(sensor):
    script = "from ipstudio.app.views import image_fusion\nimage_fusion.render()\n"
    app = AppTest.from_string(script, default_timeout=120).run()
    _widget(app, "selectbox", "Tile pair").select(TILES[sensor]).run()
    assert not app.exception
    gains = [m.delta for m in app.metric if m.label == "PSNR"]
    assert float(gains[0].split()[0]) > 5
    _widget(app, "radio", "Image pair").set_value(BANDS).run()
    assert not app.exception
    names = [_widget(app, "selectbox", f"{k} band").value for k in ("First", "Second")]
    assert [n.split(": ")[-1] for n in names] == ["red", "nir"]
    table = app.dataframe[0].value
    assert np.argmax(table["Q(AB/F)"]) == len(METHODS) - 1
