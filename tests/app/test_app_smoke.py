"""Smoke tests: every page renders without raising, using Streamlit's headless test runner."""

from pathlib import Path

import pytest

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
MAIN = Path(__file__).resolve().parents[2] / "src" / "ipstudio" / "app" / "main.py"


def test_home_page_renders():
    app = AppTest.from_file(str(MAIN), default_timeout=30).run()
    assert not app.exception
    assert app.title[0].value == "Image Processing Studio"
    assert app.table[0].value["Stage"].tolist() == [f"S{i}" for i in range(1, 9)]


def test_data_explorer_renders_without_input():
    def page():
        from ipstudio.app.views import data_explorer

        data_explorer.render()

    app = AppTest.from_function(page, default_timeout=30).run()
    assert not app.exception
    assert app.title[0].value == "Data Explorer"


def test_scene_browser_renders():
    def page():
        from ipstudio.app.views import scene_browser

        scene_browser.render()

    app = AppTest.from_function(page, default_timeout=120).run()
    assert not app.exception
    assert app.title[0].value == "Scene Browser"


def test_tile_listing_ignores_unrelated_json(tmp_path):
    from ipstudio.app.components import list_tile_pairs

    (tmp_path / "spot6_7").mkdir()
    (tmp_path / "filtered").mkdir()
    for suffix in ("_pan.tif", "_ms.tif", ".json"):
        (tmp_path / "spot6_7" / f"tile{suffix}").write_bytes(b"")
    (tmp_path / "filtered" / "run_record.json").write_text("{}", encoding="utf-8")
    assert list(list_tile_pairs(tmp_path)) == ["spot6_7/tile"]


def test_frequency_page_renders_every_operation():
    def page():
        from ipstudio.app.views import frequency_domain

        frequency_domain.render()

    app = AppTest.from_function(page, default_timeout=120).run()
    assert not app.exception
    assert app.title[0].value == "Frequency Domain"
    type_boxes = [s for s in app.sidebar.selectbox if s.label == "Type"]
    if not type_boxes:  # no tile pairs and no upload on this machine: input prompt only
        return
    for option in type_boxes[0].options:
        next(s for s in app.sidebar.selectbox if s.label == "Type").select(option).run()
        assert not app.exception, option


def test_detail_view_renders():
    def page():
        import numpy as np

        from ipstudio.app.components import detail_view

        image = np.random.default_rng(0).integers(0, 255, size=(900, 1300, 3)).astype(np.uint8)
        detail_view(
            image, lambda w: image[w[0] : w[0] + w[2], w[1] : w[1] + w[3]] * 1.1, key="test"
        )
        detail_view(
            image,
            lambda w: image[w[0] : w[0] + w[2], w[1] : w[1] + w[3]] * 0.3,
            key="own",
            result_display=lambda crop: np.clip(crop / 255.0, 0.0, 1.0),
            result_label="own display range",
        )

    app = AppTest.from_function(page, default_timeout=60).run()
    assert not app.exception
    assert len(app.get("imgs")) >= 1 or len(app.columns) >= 3


def test_pixel_exact_row_keeps_native_size():
    import numpy as np

    from ipstudio.app.components import pixel_exact_row

    grey = np.zeros((300, 512))
    rgb = np.ones((200, 256, 3))
    markup = pixel_exact_row([("A <grey>", grey), ("B", rgb)])
    assert markup.count("<img ") == 2
    assert "width:512px; height:300px; max-width:none" in markup
    assert "width:256px; height:200px; max-width:none" in markup
    assert "flex-wrap:wrap" in markup
    assert "A &lt;grey&gt;" in markup and "<grey>" not in markup


def test_acting_period_labels():
    from ipstudio.app.views.frequency_domain import _acting_period
    from ipstudio.frequency.frequency_filters import FilterSpec
    from ipstudio.frequency.highboost import EmphasisFilter, LaplacianSharpening
    from ipstudio.frequency.notch import NotchFilter

    assert _acting_period(EmphasisFilter.highboost("gaussian", 0.08, 2.0)) == (
        12.5,
        "Boosts detail finer than",
    )
    period, label = _acting_period(FilterSpec("bandreject", "gaussian", 0.25, width=0.05))
    assert period == 4.0 and "band" in label
    assert _acting_period(LaplacianSharpening(0.5))[0] == 4.0
    one = NotchFilter(centers=((0.0, 0.25),), radius=0.02)
    assert _acting_period(one) == (4.0, "Removes a pattern with period")
    two = NotchFilter(centers=((0.0, 0.25), (0.1, 0.0)), radius=0.02, kind="pass")
    assert _acting_period(two) == (4.0, "Keeps only patterns down to period")


def test_result_display_choices_render():
    def page():
        from ipstudio.app.views import frequency_domain

        frequency_domain.render()

    app = AppTest.from_function(page, default_timeout=120).run()
    radios = [r for r in app.radio if r.label == "Result display"]
    if not radios:  # no tile pairs on this machine: input prompt only
        return
    for choice in ("Result's own range", "Equalized", "Original's range"):
        radios[0].set_value(choice).run()
        assert not app.exception, choice
        radios = [r for r in app.radio if r.label == "Result display"]


def test_nothing_to_filter_still_shows_image_and_spectrum():
    def page():
        import numpy as np

        from ipstudio.app.views.frequency_domain import _show_input_only
        from ipstudio.core.paths import CONFIG_DIR
        from ipstudio.frequency.presets import load_fft_settings

        image = np.random.default_rng(0).normal(size=(300, 500, 3))
        _show_input_only(image, "luminance", load_fft_settings(CONFIG_DIR / "fft.yaml"))

    app = AppTest.from_function(page, default_timeout=60).run()
    assert not app.exception
    assert len(app.columns) >= 3  # original, spectrum and the reading guide
    assert any("Reading the spectrum" in m.value for m in app.markdown)
    assert any("Spectrum:" in c.value for c in app.caption)


def test_fitted_interference_removal_controls_and_table():
    def page():
        import numpy as np

        from ipstudio.app.views.frequency_domain import _notch_controls, _show_peaks
        from ipstudio.core.paths import CONFIG_DIR
        from ipstudio.frequency.presets import load_fft_settings

        y, x = np.mgrid[:600, :800]
        rng = np.random.default_rng(0)
        image = (
            120
            + rng.normal(size=(600, 800)) * 3
            + 30 * np.cos(2 * np.pi * 0.0174 * y + 0.7)
            + 8 * np.cos(2 * np.pi * 0.0521 * x)
        )
        settings = load_fft_settings(CONFIG_DIR / "fft.yaml")
        operation = _notch_controls(image, settings, "synthetic", "per_band")
        _show_peaks(__import__("streamlit").session_state["notch_peaks"], operation)

    app = AppTest.from_function(page, default_timeout=120).run()
    assert not app.exception
    assert [r.value for r in app.sidebar.radio if r.label == "Removal method"] == [
        "Fitted sinusoids, optimum weighting"
    ]
    selector = next(m for m in app.sidebar.multiselect if m.label == "Peaks to remove")
    assert len(selector.value) >= 2  # both stripe patterns, selected by default
    assert app.dataframe  # the peaks table
    selector.set_value(selector.value[:1]).run()  # deselecting refits without error
    assert not app.exception


def test_frequency_page_removes_periodic_noise_end_to_end():
    """Render the whole page on a striped image with both removal methods and every display."""

    def page():
        import numpy as np

        from ipstudio.app.components import ImageSource
        from ipstudio.app.views import frequency_domain
        from ipstudio.core.types import Raster

        y, x = np.mgrid[:600, :800]
        rng = np.random.default_rng(0)
        data = np.clip(
            140
            + rng.normal(size=(600, 800)) * 3
            + 40 * np.cos(2 * np.pi * 0.0174 * y + 0.7)
            + 10 * np.cos(2 * np.pi * 0.0521 * x),
            0,
            255,
        ).astype(np.uint8)
        source = ImageSource("striped", Raster(data, ("gray",), source_dtype="uint8"))
        frequency_domain.select_image_source = lambda: source
        frequency_domain.render()

    app = AppTest.from_function(page, default_timeout=180).run()
    assert not app.exception
    next(s for s in app.sidebar.selectbox if s.label == "Type").select(
        "Notch reject (auto-detect)"
    ).run()
    assert not app.exception, app.exception
    assert any(m.label == "Periodic components removed" for m in app.metric)
    assert any("Removes" in m.label for m in app.metric)
    for display in ("Result's own range", "Equalized", "Original's range"):
        next(r for r in app.radio if r.label == "Result display").set_value(display).run()
        assert not app.exception, (display, app.exception)
    next(r for r in app.sidebar.radio if r.label == "Removal method").set_value(
        "Notch filter"
    ).run()
    assert not app.exception, app.exception


def _striped_upload():
    import numpy as np

    from ipstudio.app.components import ImageSource
    from ipstudio.core.types import Raster

    rng = np.random.default_rng(3)
    data = np.clip(rng.normal(120, 35, (300, 360)), 0, 255).astype(np.uint8)
    return ImageSource("synthetic", Raster(data, ("gray",), source_dtype="uint8"))


def test_spatial_page_runs_every_operation():
    def page():
        from ipstudio.app.views import spatial_domain
        from tests.app.test_app_smoke import _striped_upload

        spatial_domain.select_image_source = _striped_upload
        spatial_domain.render()

    app = AppTest.from_function(page, default_timeout=180).run()
    assert not app.exception, app.exception
    from ipstudio.app.views.spatial_domain import FILTERS, INTENSITY

    for name in INTENSITY:
        next(s for s in app.sidebar.selectbox if s.label == "Type").select(name).run()
        assert not app.exception, (name, app.exception)
    next(r for r in app.sidebar.radio if r.label == "Group").set_value("Filters").run()
    for name in FILTERS:
        next(s for s in app.sidebar.selectbox if s.label == "Type").select(name).run()
        assert not app.exception, (name, app.exception)
        if name in ("Gaussian", "High-boost"):
            labels = [m.label for m in app.metric]
            assert "Frequency equivalent D0" in labels and "Spatial vs frequency" in labels


def test_spatial_page_histogram_matching_on_a_tile_pair():
    def page():
        import numpy as np

        from ipstudio.app.components import ImageSource
        from ipstudio.app.views import spatial_domain
        from ipstudio.core.types import Raster
        from ipstudio.io.tiling import TilePair

        rng = np.random.default_rng(5)
        pan = Raster(rng.integers(100, 900, (256, 256)).astype(np.uint16), ("pan",))
        ms = Raster(rng.integers(50, 400, (64, 64, 2)).astype(np.uint16), ("red", "nir"))
        pair = TilePair(pan, ms, 4, (0, 0, 64, 64), (0, 0, 256, 256), (0.0, 0.0), "synthetic")
        spatial_domain.select_image_source = lambda: ImageSource("pair", tile_pair=pair)
        spatial_domain.render()

    app = AppTest.from_function(page, default_timeout=180).run()
    assert not app.exception, app.exception
    next(s for s in app.sidebar.selectbox if s.label == "Type").select("Histogram matching").run()
    assert not app.exception, app.exception
    assert any("Histogram matching to MS red" in c.value for c in app.caption)


def test_change_of_a_display_product_is_measured_against_the_displayed_original():
    import numpy as np

    from ipstudio.app.components import crop_change
    from ipstudio.spatial.enhancement import stretch

    crop = np.random.default_rng(1).integers(200, 3000, (64, 64)).astype(np.float64)
    displayed = stretch(crop, 400.0, 2500.0)  # a [0, 1] product equal to the display
    _, raw_scale = crop_change(displayed, crop)
    assert raw_scale > 100  # against raw values: a negative of the image, in the wrong units
    shown, scale = crop_change(displayed, crop, lambda c: stretch(c, 400.0, 2500.0))
    assert scale == 0.0 and np.all(shown == 0.5)  # no change, drawn as mid-grey
    brighter, scale = crop_change(displayed + 0.1, crop, lambda c: stretch(c, 400.0, 2500.0))
    assert np.isclose(scale, 0.1) and np.allclose(brighter, 1.0)


def test_spatial_page_does_not_match_a_band_to_itself():
    def page():
        import numpy as np

        from ipstudio.app.components import ImageSource
        from ipstudio.app.views import spatial_domain
        from ipstudio.core.types import Raster
        from ipstudio.io.tiling import TilePair

        rng = np.random.default_rng(5)
        pan = Raster(rng.integers(100, 900, (256, 256)).astype(np.uint16), ("pan",))
        ms = Raster(rng.integers(50, 400, (64, 64, 2)).astype(np.uint16), ("red", "nir"))
        pair = TilePair(pan, ms, 4, (0, 0, 64, 64), (0, 0, 256, 256), (0.0, 0.0), "synthetic")
        spatial_domain.select_image_source = lambda: ImageSource("pair", tile_pair=pair)
        spatial_domain.render()

    app = AppTest.from_function(page, default_timeout=180).run()
    next(s for s in app.sidebar.selectbox if s.label == "Type").select("Histogram matching").run()
    reference = next(s for s in app.sidebar.selectbox if s.label == "Reference MS band")
    assert list(reference.options) == ["red", "nir"]  # PAN: every MS band
    next(s for s in app.sidebar.selectbox if s.label == "Component").select("MS band: red").run()
    assert not app.exception, app.exception
    reference = next(s for s in app.sidebar.selectbox if s.label == "Reference MS band")
    assert list(reference.options) == ["nir"]
    assert any("Histogram matching to MS nir" in c.value for c in app.caption)


def test_change_scale_caption_reads_plainly():
    from ipstudio.app.components import change_scale_text

    assert change_scale_text(0.0) == "no change"
    assert change_scale_text(1340.4) == "black and white = ±1,340"
    assert change_scale_text(23456.0) == "black and white = ±23,456"
    assert change_scale_text(0.186) == "black and white = ±0.186"
    assert change_scale_text(12.345) == "black and white = ±12.3"


def _textured_upload():
    import numpy as np

    from ipstudio.app.components import ImageSource
    from ipstudio.core.types import Raster
    from ipstudio.spatial.filters import gaussian_blur

    rng = np.random.default_rng(4)
    texture = (
        gaussian_blur(rng.normal(size=(300, 360)), 1.5) * 25
        + gaussian_blur(rng.normal(size=(300, 360)), 8.0) * 300
    )
    data = np.clip(1000 + texture, 0, 4095).astype(np.uint16)
    return ImageSource("textured", Raster(data, ("pan",), source_dtype="uint16"))


def _textured_pair(sensor):
    import numpy as np

    from ipstudio.app.components import ImageSource
    from ipstudio.core.types import Raster
    from ipstudio.io.tiling import TilePair
    from ipstudio.spatial.filters import gaussian_blur

    rng = np.random.default_rng(6)
    pan = 1000 + gaussian_blur(rng.normal(size=(256, 256)), 1.2) * 40
    ms = 800 + gaussian_blur(rng.normal(size=(64, 64, 4)), 1.0) * 30
    pair = TilePair(
        Raster(pan.astype(np.uint16), ("pan",)),
        Raster(ms.astype(np.uint16), ("red", "green", "blue", "nir")),
        4,
        (0, 0, 64, 64),
        (0, 0, 256, 256),
        (0.0, 0.0),
        sensor,
    )
    return ImageSource(f"{sensor}/tile", tile_pair=pair)


def test_restoration_page_simulates_every_blur_and_method():
    def page():
        from ipstudio.app.views import restoration
        from tests.app.test_app_smoke import _textured_upload

        restoration.select_image_source = _textured_upload
        restoration.render()

    app = AppTest.from_function(page, default_timeout=180).run()
    assert not app.exception, app.exception
    assert app.title[0].value == "Restoration"
    from ipstudio.app.views import restoration
    from ipstudio.app.views.restoration import METHODS

    for blur in ("Sensor (Gaussian MTF)", "Motion", "Defocus"):
        next(r for r in app.sidebar.radio if r.label == "Blur").set_value(blur).run()
        for method in METHODS:
            next(s for s in app.sidebar.selectbox if s.label == "Method").select(method).run()
            assert not app.exception, (blur, method, app.exception)
            labels = [m.label for m in app.metric]
            assert "PSNR" in labels and "SSIM" in labels
    # Every threshold position is a distinct value, displayed exactly (no hidden sub-steps).
    next(s for s in app.sidebar.selectbox if s.label == "Method").select(
        "Inverse (thresholded)"
    ).run()
    threshold = next(s for s in app.sidebar.select_slider if s.label == "Threshold on |H|")
    assert list(threshold.options) == [f"{v:g}" for v in restoration.THRESHOLDS]
    scores = []
    for value in (0.005, 0.01, 0.02):
        threshold.set_value(value).run()
        assert not app.exception, app.exception
        scores.append(next(m.value for m in app.metric if m.label == "PSNR"))
        threshold = next(s for s in app.sidebar.select_slider if s.label == "Threshold on |H|")
    assert len(set(scores)) == 3  # three thresholds, three different results


def test_restoration_page_compensates_a_sensor_mtf_and_flags_restored_products():
    def page():
        from ipstudio.app.views import restoration
        from tests.app.test_app_smoke import _textured_pair

        restoration.select_image_source = lambda: _textured_pair("spot6_7")
        restoration.render()

    app = AppTest.from_function(page, default_timeout=180).run()
    next(r for r in app.sidebar.radio if r.label == "Mode").set_value(
        "Sharpen a real image (MTF compensation)"
    ).run()
    assert not app.exception, app.exception
    assert any("already restored" in w.value for w in app.warning)  # SPOT 6: deconvolved
    from ipstudio.app.views.restoration import REAL_METHODS

    for method in REAL_METHODS:
        next(s for s in app.sidebar.selectbox if s.label == "Method").select(method).run()
        assert not app.exception, (method, app.exception)
    next(s for s in app.sidebar.selectbox if s.label == "Component").select("MS band: nir").run()
    assert not app.exception, app.exception
    assert any(m.label == "MTF compensated" and m.value.startswith("0.275") for m in app.metric)


def test_restoration_page_asks_for_an_mtf_when_the_sensor_is_unknown():
    def page():
        from ipstudio.app.views import restoration
        from tests.app.test_app_smoke import _textured_pair

        restoration.select_image_source = lambda: _textured_pair("unknown_sensor")
        restoration.render()

    app = AppTest.from_function(page, default_timeout=180).run()
    next(r for r in app.sidebar.radio if r.label == "Mode").set_value(
        "Sharpen a real image (MTF compensation)"
    ).run()
    assert not app.exception, app.exception
    chooser = next(s for s in app.sidebar.selectbox if s.label == "Sensor MTF")
    assert "Custom" in chooser.options and "sentinel2_l1c" in chooser.options
    chooser.select("sentinel2_l1c").run()
    assert not app.exception, app.exception
    assert not app.warning  # Sentinel-2 products are not deconvolved


def test_features_page_renders_every_view():
    def page():
        from ipstudio.app.views import features

        features.render()

    app = AppTest.from_function(page, default_timeout=180).run()
    assert not app.exception
    assert app.title[0].value == "Features"
    feature = [r for r in app.sidebar.radio if r.label == "Feature"]
    if not feature:  # no tile pairs and no upload on this machine: input prompt only
        return
    for view in feature[0].options:
        next(r for r in app.sidebar.radio if r.label == "Feature").set_value(view).run()
        assert not app.exception, view
        detectors = [r for r in app.sidebar.radio if r.label == "Detector"]
        for detector in detectors[0].options if detectors else []:
            next(r for r in app.sidebar.radio if r.label == "Detector").set_value(detector).run()
            assert not app.exception, (view, detector)


def test_features_registration_recovers_an_added_shift():
    def page():
        from ipstudio.app.views import features

        features.render()

    app = AppTest.from_function(page, default_timeout=180).run()
    feature = [r for r in app.sidebar.radio if r.label == "Feature"]
    if not feature:
        return
    feature[0].set_value("Registration (PAN against MS)").run()
    table = app.dataframe[0].value
    base = table.set_index("method")["right (MS px)"]
    shift = next(s for s in app.sidebar.select_slider if s.label.endswith("right (MS px)"))
    shift.set_value(1.0).run()
    assert not app.exception
    moved = app.dataframe[0].value.set_index("method")["right (MS px)"]
    for method in moved.index:
        assert abs(moved[method] - base[method] - 1.0) < 0.05, method


def test_feature_drawing_helpers():
    import numpy as np

    from ipstudio.app.views.features import central, draw_mask, draw_points

    base = np.zeros((40, 50))
    rgb = draw_points(base, np.array([20.0]), np.array([25.0]), 5)
    assert rgb.shape == (40, 50, 3) and rgb[20, 30, 0] == 1.0 and rgb[20, 25, 0] == 0.0
    mask = np.zeros((40, 50), dtype=bool)
    mask[3, 4] = True
    assert draw_mask(base, mask)[3, 4, 0] == 1.0
    assert central(np.zeros((100, 60)), 32).shape == (32, 32)
    assert central(np.zeros((10, 60)), 32).shape == (10, 32)
