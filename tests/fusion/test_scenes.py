import numpy as np
import pytest
from affine import Affine

from ipstudio.core.blocks import ArraySink, process_blocks
from ipstudio.core.types import Raster
from ipstudio.features.alignment import align_bands
from ipstudio.fusion.pansharpening import METHODS, Statistics, apply_method, prepare
from ipstudio.fusion.resolution import Geometry, degrade_to_ms
from ipstudio.fusion.scenes import (
    PanMsSource,
    measure_blur,
    sample_statistics,
    sharpening_operation,
)
from ipstudio.io.block_io import RasterSource
from ipstudio.io.raster_io import write_geotiff
from ipstudio.spatial.filters import gaussian_blur

GEOMETRY = Geometry(4, (-0.5, -0.5), 2.0)


@pytest.fixture
def scene(rng):
    size = (384, 320)
    base = sum(gaussian_blur(rng.normal(size=size), s) * s for s in (0.8, 2.5, 7.0))
    other = gaussian_blur(rng.normal(size=size), 3.0) * 3
    return np.dstack([1500 + 300 * base, 1200 + 200 * base, 3000 + 400 * other + 100 * base])


def _files(tmp_path, pan, ms, pan_corner=(0.0, 0.0), ms_corner=(-0.5, -0.5)):
    """Write a pair whose MS pixels are 4 units wide and whose corners are given as (x, y)."""
    pan_t = Affine(1, 0, pan_corner[0], 0, -1, -pan_corner[1])
    ms_t = Affine(4, 0, ms_corner[0], 0, -4, -ms_corner[1])
    for name, data, transform in (("pan", pan, pan_t), ("ms", ms, ms_t)):
        names = ("pan",) if data.ndim == 2 else ("red", "green", "nir")
        raster = Raster(data, names, transform=transform, crs="EPSG:32631", source_dtype="float64")
        write_geotiff(tmp_path / f"{name}.tif", raster, dtype="float64")
    return RasterSource(tmp_path / "pan.tif"), RasterSource(tmp_path / "ms.tif")


@pytest.fixture
def pair(scene):
    return scene[:, :, :2].mean(axis=2), degrade_to_ms(scene, GEOMETRY)


def _source(files, **settings):
    scale = [(1e-4, 0.0)]
    return PanMsSource(*files, 4, pan_radiometry=scale, ms_radiometry=scale * 3, **settings)


def test_any_window_equals_the_whole_scene(tmp_path, pair):
    pan, ms = pair
    source = _source(_files(tmp_path, pan, ms), sigma=2.0)
    assert source.shape == pan.shape and source.geometry == GEOMETRY
    whole = prepare(pan * 1e-4, ms * 1e-4, GEOMETRY).stack()
    for window in ((0, 0, *pan.shape), (0, 0, 50, 70), (101, 37, 90, 111), (330, 250, 54, 70)):
        r, c, h, w = window
        np.testing.assert_allclose(
            source.read(window), whole[r : r + h, c : c + w], rtol=1e-10, err_msg=str(window)
        )


@pytest.mark.parametrize("method", METHODS)
def test_blocks_equal_the_whole_image(tmp_path, pair, method):
    pan, ms = pair
    source = _source(_files(tmp_path, pan, ms), sigma=2.0)
    prepared = prepare(pan * 1e-4, ms * 1e-4, GEOMETRY)
    statistics = Statistics.of(prepared)
    sink = ArraySink(*source.shape)
    operation = sharpening_operation(method, statistics, 4)
    process_blocks(source, operation, sink, block_size=128, workers=2, nodata=0.0)
    expected = apply_method(method, prepared, statistics, 4)
    np.testing.assert_allclose(sink.result, expected, rtol=1e-8, atol=1e-10)


def test_only_common_ground_is_used(tmp_path, pair):
    """The PAN starts two MS pixels into the MS image and ends before it does."""
    pan, ms = pair
    files = _files(tmp_path, pan[8:-13, 8:], ms, pan_corner=(8.0, 8.0))
    source = _source(files, sigma=2.0)
    assert source.shape == (384 - 8 - 16, 320 - 8)  # whole MS pixels only
    assert (source.transform.c, source.transform.f) == (8.0, -8.0)
    assert source.geometry.offset == (-0.5, -0.5)
    whole = prepare(pan * 1e-4, ms * 1e-4, GEOMETRY).stack()
    np.testing.assert_allclose(source.read((60, 60, 100, 100)), whole[68:168, 68:168], rtol=1e-10)


def test_missing_data_stays_missing_and_does_not_spread(tmp_path, pair):
    pan, ms = (np.round(a) for a in pair)
    ms[:10], pan[:, :20] = 0, 0
    source = _source(_files(tmp_path, pan, ms), nodata=0.0, sigma=2.0)
    statistics = sample_statistics(source, side=64, count=16)
    operation = sharpening_operation("MTF filter, regression", statistics, 4, scale=10_000.0)
    sink = ArraySink(*source.shape)
    process_blocks(source, operation, sink, block_size=128, nodata=0.0)
    missing = np.all(sink.result == 0, axis=2)
    assert missing[:40].all() and missing[:, :20].all()
    assert not missing[52:, 21:].any() and sink.result[60:, 40:].min() >= 1
    assert sink.result[60:, 40:].mean() == pytest.approx(ms[15:, 10:].mean(), rel=0.05)


def test_shifted_bands_are_moved_back_the_same_in_any_window(tmp_path, pair):
    pan, ms = pair
    shifts = [(0.6, -0.4), (0.0, 0.0), (0.0, 1.3)]
    source = _source(_files(tmp_path, pan, ms), sigma=2.0)
    source.band_shifts = shifts
    whole = prepare(pan * 1e-4, align_bands(ms, shifts) * 1e-4, GEOMETRY).stack()
    for window in ((0, 0, *pan.shape), (101, 37, 90, 111), (330, 250, 54, 70)):
        r, c, h, w = window
        np.testing.assert_allclose(source.read(window), whole[r : r + h, c : c + w], rtol=1e-9)


def test_scene_measurements(tmp_path, pair):
    source = _source(_files(tmp_path, *pair), sigma=1.0)
    assert measure_blur(source, side=64, count=4) == pytest.approx(2.0, rel=0.03)
    source.set_blur(2.0)
    sampled = sample_statistics(source, side=128, count=9)
    exact = Statistics.of(prepare(pair[0] * 1e-4, pair[1] * 1e-4, GEOMETRY))
    np.testing.assert_allclose(sampled.mean, exact.mean, rtol=0.05)


def test_synthetic_pan_and_validation(tmp_path, pair):
    pan, ms = pair
    _, coarse = _files(tmp_path, pan, ms)
    two = Raster(
        np.dstack([pan - 100, pan + 100]),
        ("a", "b"),
        transform=Affine(1, 0, 0, 0, -1, 0),
        crs="EPSG:32631",
        source_dtype="float64",
    )
    write_geotiff(tmp_path / "two.tif", two, dtype="float64")
    source = PanMsSource(RasterSource(tmp_path / "two.tif"), coarse, 4, sigma=2.0)
    np.testing.assert_allclose(source.read((40, 40, 20, 20))[:, :, 0], pan[40:60, 40:60])
    with pytest.raises(ValueError):
        sharpening_operation("best", Statistics(np.zeros(5), np.eye(5)), 4)
