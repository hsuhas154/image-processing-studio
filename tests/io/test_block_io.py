import numpy as np
import pytest
from affine import Affine
from scipy import ndimage

from ipstudio.core.blocks import BlockOperation
from ipstudio.core.planning import ExecutionPlan
from ipstudio.core.statistics import HistogramAccumulator, MomentsAccumulator
from ipstudio.core.types import Raster
from ipstudio.io.block_io import RasterSource, process_raster, reduce_raster
from ipstudio.io.overview import read_overview
from ipstudio.io.raster_io import read_raster, write_geotiff

TRANSFORM = Affine(1.5, 0, 657071.25, 0, -1.5, 4837554.75)


@pytest.fixture
def scene(tmp_path, rng):
    data = rng.integers(1, 4096, size=(300, 260, 2)).astype(float)
    data[:20, :30] = 0  # nodata corner
    raster = Raster(
        data,
        ("red", "nir"),
        nodata=0.0,
        transform=TRANSFORM,
        crs="EPSG:32631",
        source_dtype="uint16",
    )
    return write_geotiff(tmp_path / "scene.tif", raster), data


def test_streamed_filter_matches_in_memory_and_keeps_georeferencing(scene, tmp_path):
    path, data = scene

    def blur(a):
        return ndimage.gaussian_filter(a, (2, 2, 0), mode="reflect", truncate=4.0)

    with RasterSource(path, band_names=("red", "nir")) as source:
        report, _ = process_raster(
            source,
            BlockOperation(blur, halo=8, name="blur"),
            tmp_path / "out.tif",
            dtype="float64",
            plan=ExecutionPlan("blocked", 0, 0, block_size=64, workers=3),
        )
    out = read_raster(tmp_path / "out.tif")
    expected = blur(data)
    expected[:20, :30] = 0.0
    np.testing.assert_allclose(out.data, expected, atol=1e-9)
    assert out.transform == TRANSFORM and out.crs == "EPSG:32631"
    assert out.band_names == ("red", "nir") and report.blocks == 5 * 5


def test_stacked_single_band_files(tmp_path, rng):
    bands = [rng.integers(0, 100, size=(50, 40)).astype(float) for _ in range(3)]
    paths = []
    for i, band in enumerate(bands):
        paths.append(
            write_geotiff(
                tmp_path / f"b{i}.tif",
                Raster(band, ("b",), transform=TRANSFORM, source_dtype="uint16"),
            )
        )
    with RasterSource(paths, band_names=("blue", "green", "red")) as source:
        np.testing.assert_array_equal(
            source.read((10, 5, 4, 6)), np.stack(bands, axis=2)[10:14, 5:11]
        )
    wrong = write_geotiff(
        tmp_path / "w.tif",
        Raster(bands[0][:40], ("b",), transform=TRANSFORM, source_dtype="uint16"),
    )
    with pytest.raises(ValueError, match="not on the grid"):
        RasterSource([paths[0], wrong])


def test_two_pass_statistics_over_file(scene):
    path, data = scene
    valid = data[~np.all(data == 0, axis=2)]
    hist, moments = HistogramAccumulator(2, nodata=0.0), MomentsAccumulator(2, nodata=0.0)

    def update(block):
        hist.update(block)
        moments.update(block)

    with RasterSource(path) as source:
        reduce_raster(source, update, block_size=70, workers=4)
    np.testing.assert_array_equal(
        hist.percentiles([2, 98]), np.percentile(valid, [2, 98], axis=0, method="lower").T
    )
    np.testing.assert_allclose(moments.mean, valid.mean(axis=0), rtol=1e-12)


def test_overview_scales_transform(scene):
    path, _ = scene
    preview = read_overview(path, max_size=100, band_names=("red", "nir"))
    assert max(preview.data.shape[:2]) <= 100
    assert preview.attrs["full_shape"] == (300, 260)
    x, y = preview.transform * (preview.width, preview.height)
    assert (x, y) == pytest.approx(TRANSFORM * (260, 300))
