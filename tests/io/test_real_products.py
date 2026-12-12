"""Checks against the real products in data/raw. Skipped when the data is not present."""

import numpy as np
import pytest

from ipstudio.core.paths import CONFIG_DIR, RAW_DIR
from ipstudio.features.edges import scaled_bands
from ipstudio.features.registration import Grid, measure_displacement, resample_to_grid
from ipstudio.io.metadata import reflectance
from ipstudio.io.sensors import load_sensors
from ipstudio.io.tiling import read_tile_pair

SENSORS = load_sensors(CONFIG_DIR / "sensors.yaml")
PRODUCTS = {
    "spot6_7": RAW_DIR / "spot6_la_crau_2024",
    "pleiades_neo": RAW_DIR / "pleiades_neo4_2024",
}
#: Position of the MS pixel centres in their PAN blocks: corner-aligned, or centre on centre.
OFFSETS = {"spot6_7": (0.0, 0.0), "pleiades_neo": (-0.5, -0.5)}


@pytest.mark.data
@pytest.mark.parametrize("sensor", sorted(PRODUCTS))
def test_real_product_tile(sensor):
    product = PRODUCTS[sensor]
    if not product.is_dir():
        pytest.skip(f"{product} not available")
    pair = read_tile_pair(product, sensor, SENSORS[sensor], (1000, 1000, 64, 64))
    assert pair.pan.data.shape == (256, 256)
    assert pair.ms_center_offset_pan_px == OFFSETS[sensor]
    assert pair.nodata_fraction == 0.0
    refl = reflectance(pair.ms)
    assert 0.0 < refl.mean() < 1.0  # top-of-atmosphere reflectance is a fraction
    # PAN brightness tracks the visible MS bands: their block means correlate strongly.
    pan_blocks = pair.pan.data.reshape(64, 4, 64, 4).mean(axis=(1, 3))
    visible = pair.ms.select(["red", "green", "blue"]).data.mean(axis=2)
    assert np.corrcoef(pan_blocks.ravel(), visible.ravel())[0, 1] > 0.8


@pytest.mark.data
def test_spot_pan_and_ms_show_the_same_ground_at_the_same_place():
    product = PRODUCTS["spot6_7"]
    if not product.is_dir():
        pytest.skip(f"{product} not available")
    pair = read_tile_pair(product, "spot6_7", SENSORS["spot6_7"], (1436, 1515, 256, 256))
    grid = Grid.from_affine(pair.ms.transform)
    pan = resample_to_grid(pair.pan.data, Grid.from_affine(pair.pan.transform), grid, (256, 256))
    found = measure_displacement(pan, scaled_bands(pair.ms.data).mean(axis=2), grid.pixel)
    assert len(found) == 2 and all(d.length_m < 0.5 for d in found)  # was 3 m
