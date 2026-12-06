"""Checks against the real products in data/raw. Skipped when the data is not present."""

import numpy as np
import pytest

from ipstudio.core.paths import CONFIG_DIR, RAW_DIR
from ipstudio.io.metadata import reflectance
from ipstudio.io.sensors import load_sensors
from ipstudio.io.tiling import read_tile_pair

SENSORS = load_sensors(CONFIG_DIR / "sensors.yaml")
PRODUCTS = {
    "spot6_7": RAW_DIR / "spot6_la_crau_2024",
    "pleiades_neo": RAW_DIR / "pleiades_neo4_2024",
}


@pytest.mark.data
@pytest.mark.parametrize("sensor", sorted(PRODUCTS))
def test_real_product_tile(sensor):
    product = PRODUCTS[sensor]
    if not product.is_dir():
        pytest.skip(f"{product} not available")
    pair = read_tile_pair(product, sensor, SENSORS[sensor], (1000, 1000, 64, 64))
    assert pair.pan.data.shape == (256, 256)
    assert pair.ms_center_offset_pan_px == (-0.5, -0.5)
    assert pair.nodata_fraction == 0.0
    refl = reflectance(pair.ms)
    assert 0.0 < refl.mean() < 1.0  # top-of-atmosphere reflectance is a fraction
    # PAN brightness tracks the visible MS bands: their block means correlate strongly.
    pan_blocks = pair.pan.data.reshape(64, 4, 64, 4).mean(axis=(1, 3))
    visible = pair.ms.select(["red", "green", "blue"]).data.mean(axis=2)
    assert np.corrcoef(pan_blocks.ravel(), visible.ravel())[0, 1] > 0.8
