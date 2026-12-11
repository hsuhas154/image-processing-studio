from pathlib import Path

import numpy as np
import pytest

from ipstudio.features.registration import Grid

RAW = Path(__file__).resolve().parents[2] / "data" / "raw"
PRODUCT = next(RAW.glob("pleiades_neo4_2024/**/IMG_PNEO*_PAN_*_R1C1.JP2"), None)


@pytest.mark.skipif(PRODUCT is None, reason="Pleiades Neo product not on this machine")
def test_rpc_ortho_parallax_matches_a_rendered_height_change():
    from ipstudio.io.rpc import RpcOrtho

    ortho = RpcOrtho(PRODUCT, "EPSG:32631", decimation=4)
    grid = Grid(667000.0, 4831000.0, 3.0)
    low, high = ortho.render(grid, (256, 256), [80.0, 100.0])
    assert low.shape == (256, 256) and np.isfinite(low).all()
    from ipstudio.features.registration import refined_phase_correlation

    moved = refined_phase_correlation(low, high)
    parallax = ortho.parallax(667384.0, 4830616.0, 80.0)
    # ortho 20 m higher: content moves back along the parallax direction by 20 m x its length
    np.testing.assert_allclose([moved.dx * 3.0, -moved.dy * 3.0], -20.0 * parallax, atol=0.6)
    assert 0.6 < np.linalg.norm(parallax) < 0.9
