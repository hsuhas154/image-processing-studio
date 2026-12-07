import numpy as np

from ipstudio.io.samples import available_tiles, load_sample_pair, synthetic_scene


def test_synthetic_scene_is_deterministic_and_realistic():
    a, b = synthetic_scene(128, seed=3), synthetic_scene(128, seed=3)
    np.testing.assert_array_equal(a, b)
    assert a.shape == (128, 128) and 0 < a.mean() < 4096 and a.std() > 100


def test_missing_data_returns_none(tmp_path):
    assert available_tiles(tmp_path) == []
    assert load_sample_pair(root=tmp_path) is None
