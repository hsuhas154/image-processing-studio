import numpy as np
import pytest

from ipstudio.core import validation as v


def test_ensure_image_accepts_2d_and_3d():
    v.ensure_image(np.zeros((4, 5)))
    v.ensure_image(np.zeros((4, 5, 3), dtype=np.uint16))


@pytest.mark.parametrize("bad", [np.zeros(5), np.zeros((2, 2, 2, 2)), np.zeros((0, 3))])
def test_ensure_image_rejects_bad_shapes(bad):
    with pytest.raises(ValueError):
        v.ensure_image(bad)


def test_ensure_image_rejects_nan_and_non_arrays():
    with pytest.raises(ValueError, match="NaN"):
        v.ensure_image(np.array([[1.0, np.nan]]))
    with pytest.raises(TypeError):
        v.ensure_image([[1, 2]])


def test_ensure_2d_rejects_multiband():
    with pytest.raises(ValueError, match="single-band"):
        v.ensure_2d(np.zeros((3, 3, 2)))


def test_scalar_checks():
    assert v.ensure_positive(2, "x") == 2.0
    assert v.ensure_positive(0, "x", allow_zero=True) == 0.0
    with pytest.raises(ValueError, match="x must be > 0"):
        v.ensure_positive(0, "x")
    assert v.ensure_positive_int(3.0, "order") == 3
    for bad in (0, 2.5, True):
        with pytest.raises(ValueError):
            v.ensure_positive_int(bad, "order")
    assert v.ensure_in_range(0.5, "k", 0, 1) == 0.5
    with pytest.raises(ValueError):
        v.ensure_in_range(1.0, "k", 0, 1, inclusive=False)
    assert v.ensure_choice("Gaussian", "kind", ["ideal", "gaussian"]) == "gaussian"
    with pytest.raises(ValueError, match="kind"):
        v.ensure_choice("box", "kind", ["ideal", "gaussian"])


def test_as_float_image_keeps_native_units():
    img = np.array([[0, 4095]], dtype=np.uint16)
    out = v.as_float_image(img)
    assert out.dtype == np.float64 and out.max() == 4095.0
    already = np.ones((2, 2))
    assert v.as_float_image(already) is already
