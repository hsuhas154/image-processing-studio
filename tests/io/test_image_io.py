import numpy as np
import pytest

from ipstudio.io.image_io import decode_image, encode_image, read_image, write_image


def test_rgb_channel_order_survives_round_trip(tmp_path):
    rgb = np.zeros((8, 8, 3), dtype=np.uint8)
    rgb[:, :, 0] = 200  # pure red
    path = write_image(tmp_path / "red.png", rgb)
    back = read_image(path)
    np.testing.assert_array_equal(back, rgb)


def test_uint16_preserved(tmp_path, rng):
    img = rng.integers(0, 4096, size=(10, 7), dtype=np.uint16)
    np.testing.assert_array_equal(read_image(write_image(tmp_path / "a.tif", img)), img)


def test_float_requires_explicit_dtype(tmp_path):
    img = np.array([[0.4, 300.0]])
    with pytest.raises(ValueError, match="explicit dtype"):
        write_image(tmp_path / "f.png", img)
    out = read_image(write_image(tmp_path / "f.png", img, dtype=np.uint8))
    assert out.tolist() == [[0, 255]]


def test_modes():
    rgb = np.zeros((2, 2, 3), dtype=np.uint8)
    rgb[..., 1] = 100
    encoded = encode_image(rgb, ".png")
    gray = decode_image(encoded, mode="gray")
    assert gray.shape == (2, 2) and gray.dtype == np.uint8 and gray[0, 0] == round(0.587 * 100)
    gray_img = np.full((3, 3), 7, dtype=np.uint8)
    assert decode_image(encode_image(gray_img), mode="rgb").shape == (3, 3, 3)


def test_missing_and_garbage(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_image(tmp_path / "nope.png")
    with pytest.raises(ValueError, match="Could not decode"):
        decode_image(b"not an image")
