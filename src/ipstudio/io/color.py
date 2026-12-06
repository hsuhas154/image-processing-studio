r"""Colour-space conversions used to choose a processing representation for RGB images.

Linear filters such as high-boost can be applied per RGB channel, but sharpening the three
channels independently amplifies chroma noise and produces colour fringes at edges. The
default processing representation is therefore luminance/chrominance: filter the luma
``Y`` only and keep the chroma ``Cb, Cr`` untouched.

The YCbCr transform here is the zero-centred (analogue) form of ITU-R BT.601. It has no
``+128`` offsets, so it works for any value range (8-bit, 12-bit or reflectance) and is
exactly invertible:

.. math::

    Y = 0.299 R + 0.587 G + 0.114 B,\quad
    C_b = \frac{B - Y}{1.772},\quad
    C_r = \frac{R - Y}{1.402}
"""

from __future__ import annotations

import numpy as np

from ipstudio.core.validation import as_float_image

__all__ = [
    "LUMA_WEIGHTS",
    "linear_to_srgb",
    "rgb_to_gray",
    "rgb_to_ycbcr",
    "srgb_to_linear",
    "ycbcr_to_rgb",
]

#: BT.601 luma weights for (R, G, B).
LUMA_WEIGHTS = np.array([0.299, 0.587, 0.114])

_CB_SCALE = 2.0 * (1.0 - LUMA_WEIGHTS[2])  # 1.772
_CR_SCALE = 2.0 * (1.0 - LUMA_WEIGHTS[0])  # 1.402


def _ensure_rgb(image: np.ndarray, name: str) -> np.ndarray:
    image = as_float_image(image, name)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"{name} must have shape (H, W, 3); got {image.shape}.")
    return image


def rgb_to_gray(rgb: np.ndarray) -> np.ndarray:
    """Return BT.601 luma ``Y`` of an ``(H, W, 3)`` RGB image as ``float64``."""
    rgb = _ensure_rgb(rgb, "rgb")
    return rgb @ LUMA_WEIGHTS


def rgb_to_ycbcr(rgb: np.ndarray) -> np.ndarray:
    """Convert RGB to zero-centred YCbCr, stacked as ``(H, W, 3)`` in the order Y, Cb, Cr."""
    rgb = _ensure_rgb(rgb, "rgb")
    y = rgb @ LUMA_WEIGHTS
    cb = (rgb[:, :, 2] - y) / _CB_SCALE
    cr = (rgb[:, :, 0] - y) / _CR_SCALE
    return np.stack([y, cb, cr], axis=2)


def ycbcr_to_rgb(ycbcr: np.ndarray) -> np.ndarray:
    """Invert :func:`rgb_to_ycbcr`."""
    ycbcr = _ensure_rgb(ycbcr, "ycbcr")
    y, cb, cr = ycbcr[:, :, 0], ycbcr[:, :, 1], ycbcr[:, :, 2]
    r = y + _CR_SCALE * cr
    b = y + _CB_SCALE * cb
    g = (y - LUMA_WEIGHTS[0] * r - LUMA_WEIGHTS[2] * b) / LUMA_WEIGHTS[1]
    return np.stack([r, g, b], axis=2)


def srgb_to_linear(values: np.ndarray) -> np.ndarray:
    """Apply the inverse sRGB transfer function to values in [0, 1] (IEC 61966-2-1)."""
    v = np.clip(np.asarray(values, dtype=np.float64), 0.0, 1.0)
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(values: np.ndarray) -> np.ndarray:
    """Apply the sRGB transfer function to linear values in [0, 1]."""
    v = np.clip(np.asarray(values, dtype=np.float64), 0.0, 1.0)
    return np.where(v <= 0.0031308, 12.92 * v, 1.055 * v ** (1.0 / 2.4) - 0.055)
