r"""Fusing images by weighted averages: a plain mean, or weights from PCA.

Two images of one scene are treated as the two variables of a PCA. The principal eigenvector
``v`` of their ``2 x 2`` covariance matrix points along their common variation, and its entries,
scaled to sum to one, become the weights:

.. math:: F = \frac{v_1}{v_1 + v_2} A + \frac{v_2}{v_1 + v_2} B .

The image that varies more gets more weight. The weights hold for the whole image, so a region
that is sharp in ``A`` is still diluted with ``B``'s blurred version of it: this is the baseline
the wavelet rules (:mod:`ipstudio.fusion.wavelet_fusion`) improve on.

When the images vary in opposite ways (near infrared against red over farmland), the entries of
``v`` have opposite signs and the formula would subtract one image from the other, or divide by
almost zero. Their magnitudes are used instead, which changes nothing for the usual case.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ipstudio.core.validation import as_float_image, ensure_same_shape
from ipstudio.fusion.pca import jacobi_eigh

__all__ = ["fuse_average", "fuse_pca", "fuse_weighted", "pca_weights", "stack_sources"]


def stack_sources(images: Sequence[np.ndarray]) -> list[np.ndarray]:
    """Check that there are at least two images of one shape, and return them as floats."""
    if len(images) < 2:
        raise ValueError(f"Fusion needs at least two images; got {len(images)}.")
    sources = [as_float_image(image) for image in images]
    for k, other in enumerate(sources[1:], start=2):
        ensure_same_shape(sources[0], other, ("image 1", f"image {k}"))
    return sources


def pca_weights(images: Sequence[np.ndarray]) -> np.ndarray:
    """Weights (summing to 1) from the principal eigenvector of the images' covariance.

    All bands of an image are pooled: it gets one weight, so colours are not shifted.
    """
    flat = np.stack([s.ravel() for s in stack_sources(images)])
    flat = flat - flat.mean(axis=1, keepdims=True)
    covariance = flat @ flat.T / flat.shape[1]
    if not covariance.any():  # constant images: nothing to prefer
        return np.full(len(flat), 1.0 / len(flat))
    _, vectors = jacobi_eigh(covariance)
    magnitude = np.abs(vectors[:, 0])
    return magnitude / magnitude.sum()


def fuse_weighted(images: Sequence[np.ndarray], weights: Sequence[float]) -> np.ndarray:
    """Weighted sum of the images."""
    sources = stack_sources(images)
    if len(weights) != len(sources):
        raise ValueError(f"{len(sources)} images but {len(weights)} weights.")
    return sum(w * s for w, s in zip(weights, sources, strict=True))


def fuse_average(images: Sequence[np.ndarray]) -> np.ndarray:
    """Plain mean of the images."""
    return fuse_weighted(images, [1.0 / len(images)] * len(images))


def fuse_pca(images: Sequence[np.ndarray]) -> np.ndarray:
    """Average the images with :func:`pca_weights`."""
    return fuse_weighted(images, pca_weights(images))
