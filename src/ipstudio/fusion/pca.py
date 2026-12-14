r"""Principal component analysis of image bands.

The bands of a multispectral image repeat much of each other: a bright roof is bright in all of
them. PCA rotates the band axes so that the new images (the principal components) share nothing
linearly, ordered by how much they vary. With ``x`` a pixel's band values, ``m`` their means and
``C`` their covariance matrix,

.. math::

    C\, v_i = \lambda_i v_i, \quad \lambda_1 \ge \lambda_2 \ge \dots, \qquad
    y_i = v_i^T (x - m), \qquad x = m + \sum_i y_i v_i .

``\lambda_i`` is the variance of component ``i``. The eigenvectors are orthonormal, so the
inverse is exact. The first component is close to overall brightness, which is why
pan-sharpening can swap it for a sharper image of brightness, the PAN.

**Eigen-solver.** :func:`jacobi_eigh` is our own: each Jacobi rotation turns the plane of two
bands until their covariance is zero. Later rotations disturb earlier zeros, but the sum of
squares off the diagonal falls with every one, quadratically near the end. It stops
when the largest covariance is negligible relative to the matrix. An absolute limit would not do:
satellite covariances of ``1e5`` never fall below, say, ``1e-15`` in double precision.

**Signs.** An eigenvector and its negative are equally valid. By convention the first
component points towards brightness (its weights sum to a positive number), and in each later
one the largest weight is positive.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ipstudio.core.statistics import MomentsAccumulator
from ipstudio.core.validation import as_float_image

__all__ = ["PCA", "fit_pca", "jacobi_eigh", "pca_from_covariance"]


def jacobi_eigh(
    matrix: np.ndarray, *, tolerance: float = 1e-14, max_rotations: int = 10_000
) -> tuple[np.ndarray, np.ndarray]:
    """Eigenvalues (descending) and eigenvectors (columns) of a symmetric matrix.

    Classical Jacobi: always rotate away the largest off-diagonal element, until it is below
    ``tolerance`` times the matrix's norm. Meant for small matrices, one row per band.
    """
    a = np.array(matrix, dtype=np.float64)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError(f"Expected a square matrix; got shape {a.shape}.")
    if not np.isfinite(a).all():
        raise ValueError("The matrix has values that are not finite.")
    if not np.allclose(a, a.T, rtol=1e-9, atol=1e-12 * np.abs(a).max()):
        raise ValueError("The matrix is not symmetric.")
    n = a.shape[0]
    vectors = np.eye(n)
    limit = tolerance * np.linalg.norm(a)
    for _ in range(max_rotations):
        off = np.abs(np.triu(a, 1))
        p, q = np.unravel_index(int(off.argmax()), off.shape)
        if off[p, q] <= limit:
            break
        # tan(2 theta) = 2 a_pq / (a_pp - a_qq) makes the rotated a_pq zero
        theta = 0.5 * np.arctan2(2.0 * a[p, q], a[p, p] - a[q, q])
        c, s = np.cos(theta), np.sin(theta)
        rotation = np.array([[c, -s], [s, c]])
        a[[p, q], :] = rotation.T @ a[[p, q], :]
        a[:, [p, q]] = a[:, [p, q]] @ rotation
        a[p, q] = a[q, p] = 0.0
        vectors[:, [p, q]] = vectors[:, [p, q]] @ rotation
    else:
        raise RuntimeError(f"No convergence in {max_rotations} Jacobi rotations.")
    values = np.diag(a).copy()
    order = np.argsort(-values, kind="stable")
    return values[order], vectors[:, order]


@dataclass(frozen=True)
class PCA:
    """A fitted transform: band means, component variances and directions.

    ``components[i]`` holds the weights of component ``i``, one per band.
    """

    mean: np.ndarray
    variances: np.ndarray
    components: np.ndarray

    @property
    def explained(self) -> np.ndarray:
        """Share of the total variance in each component (0 for a constant image)."""
        total = self.variances.sum()
        return self.variances / total if total > 0 else np.zeros_like(self.variances)

    def forward(self, image: np.ndarray) -> np.ndarray:
        """Principal components of a ``(H, W, B)`` image, strongest first."""
        return (self._check(image) - self.mean) @ self.components.T

    def inverse(self, components: np.ndarray) -> np.ndarray:
        """Bands from all components: the exact inverse of :meth:`forward`."""
        return self._check(components) @ self.components + self.mean

    def _check(self, image: np.ndarray) -> np.ndarray:
        data = as_float_image(image)
        if data.ndim != 3 or data.shape[2] != self.mean.size:
            raise ValueError(f"Expected {self.mean.size} bands last; got shape {data.shape}.")
        return data


def pca_from_covariance(mean: np.ndarray, covariance: np.ndarray) -> PCA:
    """PCA from band means and covariance, for scenes whose statistics are streamed."""
    values, vectors = jacobi_eigh(covariance)
    components = vectors.T
    # First: towards brightness. Later ones: the largest weight positive.
    probes = components[np.arange(len(values)), np.abs(components).argmax(axis=1)].copy()
    probes[0] = components[0].sum()
    components = components * np.where(probes < 0, -1.0, 1.0)[:, None]
    return PCA(np.asarray(mean, dtype=np.float64), np.maximum(values, 0.0), components)


def fit_pca(image: np.ndarray, *, nodata: float | None = None) -> PCA:
    """Fit a PCA to a ``(H, W, B)`` image, leaving out pixels that are ``nodata``."""
    data = as_float_image(image)
    if data.ndim != 3:
        raise ValueError(f"PCA needs several bands, last; got shape {data.shape}.")
    moments = MomentsAccumulator(data.shape[2], nodata=nodata)
    moments.update(data)
    return pca_from_covariance(moments.mean, moments.covariance)
