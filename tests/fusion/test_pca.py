import numpy as np
import pytest

from ipstudio.core.statistics import MomentsAccumulator
from ipstudio.fusion.pca import fit_pca, jacobi_eigh, pca_from_covariance


@pytest.fixture
def bands(rng):
    """Four correlated bands, like an MS image."""
    base = rng.normal(100.0, 30.0, size=(64, 64))
    return np.stack(
        [base * (1 + 0.1 * b) + rng.normal(0, 10, base.shape) + 20 * b for b in range(4)], axis=2
    )


@pytest.mark.parametrize("n", [1, 2, 4, 7, 12])
def test_jacobi_matches_lapack(rng, n):
    half = rng.normal(size=(n, n + 3)) * 300  # covariances of the size satellite bands have
    matrix = half @ half.T
    values, vectors = jacobi_eigh(matrix)
    np.testing.assert_allclose(values, np.linalg.eigvalsh(matrix)[::-1], rtol=1e-9)
    np.testing.assert_allclose(vectors.T @ vectors, np.eye(n), atol=1e-12)
    np.testing.assert_allclose(matrix @ vectors, vectors * values, atol=1e-9 * values[0])


def test_jacobi_converges_in_few_rotations(rng):
    """The stopping rule is relative, so large covariances do not use up every rotation."""
    half = rng.normal(size=(6, 40)) * 300
    jacobi_eigh(half @ half.T, max_rotations=80)


def test_jacobi_special_matrices():
    values, vectors = jacobi_eigh(np.array([[2.0, 1.0], [1.0, 2.0]]))  # equal diagonal
    assert values == pytest.approx([3.0, 1.0])
    assert np.abs(vectors[:, 0]) == pytest.approx([0.5**0.5] * 2)
    assert jacobi_eigh(np.zeros((3, 3)))[0] == pytest.approx([0, 0, 0])
    for bad in (np.ones((2, 3)), np.array([[1.0, 2.0], [0.0, 1.0]]), np.full((2, 2), np.nan)):
        with pytest.raises(ValueError):
            jacobi_eigh(bad)


def test_round_trip_and_uncorrelated_components(bands):
    pca = fit_pca(bands)
    parts = pca.forward(bands)
    np.testing.assert_allclose(pca.inverse(parts), bands, atol=1e-10)
    covariance = np.cov(parts.reshape(-1, 4).T, bias=True)
    np.testing.assert_allclose(covariance, np.diag(pca.variances), atol=1e-8)
    assert np.all(np.diff(pca.variances) <= 0) and pca.explained.sum() == pytest.approx(1.0)
    assert pca.explained[0] > 0.8


def test_signs_are_fixed(bands):
    flipped = bands.copy()
    flipped[:, :, 3] = 300 - 0.3 * flipped[:, :, 3]  # one weaker band against the others
    for image in (bands, flipped):
        weights = fit_pca(image).components
        assert weights[0].sum() > 0
        for row in weights[1:]:
            assert row[np.abs(row).argmax()] > 0


def test_nodata_and_streamed_statistics(bands):
    framed = np.zeros((80, 64, 4))
    framed[:64] = bands
    direct, framed_pca = fit_pca(bands), fit_pca(framed, nodata=0.0)
    np.testing.assert_allclose(framed_pca.components, direct.components, atol=1e-12)
    moments = MomentsAccumulator(4)
    for rows in np.array_split(bands, 5):
        moments.update(rows)
    streamed = pca_from_covariance(moments.mean, moments.covariance)
    np.testing.assert_allclose(streamed.variances, direct.variances, rtol=1e-10)


def test_shape_validation(bands):
    with pytest.raises(ValueError):
        fit_pca(bands[:, :, 0])
    with pytest.raises(ValueError):
        fit_pca(bands).forward(bands[:, :, :3])
