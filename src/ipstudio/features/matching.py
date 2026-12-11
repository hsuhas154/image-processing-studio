r"""Matching descriptors and fitting a geometric model to the matches with RANSAC.

**Matching.** Each descriptor of the first set takes its nearest neighbour in the second
(Euclidean distance). Lowe's ratio test keeps a match only if the nearest is clearly closer
than the second nearest (``d1 < ratio * d2``): ambiguous matches, typical of repetitive
texture, are dropped. A mutual check also requires the second set's descriptor to choose it
back.

**RANSAC** (random sample consensus). Even after the ratio test some matches are wrong, and a
least-squares fit to all of them would be pulled off. RANSAC repeatedly fits the model to a
minimal random sample (1 match for a translation, 2 for a similarity, 3 for an affine map),
counts the matches within ``threshold`` pixels of that model (inliers), keeps the largest
consensus, and finally refits on its inliers by least squares. The number of trials adapts to
the inlier share found so far: enough that an all-inlier sample is drawn with ``confidence``.

Points are ``(x, y)`` (column, row). Transforms are 2 x 3 matrices: ``dst = A @ [x, y, 1]``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["MODELS", "Fit", "apply", "estimate", "match_descriptors", "ransac"]

#: Model name and the number of matches a minimal sample needs.
MODELS = {"translation": 1, "similarity": 2, "affine": 3}


def _two_nearest(
    query: np.ndarray, reference: np.ndarray, chunk: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Index of the nearest reference row, and the nearest and second-nearest distances.

    Squared distances come from ``|q|^2 + |r|^2 - 2 q.r`` in chunks of ``chunk`` queries, so
    memory stays at ``chunk x len(reference)`` numbers.
    """
    reference_norm = (reference * reference).sum(axis=1)
    index, first, second = [], [], []
    for start in range(0, len(query), chunk):
        part = query[start : start + chunk]
        squared = (
            (part * part).sum(axis=1)[:, None] + reference_norm[None, :] - 2.0 * part @ reference.T
        )
        squared = np.maximum(squared, 0.0)
        if squared.shape[1] == 1:
            index.append(np.zeros(len(part), int))
            first.append(np.sqrt(squared[:, 0]))
            second.append(np.full(len(part), np.inf))
            continue
        two = np.argpartition(squared, 1, axis=1)[:, :2]
        d = np.take_along_axis(squared, two, axis=1)
        order = np.argsort(d, axis=1)
        two = np.take_along_axis(two, order, axis=1)
        d = np.sqrt(np.take_along_axis(d, order, axis=1))
        index.append(two[:, 0])
        first.append(d[:, 0])
        second.append(d[:, 1])
    return np.concatenate(index), np.concatenate(first), np.concatenate(second)


def match_descriptors(
    a: np.ndarray, b: np.ndarray, *, ratio: float = 0.8, mutual: bool = True, chunk: int = 1024
) -> tuple[np.ndarray, np.ndarray]:
    """Return the indices ``(ia, ib)`` of matched descriptors (nearest, ratio test, mutual)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if len(a) == 0 or len(b) < 2:
        return np.zeros(0, int), np.zeros(0, int)
    nearest, first, second = _two_nearest(a, b, chunk)
    keep = first < ratio * second
    ia = np.nonzero(keep)[0]
    ib = nearest[keep]
    if mutual and len(ia):
        back, _, _ = _two_nearest(b[ib], a, chunk)
        agree = back == ia
        ia, ib = ia[agree], ib[agree]
    return ia, ib


def apply(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Transform ``(x, y)`` points by a 2 x 3 matrix."""
    points = np.asarray(points, dtype=np.float64)
    return points @ matrix[:, :2].T + matrix[:, 2]


def estimate(src: np.ndarray, dst: np.ndarray, model: str) -> np.ndarray:
    """Least-squares 2 x 3 transform taking ``src`` points to ``dst`` points."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if model == "translation":
        shift = (dst - src).mean(axis=0)
        return np.array([[1.0, 0.0, shift[0]], [0.0, 1.0, shift[1]]])
    if model == "similarity":  # Umeyama: rotation, uniform scale, translation
        mu_s, mu_d = src.mean(axis=0), dst.mean(axis=0)
        s, d = src - mu_s, dst - mu_d
        covariance = d.T @ s / len(src)
        u, singular, vt = np.linalg.svd(covariance)
        sign = np.diag([1.0, np.sign(np.linalg.det(u @ vt)) or 1.0])
        rotation = u @ sign @ vt
        variance = (s * s).sum() / len(src)
        scale = (singular * np.diag(sign)).sum() / variance if variance else 1.0
        linear = scale * rotation
        return np.column_stack([linear, mu_d - linear @ mu_s])
    if model == "affine":
        design = np.column_stack([src, np.ones(len(src))])
        solution, *_ = np.linalg.lstsq(design, dst, rcond=None)
        return solution.T
    raise ValueError(f"model must be one of {sorted(MODELS)}; got {model!r}.")


@dataclass(frozen=True)
class Fit:
    """A RANSAC fit: the transform, which matches are inliers and their residual."""

    matrix: np.ndarray
    inliers: np.ndarray
    rms: float
    trials: int

    @property
    def count(self) -> int:
        """Number of inliers."""
        return int(self.inliers.sum())


def ransac(
    src: np.ndarray,
    dst: np.ndarray,
    model: str = "similarity",
    *,
    threshold: float = 1.5,
    confidence: float = 0.999,
    max_trials: int = 5000,
    rng: np.random.Generator | int | None = 0,
) -> Fit:
    """Fit ``model`` robustly to point matches (see the module notes)."""
    if model not in MODELS:
        raise ValueError(f"model must be one of {sorted(MODELS)}; got {model!r}.")
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    needed = MODELS[model]
    if len(src) < needed:
        raise ValueError(f"A {model} needs at least {needed} matches; got {len(src)}.")
    generator = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
    best = np.zeros(len(src), dtype=bool)
    trials, limit = 0, max_trials
    while trials < limit:
        trials += 1
        sample = generator.choice(len(src), needed, replace=False)
        try:
            candidate = estimate(src[sample], dst[sample], model)
        except np.linalg.LinAlgError:
            continue
        residual = np.linalg.norm(apply(candidate, src) - dst, axis=1)
        inliers = residual <= threshold
        if inliers.sum() > best.sum():
            best = inliers
            share = best.mean()
            if share >= 1.0:
                break
            needed_trials = np.log(1 - confidence) / np.log(1 - share**needed)
            limit = min(max_trials, max(trials, int(np.ceil(needed_trials))))
    if best.sum() < needed:
        raise ValueError("RANSAC found no consistent set of matches.")
    matrix = estimate(src[best], dst[best], model)
    residual = np.linalg.norm(apply(matrix, src) - dst, axis=1)
    inliers = residual <= threshold
    matrix = estimate(src[inliers], dst[inliers], model)
    rms = float(
        np.sqrt(np.mean(np.linalg.norm(apply(matrix, src[inliers]) - dst[inliers], axis=1) ** 2))
    )
    return Fit(matrix, inliers, rms, trials)
