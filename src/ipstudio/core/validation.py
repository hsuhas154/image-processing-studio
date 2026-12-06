"""Input validation helpers shared by every algorithm module.

All checks raise ``ValueError`` or ``TypeError`` with a message that names the offending
argument, so failures deep inside a pipeline point straight at the cause.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

__all__ = [
    "as_float_image",
    "ensure_2d",
    "ensure_choice",
    "ensure_image",
    "ensure_in_range",
    "ensure_positive",
    "ensure_positive_int",
    "ensure_same_shape",
]


def ensure_image(image: np.ndarray, name: str = "image") -> np.ndarray:
    """Check that ``image`` is a non-empty, finite 2-D ``(H, W)`` or 3-D ``(H, W, B)`` array.

    Parameters
    ----------
    image : np.ndarray
        Array to check.
    name : str
        Argument name used in error messages.

    Returns
    -------
    np.ndarray
        The input, unchanged.
    """
    if not isinstance(image, np.ndarray):
        raise TypeError(f"{name} must be a numpy.ndarray, got {type(image).__name__}.")
    if image.ndim not in (2, 3):
        raise ValueError(f"{name} must be 2-D (H, W) or 3-D (H, W, B); got shape {image.shape}.")
    if image.size == 0:
        raise ValueError(f"{name} is empty (shape {image.shape}).")
    if not (np.issubdtype(image.dtype, np.number) or image.dtype == np.bool_):
        raise TypeError(f"{name} must have a numeric dtype, got {image.dtype}.")
    if np.issubdtype(image.dtype, np.floating) and not np.all(np.isfinite(image)):
        raise ValueError(f"{name} contains NaN or infinite values.")
    return image


def ensure_2d(image: np.ndarray, name: str = "image") -> np.ndarray:
    """Check that ``image`` is a valid single-band ``(H, W)`` array."""
    ensure_image(image, name)
    if image.ndim != 2:
        raise ValueError(f"{name} must be a single-band 2-D array; got shape {image.shape}.")
    return image


def ensure_same_shape(a: np.ndarray, b: np.ndarray, names: tuple[str, str] = ("a", "b")) -> None:
    """Check that two arrays have identical shapes."""
    if a.shape != b.shape:
        raise ValueError(
            f"{names[0]} and {names[1]} must have the same shape; got {a.shape} and {b.shape}."
        )


def ensure_positive(value: float, name: str, *, allow_zero: bool = False) -> float:
    """Check that a scalar is positive (or non-negative when ``allow_zero`` is set)."""
    value = float(value)
    if not np.isfinite(value):
        raise ValueError(f"{name} must be finite; got {value}.")
    if value < 0 or (value == 0 and not allow_zero):
        bound = ">= 0" if allow_zero else "> 0"
        raise ValueError(f"{name} must be {bound}; got {value}.")
    return value


def ensure_positive_int(value: int, name: str) -> int:
    """Check that a value is an integer >= 1 (integral floats such as ``2.0`` are accepted)."""
    if isinstance(value, bool) or float(value) != int(value) or int(value) < 1:
        raise ValueError(f"{name} must be an integer >= 1; got {value!r}.")
    return int(value)


def ensure_in_range(
    value: float,
    name: str,
    low: float,
    high: float,
    *,
    inclusive: bool = True,
) -> float:
    """Check that ``low <= value <= high`` (strict inequalities when ``inclusive`` is False)."""
    value = float(value)
    ok = low <= value <= high if inclusive else low < value < high
    if not ok:
        brackets = "[]" if inclusive else "()"
        raise ValueError(
            f"{name} must lie in {brackets[0]}{low}, {high}{brackets[1]}; got {value}."
        )
    return value


def ensure_choice(value: str, name: str, choices: Sequence[str]) -> str:
    """Check that a (case-insensitive) string option is one of ``choices``."""
    normalized = str(value).lower()
    if normalized not in choices:
        raise ValueError(f"{name} must be one of {list(choices)}; got {value!r}.")
    return normalized


def as_float_image(image: np.ndarray, name: str = "image") -> np.ndarray:
    """Validate an image and return it as ``float64`` (no copy when it already is).

    Values keep their native units: an 8-bit image stays in [0, 255] and a 12-bit
    reflectance product stays in its digital-number range. Normalization is a display
    concern and is never applied here.
    """
    ensure_image(image, name)
    return np.asarray(image, dtype=np.float64)
