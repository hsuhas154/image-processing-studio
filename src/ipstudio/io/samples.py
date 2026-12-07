"""Sample inputs for notebooks and demonstrations.

Real tiles are used when ``data/processed`` holds any (see ``scripts/make_tiles.py``);
otherwise a synthetic scene stands in, so every notebook runs on a fresh clone.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ipstudio.core.paths import PROCESSED_DIR
from ipstudio.io.tiling import TilePair, load_tile_pair

__all__ = ["available_tiles", "load_sample_pair", "synthetic_scene"]


def available_tiles(root: Path = PROCESSED_DIR) -> list[tuple[Path, str]]:
    """``(folder, tile name)`` of every complete tile pair under ``root``, sorted."""
    return [
        (meta.parent, meta.stem)
        for meta in sorted(root.glob("*/*.json"))
        if (meta.parent / f"{meta.stem}_pan.tif").is_file()
        and (meta.parent / f"{meta.stem}_ms.tif").is_file()
    ]


def load_sample_pair(sensor: str | None = None, root: Path = PROCESSED_DIR) -> TilePair | None:
    """First tile pair (optionally of one sensor), or ``None`` if there is none."""
    for folder, name in available_tiles(root):
        if sensor is None or folder.name == sensor:
            return load_tile_pair(folder, name)
    return None


def synthetic_scene(size: int = 512, seed: int = 0) -> np.ndarray:
    """Build a 12-bit-like grayscale "landscape": fields, roads, textured forest, sensor noise.

    Sharp field boundaries and thin roads give the spectrum strong directional content, the
    forest supplies broadband texture and the noise a flat high-frequency floor, which is
    enough to demonstrate every frequency-domain effect without real data.
    """
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:size, :size] / size
    scene = np.full((size, size), 600.0)
    for _ in range(14):  # rectangular fields with different reflectance
        r0, c0 = rng.uniform(0, 0.8, 2)
        h, w = rng.uniform(0.08, 0.3, 2)
        scene[(y >= r0) & (y < r0 + h) & (x >= c0) & (x < c0 + w)] = rng.uniform(400, 1800)
    forest = (x - 0.3) ** 2 + (y - 0.65) ** 2 < 0.06
    texture = np.fft.ifft2(
        np.fft.fft2(rng.normal(size=(size, size)))
        * np.exp(
            -(
                (np.fft.fftfreq(size)[:, None] ** 2 + np.fft.fftfreq(size)[None, :] ** 2)
                / (2 * 0.08**2)
            )
        )
    ).real
    scene[forest] = 350 + 900 * texture[forest]
    for slope, offset in ((0.35, 0.2), (-1.2, 1.1)):  # two straight roads
        # Smooth (anti-aliased) cross-section, as an optical sensor records a road. A hard
        # one-pixel line would form a periodic staircase with genuine spectral spikes.
        distance = np.abs(y - (slope * x + offset)) / np.hypot(1.0, slope) * size
        weight = np.exp(-((distance / 1.5) ** 2))
        scene = scene * (1.0 - weight) + 2600.0 * weight
    return scene + rng.normal(scale=12.0, size=(size, size))
