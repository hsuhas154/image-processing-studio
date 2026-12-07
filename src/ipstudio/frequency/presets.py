"""Named frequency-domain operations from configuration, and a uniform block interface.

Every frequency operation in this package (:class:`FilterSpec`, :class:`EmphasisFilter`,
:class:`LaplacianSharpening`, :class:`NotchFilter`) exposes the same two methods:

* ``transfer(shape)``: the real transfer function on the unshifted FFT grid;
* ``reach(tolerance)``: how far its spatial kernel reaches, used as padding and block halo.

:class:`FrequencyPreset` is the configuration form (one entry of ``configs/filters.yaml``) and
:func:`to_block_operation` turns any of them into a block operation for full scenes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Protocol

import numpy as np

from ipstudio.core.blocks import BlockOperation
from ipstudio.core.config import ConfigError, from_dict, load_yaml
from ipstudio.frequency.frequency_filters import (
    FilterFamily,
    FilterKind,
    FilterSpec,
    frequency_memory_model,
)
from ipstudio.frequency.highboost import (
    EmphasisFilter,
    LaplacianSharpening,
    Representation,
    enhance,
)
from ipstudio.frequency.interference import InterferenceRemoval
from ipstudio.frequency.notch import NotchFilter

__all__ = [
    "FFTSettings",
    "FrequencyOperation",
    "FrequencyPreset",
    "load_fft_settings",
    "load_presets",
    "to_block_operation",
]


class FrequencyOperation(Protocol):
    """Anything with a transfer function and a kernel reach."""

    def transfer(self, shape: tuple[int, int], *, half: bool = False) -> np.ndarray:
        """Return the real, unshifted transfer function (``half``: real-FFT grid)."""
        ...

    def reach(self, tolerance: float = 1e-3) -> int:
        """Return the padding and block halo in pixels."""
        ...


@dataclass(frozen=True)
class FrequencyPreset:
    """Configuration of one frequency operation (cutoffs and radii in cycles per pixel)."""

    type: Literal["filter", "highboost", "emphasis", "laplacian", "notch"]
    description: str = ""
    kind: FilterKind | None = None
    family: FilterFamily = "gaussian"
    cutoff: float | None = None
    order: int = 2
    width: float | None = None
    boost: float | None = None
    k1: float = 1.0
    k2: float = 1.0
    amount: float = 1.0
    discrete: bool = True
    centers: list[tuple[float, float]] = field(default_factory=list)
    radius: float | None = None

    def build(self) -> FrequencyOperation:
        """Construct the operation; raises ``ConfigError`` when required fields are missing."""
        if self.type == "filter":
            self._require("kind", "cutoff")
            return FilterSpec(self.kind, self.family, self.cutoff, self.order, self.width)
        if self.type == "highboost":
            self._require("cutoff", "boost")
            return EmphasisFilter.highboost(self.family, self.cutoff, self.boost, self.order)
        if self.type == "emphasis":
            self._require("cutoff")
            return EmphasisFilter(self.family, self.cutoff, self.k1, self.k2, self.order)
        if self.type == "laplacian":
            return LaplacianSharpening(self.amount, self.discrete)
        self._require("radius")
        if not self.centers:
            raise ConfigError("A notch preset needs at least one entry in 'centers'.")
        return NotchFilter(
            tuple(tuple(c) for c in self.centers), self.radius, self.family, self.order
        )

    def _require(self, *names: str) -> None:
        missing = [n for n in names if getattr(self, n) is None]
        if missing:
            raise ConfigError(f"A '{self.type}' preset needs {missing}.")


@dataclass(frozen=True)
class FFTSettings:
    """Engine-wide settings for frequency-domain processing (``configs/fft.yaml``)."""

    tolerance: float = 1e-3
    max_reach: int = 1024
    representation: Representation = "luminance"
    display_max_side: int = 1600
    notch_guard: float = 0.008
    notch_threshold: float = 4.0
    notch_radius: float = 0.005


def load_presets(path: str | Path) -> dict[str, FrequencyPreset]:
    """Load the ``presets`` mapping of a filters YAML file and validate every entry."""
    content = load_yaml(path)
    presets = content.get("presets")
    if not isinstance(presets, dict) or not presets:
        raise ConfigError(f"{path}: expected a non-empty 'presets' mapping.")
    loaded = {
        name: from_dict(FrequencyPreset, raw, path=f"presets.{name}")
        for name, raw in presets.items()
    }
    for name, preset in loaded.items():
        try:
            preset.build()
        except ValueError as exc:
            raise ConfigError(f"presets.{name}: {exc}") from exc
    return loaded


def load_fft_settings(path: str | Path) -> FFTSettings:
    """Load ``configs/fft.yaml``."""
    return from_dict(FFTSettings, load_yaml(path), path="fft")


def to_block_operation(
    operation: FrequencyOperation,
    *,
    representation: Representation = "per_band",
    tolerance: float = 1e-3,
    name: str | None = None,
    pad: int | None = None,
) -> BlockOperation:
    """Wrap any frequency operation for execution (padding = halo = reach by default).

    ``pad=0`` disables padding (whole-image demonstrations of circular wrap-around only; a
    blocked run then has no halo and seams would show).
    """
    if isinstance(operation, InterferenceRemoval):
        return operation.operation()  # evaluates its model up to the borders; no FFT padding
    reach = operation.reach(tolerance)
    padding = reach if pad is None else int(pad)
    return BlockOperation(
        func=lambda block: enhance(
            block, operation.transfer, pad=padding, representation=representation
        ),
        halo=padding,
        name=name or type(operation).__name__,
        memory=frequency_memory_model(padding),
    )
