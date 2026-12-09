"""Sensor definitions: how a delivered product is laid out and how to interpret its bands.

A sensor definition answers four questions for the rest of the library:

1. **Where are the files?** Glob patterns, so the same definition works for every scene of a
   sensor (one multi-band file, or one file per band as for Landsat and Sentinel-2).
2. **What is each band?** Every band gets a canonical name from :data:`CANONICAL_BANDS`
   (``red``, ``nir``, ``swir1``, ...), so algorithms such as NDVI never depend on a sensor's
   band numbering. Native identifiers (``B04``, ``5``) are kept for metadata lookup.
3. **What is the high-resolution reference?** Either a native panchromatic band (SPOT,
   Pleiades, Landsat) or, for sensors without one (Sentinel-2), a *synthetic PAN* computed as a
   weighted mean of the high-resolution bands.
4. **How do digital numbers map to reflectance?** ``reflectance = gain * DN + offset``, fixed
   per sensor or read per scene from product metadata (see :mod:`ipstudio.io.metadata`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from ipstudio.core.config import ConfigError, from_dict, load_yaml

__all__ = [
    "CANONICAL_BANDS",
    "BandFile",
    "PanSynthesis",
    "Radiometry",
    "SensorMtf",
    "SensorSpec",
    "find_band_file",
    "load_sensors",
]

#: Sensor-independent band names. Extend here when a new sensor needs a new spectral band.
CANONICAL_BANDS = frozenset(
    {
        "pan",
        "coastal",
        "deep_blue",
        "blue",
        "green",
        "yellow",
        "red",
        "red_edge",
        "red_edge1",
        "red_edge2",
        "red_edge3",
        "nir",
        "nir_narrow",
        "nir2",
        "water_vapour",
        "cirrus",
        "swir1",
        "swir2",
        "thermal1",
        "thermal2",
    }
)


@dataclass(frozen=True)
class BandFile:
    """One raster file of a product.

    Attributes
    ----------
    pattern : str
        Glob pattern relative to the product folder (``**`` searches subfolders).
    bands : list of str
        Canonical names of the bands stored in the file, in storage order.
    ids : list of str, optional
        Native band identifiers in the same order (``"B04"`` for Sentinel-2, ``"4"`` for
        Landsat), used to look up per-band radiometric coefficients in product metadata.
    """

    pattern: str
    bands: list[str]
    ids: list[str] | None = None

    def __post_init__(self) -> None:
        unknown = sorted(set(self.bands) - CANONICAL_BANDS)
        if unknown:
            raise ConfigError(
                f"Unknown band name(s) {unknown} in '{self.pattern}'. Use canonical names: "
                f"{sorted(CANONICAL_BANDS)}."
            )
        if self.ids is not None and len(self.ids) != len(self.bands):
            raise ConfigError(f"'{self.pattern}': ids and bands must have the same length.")


@dataclass(frozen=True)
class PanSynthesis:
    """Synthetic PAN for sensors without a panchromatic band.

    The high-resolution bands listed in ``files`` are read on their own (PAN) grid and
    combined as ``PAN = sum_k w_k B_k / sum_k w_k``. Equal weights when ``weights`` is omitted.
    """

    files: list[BandFile]
    weights: list[float] | None = None

    def __post_init__(self) -> None:
        if not self.files:
            raise ConfigError("pan_synthesis.files must list at least one file.")
        if self.weights is not None:
            if len(self.weights) != len(self.band_names):
                raise ConfigError("pan_synthesis.weights needs one weight per band.")
            if any(w < 0 for w in self.weights) or sum(self.weights) <= 0:
                raise ConfigError("pan_synthesis.weights must be non-negative with a positive sum.")

    @property
    def band_names(self) -> list[str]:
        """Names of the high-resolution bands, in file order."""
        return [band for band_file in self.files for band in band_file.bands]


@dataclass(frozen=True)
class Radiometry:
    """How digital numbers convert to reflectance: ``reflectance = gain * DN + offset``.

    Attributes
    ----------
    method : {"fixed", "landsat_mtl", "sentinel2_mtd"}
        ``fixed`` uses ``gain`` and ``offset`` for every band. The other methods read per-band
        coefficients from the scene's metadata file and fall back to the fixed values for bands
        the file does not list.
    gain, offset : float
        Fixed coefficients.
    metadata_pattern : str, optional
        Glob pattern of the metadata file (defaults depend on ``method``).
    """

    method: Literal["fixed", "landsat_mtl", "sentinel2_mtd"] = "fixed"
    gain: float = 1.0
    offset: float = 0.0
    metadata_pattern: str | None = None


@dataclass(frozen=True)
class SensorMtf:
    """The sensor's MTF at the Nyquist frequency of its native sampling, as published.

    Attributes
    ----------
    pan : float, optional
        High-resolution component (native PAN, or the bands averaged into a synthetic PAN).
    ms : list of float, optional
        One value per MS band, in the order of the MS files.
    native_pan_sampling_m, native_ms_sampling_m : float, optional
        Detector sampling the values refer to, when products are resampled to another pixel
        size (SPOT 6/7: 2 m and 8 m, delivered at 1.5 m and 6 m). ``None``: the product's own.
    restored : bool
        True when delivered products are already deconvolved on the ground (Airbus): the
        values describe the raw instrument, and compensating them again would over-sharpen.
    measured : bool
        False when the values are only requirements (lower bounds), not measurements.
    lower_bound : bool
        True when a measurement is known to read low (the true MTF is probably higher).
    source : str
        Where the values come from.
    """

    pan: float | None = None
    ms: list[float] | None = None
    native_pan_sampling_m: float | None = None
    native_ms_sampling_m: float | None = None
    restored: bool = False
    measured: bool = True
    lower_bound: bool = False
    source: str = ""

    def __post_init__(self) -> None:
        for value in [self.pan, *(self.ms or [])]:
            if value is not None and not 0.0 < value < 1.0:
                raise ConfigError(f"MTF values must be in (0, 1); got {value}.")


@dataclass(frozen=True)
class SensorSpec:
    """Static description of a sensor product with a high- and a low-resolution component."""

    description: str
    ms: list[BandFile]
    ratio: int
    pan_resolution_m: float
    ms_resolution_m: float
    true_color: tuple[str, str, str]
    false_color: tuple[str, str, str]
    pan: BandFile | None = None
    pan_synthesis: PanSynthesis | None = None
    radiometry: Radiometry = field(default_factory=Radiometry)
    nodata: float | None = None
    mtf: SensorMtf = field(default_factory=SensorMtf)

    def __post_init__(self) -> None:
        if (self.pan is None) == (self.pan_synthesis is None):
            raise ConfigError("Define exactly one of 'pan' (native band) or 'pan_synthesis'.")
        if self.pan is not None and self.pan.bands != ["pan"]:
            raise ConfigError("'pan' must hold exactly one band named 'pan'.")
        names = self.ms_band_names
        if len(set(names)) != len(names):
            raise ConfigError(f"MS band names must be unique; got {names}.")
        for composite in (self.true_color, self.false_color):
            if not (
                set(composite) <= set(names) or set(composite) <= set(self.high_res_band_names)
            ):
                raise ConfigError(
                    f"Composite {list(composite)} must use only MS bands {names} or only "
                    f"high-resolution bands {self.high_res_band_names}."
                )
        if self.mtf.ms is not None and len(self.mtf.ms) != len(names):
            raise ConfigError(
                f"mtf.ms needs one value per MS band ({len(names)}); got {len(self.mtf.ms)}."
            )
        if self.ratio < 2:
            raise ConfigError(f"ratio must be an integer >= 2; got {self.ratio}.")
        if abs(self.ms_resolution_m / self.pan_resolution_m - self.ratio) > 1e-6:
            raise ConfigError(
                f"ratio {self.ratio} disagrees with resolutions {self.ms_resolution_m} m / "
                f"{self.pan_resolution_m} m."
            )

    @property
    def ms_band_names(self) -> list[str]:
        """All MS band names, in the order the MS files and their bands are listed."""
        return [band for band_file in self.ms for band in band_file.bands]

    @property
    def has_native_pan(self) -> bool:
        """True when the product has a panchromatic band, False for a synthetic PAN."""
        return self.pan is not None

    @property
    def high_res_band_names(self) -> list[str]:
        """Bands on the high-resolution grid (``["pan"]`` for a native PAN)."""
        return ["pan"] if self.pan is not None else self.pan_synthesis.band_names

    @property
    def high_res_files(self) -> list[BandFile]:
        """Files on the high-resolution grid: the PAN file or the synthesis bands."""
        return [self.pan] if self.pan is not None else list(self.pan_synthesis.files)


def load_sensors(path: str | Path) -> dict[str, SensorSpec]:
    """Load every sensor defined under the ``sensors`` key of a YAML file."""
    content = load_yaml(path)
    if "sensors" not in content or not isinstance(content["sensors"], dict):
        raise ConfigError(f"{path}: expected a top-level 'sensors' mapping.")
    return {
        name: from_dict(SensorSpec, spec, path=f"sensors.{name}")
        for name, spec in content["sensors"].items()
    }


def find_band_file(product_dir: str | Path, band_file: BandFile) -> Path:
    """Resolve a band-file glob pattern inside a product folder to exactly one file."""
    product_dir = Path(product_dir)
    matches = sorted(p for p in product_dir.glob(band_file.pattern) if p.is_file())
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected exactly one file matching '{band_file.pattern}' under {product_dir}; "
            f"found {len(matches)}."
        )
    return matches[0]
