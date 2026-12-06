"""Sensor definitions: where PAN and MS files live in a product and how their bands are named."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ipstudio.core.config import ConfigError, from_dict, load_yaml

__all__ = ["BandFile", "SensorSpec", "find_band_file", "load_sensors"]


@dataclass(frozen=True)
class BandFile:
    """One raster file of a product: a glob pattern and its band names in storage order."""

    pattern: str
    bands: list[str]


@dataclass(frozen=True)
class SensorSpec:
    """Static description of a PAN + MS sensor product."""

    description: str
    pan: BandFile
    ms: list[BandFile]
    ratio: int
    pan_resolution_m: float
    ms_resolution_m: float
    reflectance_scale: float
    true_color: tuple[str, str, str]
    false_color: tuple[str, str, str]
    nodata: float | None = None

    def __post_init__(self) -> None:
        if len(self.pan.bands) != 1:
            raise ConfigError("pan must define exactly one band.")
        names = self.ms_band_names
        if len(set(names)) != len(names):
            raise ConfigError(f"MS band names must be unique; got {names}.")
        missing = [b for b in (*self.true_color, *self.false_color) if b not in names]
        if missing:
            raise ConfigError(f"Composite bands {missing} are not MS bands {names}.")
        if self.ratio < 2:
            raise ConfigError(f"ratio must be >= 2; got {self.ratio}.")

    @property
    def ms_band_names(self) -> list[str]:
        """All MS band names, in the order the MS files and their bands are listed."""
        return [band for band_file in self.ms for band in band_file.bands]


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
