"""Settings of the analysis-ready pipeline (``configs/pipeline.yaml``)."""

from __future__ import annotations

import shlex
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal

from ipstudio.core.config import load_config
from ipstudio.core.paths import CONFIG_DIR
from ipstudio.fusion.pansharpening import METHODS

__all__ = [
    "CorrectionSettings",
    "DamageSettings",
    "PipelineConfig",
    "Policy",
    "RegionSettings",
    "SharpeningSettings",
    "VisualSettings",
    "command_line",
    "load_pipeline_config",
]

#: ``auto``: correct when the measurement asks for it; ``always``; ``never``: only report.
Policy = Literal["auto", "always", "never"]


@dataclass(frozen=True)
class RegionSettings:
    """Square region to process, in MS pixels (``row`` and ``col`` default to the centre)."""

    size: int = 512
    row: int | None = None
    col: int | None = None

    def __post_init__(self) -> None:
        if self.size < 128:
            raise ValueError(f"region.size must be at least 128 MS pixels; got {self.size}.")
        if (self.row is None) != (self.col is None):
            raise ValueError("Give both region.row and region.col, or neither.")


@dataclass(frozen=True)
class CorrectionSettings:
    """When each correction acts, and from what size a defect counts."""

    stripes: Policy = "auto"
    deblur: Policy = "auto"
    alignment: Policy = "auto"
    stripe_percent: float = 1.0
    shift_px: float = 0.2
    deblur_gain_percent: float = 1.0

    def __post_init__(self) -> None:
        if min(self.stripe_percent, self.shift_px, self.deblur_gain_percent) < 0:
            raise ValueError("Correction thresholds must not be negative.")


@dataclass(frozen=True)
class SharpeningSettings:
    """Pan-sharpening method and strength."""

    method: str = "MTF filter, regression"
    strength: float = 1.0

    def __post_init__(self) -> None:
        if self.method not in METHODS:
            raise ValueError(
                f"sharpening.method must be one of {list(METHODS)}; got {self.method!r}."
            )


@dataclass(frozen=True)
class VisualSettings:
    """Display stretch and high-boost of the picture for people."""

    clip_percent: float = 1.0
    boost: float = 1.5
    cutoff: float = 0.15

    def __post_init__(self) -> None:
        if not 0 <= self.clip_percent < 50:
            raise ValueError("visual.clip_percent must lie in [0, 50).")
        if self.boost < 1 or not 0 < self.cutoff < 0.5:
            raise ValueError("visual.boost must be at least 1 and visual.cutoff in (0, 0.5).")


@dataclass(frozen=True)
class DamageSettings:
    """Known damage for the damage-and-repair test.

    ``stripe_frequency`` (cycles per PAN pixel) and ``shift`` (MS pixels) are given as
    ``(down, right)``; ``band`` defaults to the first one.
    """

    stripe_percent: float = 8.0
    stripe_frequency: tuple[float, float] = (0.11, 0.07)
    band: str | None = None
    shift: tuple[float, float] = (0.6, -0.4)


@dataclass(frozen=True)
class PipelineConfig:
    """All settings of a run."""

    region: RegionSettings = field(default_factory=RegionSettings)
    corrections: CorrectionSettings = field(default_factory=CorrectionSettings)
    sharpening: SharpeningSettings = field(default_factory=SharpeningSettings)
    visual: VisualSettings = field(default_factory=VisualSettings)
    damage: DamageSettings = field(default_factory=DamageSettings)


def load_pipeline_config(path: str | Path = CONFIG_DIR / "pipeline.yaml") -> PipelineConfig:
    """Read the settings from a YAML file."""
    return load_config(path, PipelineConfig)


def command_line(
    product: str,
    config: PipelineConfig,
    *,
    damage_test: bool = False,
    defaults: PipelineConfig | None = None,
    settings_file: str = "pipeline_settings.yaml",
) -> str:
    """Return the command that runs ``config`` on ``data/raw/<product>``.

    Region and method are given as options. Any other setting that differs from ``defaults``
    (``configs/pipeline.yaml``) needs the settings saved as ``settings_file`` and passed with
    ``--config``.
    """
    defaults = defaults or load_pipeline_config()
    parts = ["python", "-m", "ipstudio.pipeline", f"data/raw/{product}"]
    region = config.region
    if region.row is not None:
        parts += ["--window", str(region.row), str(region.col)]
    if region.size != defaults.region.size:
        parts += ["--size", str(region.size)]
    if config.sharpening.method != defaults.sharpening.method:
        parts += ["--method", config.sharpening.method]
    rest = replace(
        config,
        region=defaults.region,
        sharpening=replace(config.sharpening, method=defaults.sharpening.method),
    )
    if rest != defaults:
        parts += ["--config", settings_file]
    if damage_test:
        parts.append("--damage-test")
    return shlex.join(parts)
