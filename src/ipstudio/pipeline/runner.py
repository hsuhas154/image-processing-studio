"""Running the chain on one region of a delivered product."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ipstudio.core.paths import CONFIG_DIR
from ipstudio.io.overview import detect_sensor
from ipstudio.io.raster_io import describe_raster
from ipstudio.io.sensors import SensorSpec, find_band_file, load_sensors
from ipstudio.io.tiling import TilePair, center_window, random_windows, read_tile_pair
from ipstudio.pipeline.chain import Branch, Outcome, Stage, StageView, Workspace, check_chain
from ipstudio.pipeline.config import PipelineConfig, RegionSettings
from ipstudio.pipeline.stages import STAGES

__all__ = ["PipelineRun", "StageRecord", "open_region", "run_pipeline"]


@dataclass(frozen=True)
class StageRecord:
    """What one stage did and how long it took."""

    key: str
    title: str
    question: str
    branch: str
    outcome: Outcome
    seconds: float

    def as_dict(self) -> dict[str, Any]:
        """Plain dictionary for the run's record."""
        return {
            "key": self.key,
            "title": self.title,
            "question": self.question,
            "branch": self.branch,
            "status": self.outcome.status,
            "summary": self.outcome.summary,
            "seconds": round(self.seconds, 2),
            "numbers": self.outcome.numbers,
        }


@dataclass(frozen=True)
class PipelineRun:
    """A finished run: the settings, what every stage did, and all results."""

    tile: TilePair
    sensor: SensorSpec
    config: PipelineConfig
    stages: list[StageRecord]
    results: Workspace = field(repr=False)

    @property
    def seconds(self) -> float:
        """Total processing time."""
        return sum(s.seconds for s in self.stages)

    def stage(self, key: str) -> StageRecord:
        """Return the record of a stage by its key (``"S4"``)."""
        return next(s for s in self.stages if s.key == key)


def open_region(
    product_dir: str | Path,
    region: RegionSettings,
    sensors_file: Path = CONFIG_DIR / "sensors.yaml",
) -> tuple[TilePair, SensorSpec]:
    """Read the region to process from a product whose sensor is recognised by its files.

    Without a position, the centre of the scene is used, or the first complete one of a fixed
    sequence of random places when the centre has missing data.
    """
    sensors = load_sensors(sensors_file)
    key = detect_sensor(product_dir, sensors)
    if key is None:
        raise ValueError(f"{product_dir} matches none of the known sensors: {sorted(sensors)}.")
    spec = sensors[key]
    info = describe_raster(find_band_file(product_dir, spec.ms[0]))
    size = region.size
    if region.row is not None:
        windows = [(region.row, region.col, size, size)]
    else:
        windows = [center_window(info.height, info.width, size)]
        windows += random_windows(info.height, info.width, size, 20, seed=0)
    for window in windows:
        row, col = window[:2]
        if row < 0 or col < 0 or row + size > info.height or col + size > info.width:
            raise ValueError(
                f"The region at row {row}, column {col} with side {size} leaves the MS image of "
                f"{info.height} x {info.width} pixels."
            )
        tile = read_tile_pair(product_dir, key, spec, window)
        missing = spec.nodata is not None and (
            np.any(tile.pan.data == spec.nodata) or tile.nodata_fraction > 0
        )
        if not missing:
            return tile, spec
    raise ValueError("The region has missing data. Choose another with region.row and region.col.")


def run_pipeline(
    tile: TilePair,
    sensor: SensorSpec,
    config: PipelineConfig,
    *,
    stages: tuple[Stage, ...] = STAGES,
    progress: Callable[[StageRecord], None] | None = None,
) -> PipelineRun:
    """Run every stage in order; ``progress`` is told about each finished one."""
    results = Workspace()
    for name, value in (("tile", tile), ("sensor", sensor)):
        results.put(name, value, Branch.QUANTITATIVE, "input")
    check_chain(stages, ("tile", "sensor"))
    records = []
    for stage in stages:
        start = time.perf_counter()
        outcome = stage.run(StageView(results, stage), config)
        record = StageRecord(
            stage.key,
            stage.title,
            stage.question,
            stage.branch.value,
            outcome,
            time.perf_counter() - start,
        )
        records.append(record)
        if progress:
            progress(record)
    return PipelineRun(tile, sensor, config, records, results)
