"""Damage and repair: whether the corrections find known defects and undo them.

Good products need no correction, so running the pipeline on them shows that it leaves good data
alone, not that it can repair bad data. Here a clean region gets two known defects: a periodic
pattern on the PAN, and one band displaced by a fraction of a pixel. The pipeline then runs three
times: on the clean region, on the damaged one with its corrections switched off, and on the
damaged one as usual. The clean run's result is the right answer for the other two.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from ipstudio.evaluation.image_quality import psnr
from ipstudio.evaluation.pansharpening_metrics import ergas, sam
from ipstudio.features.alignment import shift_image
from ipstudio.io.sensors import SensorSpec
from ipstudio.io.tiling import TilePair
from ipstudio.pipeline.config import DamageSettings, PipelineConfig
from ipstudio.pipeline.runner import PipelineRun, StageRecord, run_pipeline
from ipstudio.restoration.degradation import add_stripes

__all__ = ["DamageTest", "damage_tile", "run_damage_test"]

#: Pixels of the PAN left out at the borders, where shifted bands rest on mirrored values.
BORDER_MS = 12


def damaged_band(tile: TilePair, settings: DamageSettings) -> str:
    """Name of the band to displace."""
    names = tile.ms.band_names
    band = settings.band or names[0]
    if band not in names:
        raise ValueError(f"damage.band must be one of {list(names)}; got {band!r}.")
    return band


def damage_tile(tile: TilePair, settings: DamageSettings) -> TilePair:
    """Add the pattern to the PAN and displace one MS band."""
    pan = np.squeeze(np.asarray(tile.pan.data, dtype=np.float64))
    amplitude = settings.stripe_percent / 100.0 * float(pan.std())
    down, right = settings.stripe_frequency
    ms = np.array(tile.ms.data, dtype=np.float64)
    band = tile.ms.band_names.index(damaged_band(tile, settings))
    ms[:, :, band] = shift_image(ms[:, :, band], *settings.shift)
    return replace(
        tile,
        pan=tile.pan.with_data(add_stripes(pan, amplitude, (right, down))),
        ms=tile.ms.with_data(ms),
    )


@dataclass(frozen=True)
class DamageTest:
    """The three runs, and the scores of the damaged ones against the clean one."""

    clean: PipelineRun
    ignored: PipelineRun
    repaired: PipelineRun
    scores: dict[str, dict[str, float]]
    band: str

    def as_dict(self) -> dict[str, Any]:
        """Plain dictionary for the run's record."""
        settings = self.repaired.config.damage
        return {
            "damage": {
                "stripe_percent": settings.stripe_percent,
                "stripe_frequency": list(settings.stripe_frequency),
                "band": self.band,
                "shift": list(settings.shift),
            },
            "found": {
                "stripes": self.repaired.stage("S2").outcome.numbers,
                "alignment": self.repaired.stage("S4").outcome.numbers["corrected"],
            },
            "scores_against_the_clean_result": self.scores,
        }


def run_damage_test(
    tile: TilePair,
    sensor: SensorSpec,
    config: PipelineConfig,
    *,
    clean: PipelineRun | None = None,
    progress: Callable[[str, StageRecord], None] | None = None,
) -> DamageTest:
    """Run the pipeline on a clean and a damaged region (``clean``: a run already made)."""

    def run(label: str, region: TilePair, settings: PipelineConfig) -> PipelineRun:
        told = None if progress is None else lambda record: progress(label, record)
        return run_pipeline(region, sensor, settings, progress=told)

    clean = clean or run("clean", tile, config)
    damaged = damage_tile(tile, config.damage)
    off = replace(config.corrections, stripes="never", alignment="never")
    ignored = run("damaged, not corrected", damaged, replace(config, corrections=off))
    repaired = run("damaged, corrected", damaged, config)

    edge = BORDER_MS * tile.ratio
    inner = (slice(edge, -edge),) * 2
    truth = clean.results.get("sharpened")[inner]
    span = float(np.ptp(truth))
    band = tile.ms.band_names.index(damaged_band(tile, config.damage))
    scores = {}
    for label, run_ in (("not corrected", ignored), ("corrected", repaired)):
        result = run_.results.get("sharpened")[inner]
        scores[label] = {
            "ERGAS": ergas(truth, result, tile.ratio),
            "SAM": sam(truth, result),
            "PSNR": psnr(truth, result, span),
            "displaced band PSNR": psnr(truth[:, :, band], result[:, :, band], span),
        }
    return DamageTest(clean, ignored, repaired, scores, tile.ms.band_names[band])
