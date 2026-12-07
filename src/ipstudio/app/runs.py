"""Running operations for the app under the shared memory policy (no Streamlit code here).

The app calls the same planner and executor as the command-line scripts, so an image gives the
same result in both. What the app adds is display: a preview of the output is accumulated
while it is written, so even outputs processed in blocks are shown without ever being held in
memory whole. Blocked outputs go to a GeoTIFF under ``data/processed/app_runs`` (only the most
recent few are kept); whole-image outputs stay in memory for display and saving.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ipstudio.core.blocks import ArraySink, ArraySource, BlockOperation, TeeSink
from ipstudio.core.execution import execute
from ipstudio.core.paths import PROCESSED_DIR
from ipstudio.core.planning import ExecutionPlan, MemoryPolicy, plan_execution
from ipstudio.core.types import Raster
from ipstudio.io.block_io import GeoTiffSink, RasterSource, reduce_raster
from ipstudio.io.raster_io import read_raster, write_geotiff
from ipstudio.spatial.histogram import EqualizationMap, array_feed, build_equalization
from ipstudio.visualization.display import PreviewAccumulator

__all__ = ["APP_RUNS_DIR", "RunOutput", "result_equalization", "run_operation", "save_output"]

APP_RUNS_DIR = PROCESSED_DIR / "app_runs"
KEEP_RUNS = 3


@dataclass(frozen=True)
class RunOutput:
    """Result of one app run.

    Attributes
    ----------
    plan : ExecutionPlan
        How the operation was executed.
    preview : np.ndarray
        Display-size output (block means), aligned with ``fit_for_display`` of the input.
    seconds : float
        Processing time.
    result : np.ndarray or None
        Full output (whole-image runs only).
    path : Path or None
        Output GeoTIFF (blocked runs only).
    """

    plan: ExecutionPlan
    preview: np.ndarray
    seconds: float
    result: np.ndarray | None = None
    path: Path | None = None

    def read_window(self, window: tuple[int, int, int, int]) -> np.ndarray:
        """Full-resolution output pixels of ``(row, col, height, width)``, from memory or disk."""
        row, col, height, width = window
        if self.result is not None:
            return self.result[row : row + height, col : col + width]
        return read_raster(self.path, window=window).data


def run_operation(
    raster: Raster,
    operation: BlockOperation,
    policy: MemoryPolicy,
    *,
    signature: str,
    max_side: int = 1600,
    runs_dir: Path = APP_RUNS_DIR,
    force: str | None = None,
) -> RunOutput:
    """Plan and execute ``operation`` on an in-memory raster, accumulating a display preview.

    Parameters
    ----------
    raster : Raster
        Input held in memory (native dtype; reads are views).
    operation : BlockOperation
        Operation with halo and memory model.
    policy : MemoryPolicy
        Shared memory policy.
    signature : str
        Unique description of input and parameters; names the output file of blocked runs.
    max_side : int
        Longest side of the preview.
    runs_dir : Path
        Folder for blocked outputs.
    force : {"whole", "blocked"}, optional
        Override the planner (tests).
    """
    image = raster.data
    height, width = image.shape[:2]
    bands = 1 if image.ndim == 2 else image.shape[2]
    plan = plan_execution(
        (height, width),
        bands,
        operation,
        policy,
        resident_bytes=int(image.nbytes),
        read_bytes_per_pixel=0.0,
        force=force,
    )
    preview = PreviewAccumulator(height, width, max_side)
    source = ArraySource(image)

    if plan.strategy == "whole":
        array_sink = ArraySink(height, width)
        report = execute(
            source, operation, TeeSink(array_sink, preview), plan, nodata=raster.nodata
        )
        return RunOutput(plan, preview.preview, report.seconds, result=array_sink.result)

    runs_dir.mkdir(parents=True, exist_ok=True)
    path = runs_dir / f"{hashlib.sha1(signature.encode()).hexdigest()[:16]}.tif"
    with GeoTiffSink(
        path,
        height,
        width,
        bands,
        "float32",
        transform=raster.transform,
        crs=raster.crs,
        nodata=raster.nodata,
        band_names=raster.band_names,
    ) as file_sink:
        report = execute(source, operation, TeeSink(file_sink, preview), plan, nodata=raster.nodata)
    _prune(runs_dir, keep=KEEP_RUNS, protect=path)
    return RunOutput(plan, preview.preview, report.seconds, path=path)


def result_equalization(output: RunOutput, *, nodata: float | None = None) -> EqualizationMap:
    """Equalization mapping of the full-resolution output (not of its preview).

    Two passes over the output: in memory for whole-image runs, block by block from the
    GeoTIFF for blocked runs, so the cost in memory stays that of one block.
    """
    if output.result is not None:
        data = output.result
        bands = 1 if data.ndim == 2 else data.shape[2]
        return build_equalization(array_feed(data), bands, data.dtype, nodata=nodata)
    source = RasterSource(output.path)
    try:
        return build_equalization(
            lambda update: reduce_raster(source, update),
            source.n_bands,
            source.dtype,
            nodata=nodata,
        )
    finally:
        source.close()


def save_output(
    output: RunOutput, raster: Raster, signature: str, runs_dir: Path = APP_RUNS_DIR
) -> Path:
    """Write the output as a float32 GeoTIFF (blocked runs are already on disk)."""
    if output.path is not None:
        return output.path
    runs_dir.mkdir(parents=True, exist_ok=True)
    path = runs_dir / f"{hashlib.sha1(signature.encode()).hexdigest()[:16]}.tif"
    write_geotiff(path, raster.with_data(output.result), dtype="float32")
    _prune(runs_dir, keep=KEEP_RUNS, protect=path)
    return path


def _prune(folder: Path, *, keep: int, protect: Path) -> None:
    """Delete all but the ``keep`` most recent app outputs (never ``protect``)."""
    outputs = sorted(folder.glob("*.tif"), key=lambda p: p.stat().st_mtime, reverse=True)
    for old in outputs[keep:]:
        if old != protect:
            old.unlink(missing_ok=True)
