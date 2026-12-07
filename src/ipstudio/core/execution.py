"""Running an operation according to an :class:`~ipstudio.core.planning.ExecutionPlan`.

This is the single execution path for whole-image and blocked runs, shared by the app and the
command-line scripts, so results do not depend on where an operation is started from.
"""

from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np

from ipstudio.core.blocks import (
    BlockOperation,
    BlockReport,
    BlockSink,
    BlockSource,
    process_blocks,
)
from ipstudio.core.memory import configure_allocator
from ipstudio.core.planning import ExecutionPlan

__all__ = ["execute"]


def execute(
    source: BlockSource,
    operation: BlockOperation,
    sink: BlockSink,
    plan: ExecutionPlan,
    *,
    nodata: float | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> BlockReport:
    """Run ``operation`` from ``source`` into ``sink`` as planned.

    Input pixels whose bands all equal ``nodata`` are written as ``nodata`` in both modes.
    """
    if plan.strategy == "blocked":
        report = process_blocks(
            source,
            operation,
            sink,
            block_size=int(plan.block_size),
            workers=plan.workers,
            nodata=nodata,
            progress=progress,
        )
        report.extra["strategy"] = "blocked"
        return report

    configure_allocator()
    height, width = source.shape
    start = time.perf_counter()
    data = source.read((0, 0, height, width))
    result = operation.run(data, (0, 0, height, width))
    if result.shape[:2] != (height, width):
        raise ValueError(f"{operation.name} changed the image size; operations must preserve it.")
    if nodata is not None:
        invalid = data == nodata if data.ndim == 2 else np.all(data == nodata, axis=2)
        if invalid.any():
            result[invalid] = nodata
    del data
    sink.write((0, 0, height, width), result)
    if progress:
        progress(1, 1)
    return BlockReport(
        operation=operation.name,
        blocks=1,
        block_size=max(height, width),
        halo=int(operation.halo),
        workers=1,
        seconds=time.perf_counter() - start,
        pixels=height * width,
        extra={"strategy": "whole"},
    )
