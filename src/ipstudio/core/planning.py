"""Deciding how to run an operation within a memory budget: whole image or in blocks.

Every entry point (app pages, command-line scripts, notebooks) asks :func:`plan_execution`
and runs the result with :func:`ipstudio.core.execution.execute`, so the same input and
parameters are always processed the same way, wherever they are run from.

* **Whole image** when the estimated peak fits the budget. This is exact for every operation,
  including non-local ones such as the ideal filter.
* **Blocked** otherwise, with the block size and worker count that maximize throughput while
  staying within the budget. For local operations the result equals whole-image processing.

The effective budget is ``min(memory_budget_gb, ram_fraction x total RAM)``, so a machine with
less memory than the configured budget is protected automatically.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import psutil

from ipstudio.core.blocks import BlockOperation
from ipstudio.core.config import from_dict, load_yaml
from ipstudio.core.paths import CONFIG_DIR

__all__ = ["ExecutionPlan", "MemoryPolicy", "load_memory_policy", "plan_execution"]

GB = 1024**3


@dataclass(frozen=True)
class MemoryPolicy:
    """Memory limits for planning (see ``configs/processing.yaml``)."""

    memory_budget_gb: float = 10.0
    ram_fraction: float = 0.7
    baseline_gb: float = 1.0
    max_workers: int = 8
    block_sizes: tuple[int, ...] = (2048, 1024, 512, 256)

    def __post_init__(self) -> None:
        if self.memory_budget_gb <= self.baseline_gb:
            raise ValueError("memory_budget_gb must exceed baseline_gb.")
        if not 0 < self.ram_fraction <= 1:
            raise ValueError(f"ram_fraction must lie in (0, 1]; got {self.ram_fraction}.")
        if self.max_workers < 1 or not self.block_sizes:
            raise ValueError("max_workers must be >= 1 and block_sizes non-empty.")

    @property
    def budget_bytes(self) -> int:
        """Effective budget: the configured limit or the RAM share, whichever is smaller."""
        ram_share = self.ram_fraction * psutil.virtual_memory().total
        return int(min(self.memory_budget_gb * GB, ram_share))


@dataclass(frozen=True)
class ExecutionPlan:
    """How an operation will run and why."""

    strategy: Literal["whole", "blocked"]
    estimated_peak_bytes: int
    budget_bytes: int
    block_size: int | None = None
    workers: int = 1
    reason: str = ""

    @property
    def summary(self) -> str:
        """One-line human-readable description."""
        peak = self.estimated_peak_bytes / GB
        budget = self.budget_bytes / GB
        if self.strategy == "whole":
            return f"whole image (estimated peak {peak:.1f} GB of {budget:.1f} GB)"
        return (
            f"blocks of {self.block_size} px with {self.workers} worker(s) "
            f"(estimated peak {peak:.1f} GB of {budget:.1f} GB)"
        )

    def as_dict(self) -> dict[str, object]:
        """Plain dictionary for run records."""
        return {
            "strategy": self.strategy,
            "block_size": self.block_size,
            "workers": self.workers,
            "estimated_peak_gb": round(self.estimated_peak_bytes / GB, 2),
            "budget_gb": round(self.budget_bytes / GB, 2),
            "reason": self.reason,
        }


def load_memory_policy(path: str | Path = CONFIG_DIR / "processing.yaml") -> MemoryPolicy:
    """Load the memory policy from YAML."""
    return from_dict(MemoryPolicy, load_yaml(path), path="processing")


def plan_execution(
    shape: tuple[int, int],
    bands: int,
    operation: BlockOperation,
    policy: MemoryPolicy,
    *,
    resident_bytes: int = 0,
    read_bytes_per_pixel: float = 8.0,
    force: Literal["whole", "blocked"] | None = None,
) -> ExecutionPlan:
    """Choose whole-image or blocked execution for one operation.

    Parameters
    ----------
    shape : tuple of int
        ``(height, width)`` of the input.
    bands : int
        Number of input bands.
    operation : BlockOperation
        The operation, with its halo and memory model.
    policy : MemoryPolicy
        Budget and limits.
    resident_bytes : int
        Memory already held by the input for the whole run (an in-memory image in the app).
    read_bytes_per_pixel : float
        Bytes per pixel of the arrays the source returns per read (8 x bands for float64 file
        reads; 0 for an in-memory array whose reads are views).
    force : {"whole", "blocked"}, optional
        Override the choice (tests and comparisons); the estimate is still reported.

    Returns
    -------
    ExecutionPlan
        The chosen strategy with its estimated peak memory.
    """
    height, width = shape
    budget = policy.budget_bytes
    fixed = policy.baseline_gb * GB + resident_bytes
    model = operation.memory

    whole_peak = int(
        fixed + height * width * read_bytes_per_pixel + model.peak_bytes(height, width, bands)
    )
    if force == "whole" or (force is None and whole_peak <= budget):
        reason = "fits the budget" if whole_peak <= budget else "forced"
        return ExecutionPlan("whole", whole_peak, budget, reason=reason)

    best: tuple[float, int, int, int] | None = None  # (score, block, workers, peak)
    halo = int(operation.halo)
    for block in policy.block_sizes:
        side = min(block, max(height, width)) + 2 * halo
        working = side * side * read_bytes_per_pixel + model.peak_bytes(side, side, bands)
        finished = block * block * 8.0 * bands  # finished cores waiting to be written
        efficiency = (block / (block + 2 * halo)) ** 2
        for workers in range(policy.max_workers, 0, -1):
            peak = fixed + workers * working + 2 * workers * finished
            if peak <= budget:
                score = workers * efficiency
                if best is None or score > best[0] or (score == best[0] and block > best[1]):
                    best = (score, block, workers, int(peak))
                break
    if best is None:
        smallest = policy.block_sizes[-1]
        raise MemoryError(
            f"{operation.name} cannot run within {budget / GB:.1f} GB even with one worker and "
            f"{smallest}-pixel blocks (halo {halo}). Raise memory_budget_gb or use smaller blocks."
        )
    _, block, workers, peak = best
    reason = "forced" if force == "blocked" else f"whole image would need {whole_peak / GB:.1f} GB"
    return ExecutionPlan("blocked", peak, budget, block_size=block, workers=workers, reason=reason)
