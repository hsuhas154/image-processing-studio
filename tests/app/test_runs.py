import numpy as np
import pytest
from affine import Affine

from ipstudio.app.runs import result_equalization, run_operation, save_output
from ipstudio.core.planning import MemoryPolicy
from ipstudio.core.types import Raster
from ipstudio.frequency.highboost import EmphasisFilter
from ipstudio.frequency.presets import to_block_operation
from ipstudio.io.raster_io import read_raster
from ipstudio.visualization.display import fit_for_display


def make_raster(rng):
    data = rng.integers(0, 255, size=(700, 900, 3)).astype(np.uint8)
    return Raster(
        data, ("red", "green", "blue"), transform=Affine(1, 0, 0, 0, -1, 0), source_dtype="uint8"
    )


def test_whole_and_blocked_runs_agree(tmp_path, rng):
    raster = make_raster(rng)
    op = to_block_operation(
        EmphasisFilter.highboost("gaussian", 0.08, 2.0), representation="luminance"
    )
    policy = MemoryPolicy(block_sizes=(256,))
    whole = run_operation(
        raster, op, policy, signature="w", max_side=300, runs_dir=tmp_path, force="whole"
    )
    blocked = run_operation(
        raster, op, policy, signature="b", max_side=300, runs_dir=tmp_path, force="blocked"
    )
    assert whole.plan.strategy == "whole" and whole.result is not None and whole.path is None
    assert blocked.plan.strategy == "blocked" and blocked.path.is_file() and blocked.result is None
    # The streamed preview is exactly the block-mean preview of the full result.
    np.testing.assert_allclose(whole.preview, fit_for_display(whole.result, 300), atol=1e-9)
    assert np.abs(whole.preview - blocked.preview).max() < 2e-3 * 255
    on_disk = read_raster(blocked.path)
    assert np.abs(on_disk.data - whole.result).max() < 2e-3 * 255
    assert on_disk.band_names == ("red", "green", "blue")


def test_save_output_and_pruning(tmp_path, rng):
    raster = make_raster(rng)
    op = to_block_operation(EmphasisFilter.highboost("gaussian", 0.08, 2.0))
    policy = MemoryPolicy(block_sizes=(512,))
    whole = run_operation(raster, op, policy, signature="w", runs_dir=tmp_path, force="whole")
    path = save_output(whole, raster, "w", runs_dir=tmp_path)
    assert read_raster(path).data.shape == (700, 900, 3)
    for i in range(5):
        run_operation(raster, op, policy, signature=f"b{i}", runs_dir=tmp_path, force="blocked")
    assert len(list(tmp_path.glob("*.tif"))) == 3  # only the most recent outputs are kept


def test_read_window_matches_between_strategies(tmp_path, rng):
    raster = make_raster(rng)
    op = to_block_operation(EmphasisFilter.highboost("gaussian", 0.08, 2.0))
    policy = MemoryPolicy(block_sizes=(256,))
    whole = run_operation(raster, op, policy, signature="w", runs_dir=tmp_path, force="whole")
    blocked = run_operation(raster, op, policy, signature="b", runs_dir=tmp_path, force="blocked")
    window = (100, 250, 64, 80)
    a, b = whole.read_window(window), blocked.read_window(window)
    assert a.shape == b.shape == (64, 80, 3)
    assert np.abs(a - b).max() < 2e-3 * 255


def test_equalization_of_whole_and_blocked_results_agree(tmp_path, rng):
    raster = make_raster(rng)
    op = to_block_operation(EmphasisFilter("gaussian", 0.05, 0.3, 2.0))
    policy = MemoryPolicy(block_sizes=(256,))
    whole = run_operation(raster, op, policy, signature="w", runs_dir=tmp_path, force="whole")
    blocked = run_operation(raster, op, policy, signature="b", runs_dir=tmp_path, force="blocked")
    from_memory = result_equalization(whole)
    from_disk = result_equalization(blocked)
    sample = whole.result[::37, ::41]
    # The disk copy is float32; the two mappings agree to well within one grey level.
    assert np.abs(from_memory.apply(sample) - from_disk.apply(sample)).max() < 2e-3
    shown = from_memory.apply(whole.result)
    assert np.quantile(shown, 0.5) == pytest.approx(0.5, abs=0.01)
