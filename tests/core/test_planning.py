from types import SimpleNamespace

import numpy as np
import pytest

from ipstudio.core.blocks import ArraySink, ArraySource, BlockOperation, MemoryModel
from ipstudio.core.execution import execute
from ipstudio.core.planning import GB, MemoryPolicy, load_memory_policy, plan_execution

OP = BlockOperation(lambda a: a, halo=10, name="op", memory=MemoryModel(per_band=8, work=24))


def test_shipped_policy():
    policy = load_memory_policy()
    assert policy.memory_budget_gb == 10.0 and policy.ram_fraction == 0.7


def test_budget_is_capped_by_ram(monkeypatch):
    monkeypatch.setattr("psutil.virtual_memory", lambda: SimpleNamespace(total=8 * GB))
    assert MemoryPolicy(memory_budget_gb=10).budget_bytes == int(0.7 * 8 * GB)
    monkeypatch.setattr("psutil.virtual_memory", lambda: SimpleNamespace(total=64 * GB))
    assert MemoryPolicy(memory_budget_gb=10).budget_bytes == 10 * GB


def test_whole_when_it_fits_blocked_otherwise(monkeypatch):
    monkeypatch.setattr("psutil.virtual_memory", lambda: SimpleNamespace(total=64 * GB))
    policy = MemoryPolicy(memory_budget_gb=4, baseline_gb=1)
    small = plan_execution((2000, 2000), 1, OP, policy)
    assert small.strategy == "whole" and small.estimated_peak_bytes <= policy.budget_bytes
    big = plan_execution((40000, 40000), 1, OP, policy)
    assert big.strategy == "blocked" and big.estimated_peak_bytes <= policy.budget_bytes
    assert big.block_size in policy.block_sizes and 1 <= big.workers <= policy.max_workers
    assert "whole image would need" in big.reason
    assert big.as_dict()["strategy"] == "blocked" and "blocks of" in big.summary


def test_more_bands_or_less_memory_shrinks_the_plan(monkeypatch):
    monkeypatch.setattr("psutil.virtual_memory", lambda: SimpleNamespace(total=64 * GB))
    roomy = plan_execution((30000, 30000), 6, OP, MemoryPolicy(memory_budget_gb=8))
    tight = plan_execution((30000, 30000), 6, OP, MemoryPolicy(memory_budget_gb=1.6, baseline_gb=1))
    assert roomy.workers * roomy.block_size**2 >= tight.workers * tight.block_size**2


def test_impossible_budget_and_forcing(monkeypatch):
    monkeypatch.setattr("psutil.virtual_memory", lambda: SimpleNamespace(total=64 * GB))
    policy = MemoryPolicy(memory_budget_gb=1.001, baseline_gb=1, block_sizes=(2048,))
    with pytest.raises(MemoryError, match="cannot run within"):
        plan_execution((40000, 40000), 3, OP, policy)
    forced = plan_execution((100, 100), 1, OP, MemoryPolicy(), force="blocked")
    assert forced.strategy == "blocked" and forced.reason == "forced"


def test_policy_validation():
    with pytest.raises(ValueError, match="exceed"):
        MemoryPolicy(memory_budget_gb=1, baseline_gb=1)
    with pytest.raises(ValueError, match="ram_fraction"):
        MemoryPolicy(ram_fraction=1.5)


def test_execute_whole_and_blocked_agree_and_keep_nodata(rng):
    from scipy import ndimage

    image = rng.uniform(1, 100, size=(300, 260, 2))
    image[:10, :10] = 0.0
    op = BlockOperation(lambda a: ndimage.uniform_filter(a, (9, 9, 1), mode="reflect"), halo=4)
    whole, blocked = ArraySink(300, 260), ArraySink(300, 260)
    execute(
        ArraySource(image),
        op,
        whole,
        plan_execution((300, 260), 2, op, MemoryPolicy(), force="whole"),
        nodata=0.0,
    )
    plan = plan_execution((300, 260), 2, op, MemoryPolicy(block_sizes=(64,)), force="blocked")
    report = execute(ArraySource(image), op, blocked, plan, nodata=0.0)
    np.testing.assert_allclose(blocked.result, whole.result, atol=1e-12)
    assert np.all(whole.result[:10, :10] == 0.0) and report.extra["strategy"] == "blocked"


def test_array_sink_takes_whole_output_without_copy():
    sink = ArraySink(4, 5)
    data = np.ones((4, 5))
    sink.write((0, 0, 4, 5), data)
    assert sink.result is data
