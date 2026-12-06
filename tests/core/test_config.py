from dataclasses import dataclass, field
from typing import Literal

import pytest

from ipstudio.core.config import ConfigError, from_dict, load_config, save_config, to_dict


@dataclass(frozen=True)
class Filter:
    kind: Literal["ideal", "gaussian", "butterworth"]
    cutoff: float
    order: int = 2


@dataclass(frozen=True)
class Experiment:
    name: str
    filters: list[Filter]
    seed: int | None = None
    size: tuple[int, int] = (256, 256)
    tags: dict[str, str] = field(default_factory=dict)


def test_round_trip(tmp_path):
    raw = {
        "name": "demo",
        "filters": [
            {"kind": "gaussian", "cutoff": 30},
            {"kind": "butterworth", "cutoff": 20.5, "order": 4},
        ],
        "size": [128, 64],
    }
    cfg = from_dict(Experiment, raw)
    assert cfg.filters[0].cutoff == 30.0 and isinstance(cfg.filters[0].cutoff, float)
    assert cfg.size == (128, 64) and cfg.seed is None
    path = save_config(cfg, tmp_path / "run" / "config.yaml")
    assert load_config(path, Experiment) == cfg
    assert to_dict(cfg)["filters"][1]["order"] == 4


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ({"name": "x", "filters": [], "colour": 1}, "unknown key"),
        ({"filters": []}, "name: required"),
        ({"name": "x", "filters": [{"kind": "box", "cutoff": 1}]}, r"filters\[0\].kind"),
        ({"name": "x", "filters": [{"kind": "ideal", "cutoff": "high"}]}, r"filters\[0\].cutoff"),
        ({"name": "x", "filters": [], "size": [1, 2, 3]}, "expected 2 items"),
        ({"name": "x", "filters": [], "seed": True}, "seed"),
    ],
)
def test_errors_name_the_key(raw, message):
    with pytest.raises(ConfigError, match=message):
        from_dict(Experiment, raw)


def test_section_loading(tmp_path):
    path = tmp_path / "all.yaml"
    path.write_text("lowpass:\n  kind: ideal\n  cutoff: 10\n", encoding="utf-8")
    assert load_config(path, Filter, section="lowpass").cutoff == 10.0
    with pytest.raises(ConfigError, match="missing section"):
        load_config(path, Filter, section="highpass")
