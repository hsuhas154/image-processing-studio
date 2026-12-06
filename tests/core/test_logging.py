import json

import numpy as np

from ipstudio.core.logging_setup import configure_logging, get_logger, log_event


def test_json_lines_output(tmp_path):
    log_file = tmp_path / "logs" / "run.jsonl"
    configure_logging("DEBUG", log_file, console=False)
    logger = get_logger("tests")
    log_event(logger, "stage finished", stage="wiener", runtime_s=np.float64(0.25), shape=(4, 4))
    configure_logging("DEBUG", log_file, console=False)  # reconfiguring must not duplicate
    log_event(logger, "second")
    records = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 2
    assert records[0]["logger"] == "ipstudio.tests"
    assert records[0]["stage"] == "wiener" and records[0]["runtime_s"] == 0.25
    configure_logging("WARNING", None, console=False)


def test_get_logger_namespacing():
    assert get_logger("fusion").name == "ipstudio.fusion"
    assert get_logger("ipstudio.io").name == "ipstudio.io"
