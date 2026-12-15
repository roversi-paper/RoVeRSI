"""Command line: scoring and usage errors (no model access, no ServeLearnBench needed)."""
import pytest

import fakes
from roversi import driver
from roversi.__main__ import main


def test_score_prints_a_finished_run(tmp_path, capsys):
    scenario = fakes.Scenario()
    root = tmp_path / "run"
    fakes.prepare(root, scenario)
    driver.run(root, scenario, fakes.Services())
    capsys.readouterr()
    assert main(["score", str(root)]) == 0
    assert "| run | clean | 100.00 (16) | 100.00 | 100.00 |" in capsys.readouterr().out


def test_usage_errors_exit_with_code_2(tmp_path, capsys):
    assert main(["score", str(tmp_path / "missing")]) == 2
    assert capsys.readouterr().err.startswith("error:")
    scenario = fakes.Scenario()
    fakes.prepare(tmp_path / "unfinished", scenario)
    assert main(["score", str(tmp_path / "unfinished")]) == 2
    assert "no test result yet" in capsys.readouterr().err


def test_negative_stop_after_is_refused():
    with pytest.raises(SystemExit) as exc:
        main(["run", "somewhere", "--stop-after", "-1"])
    assert exc.value.code == 2
