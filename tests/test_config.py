"""Run configuration: defaults, checks, and the shipped configuration files."""
import json
import math
from pathlib import Path

import pytest

from roversi.config import DEFAULTS, config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_defaults_are_valid():
    assert config() == DEFAULTS and config({}) == DEFAULTS


@pytest.mark.parametrize("overrides", [[], ["condition"], "clean", 3])
def test_overrides_must_be_an_object(overrides):
    with pytest.raises(ValueError, match="JSON object"):
        config(overrides)


@pytest.mark.parametrize("overrides", [
    {"unknown_key": 1}, {"condition": "random"}, {"workers": True}, {"workers": 0}, {"batch_size": 1.5},
    {"verification": 1}, {"monitoring": "false"}, {"merge_at": math.nan}, {"reject_at": math.inf},
    {"remove_at": 0}, {"merge_at": 0}, {"noise_rate": 0.5}, {"noise_rate": -0.1}, {"seed": ""},
])
def test_invalid_configurations_are_refused(overrides):
    with pytest.raises(ValueError):
        config(overrides)


def test_shipped_configurations():
    files = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(CONFIGS.glob("*.json"))}
    for overrides in files.values():
        config(overrides)
    assert files["roversi-clean"] == {"condition": "clean"}
    assert files["roversi-systematic30"] == {"condition": "systematic"}
    for name, overrides in files.items():
        if name.startswith("ablation-"):
            condition = "clean" if name.endswith("-clean") else "systematic"
            assert overrides["condition"] == condition
            flags = {k: v for k, v in overrides.items() if k != "condition"}
            assert flags in ({"verification": False}, {"verification": False, "monitoring": False},
                             {"remove_at": 1000})
