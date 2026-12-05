import tomllib
from pathlib import Path


def test_pilot_config():
    path = Path(__file__).resolve().parents[1] / "configs" / "pilot.toml"
    config = tomllib.loads(path.read_text())
    assert config["service"] == "yellow"
    assert config["horizon_hours"] == 1
    assert config["lag_hours"] == [1, 2, 3, 24, 168]
    assert config["timezone"] == "America/New_York"
