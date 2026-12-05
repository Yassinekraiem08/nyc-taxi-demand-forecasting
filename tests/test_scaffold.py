import tomllib
from pathlib import Path


def test_pilot_config():
    path = Path(__file__).resolve().parents[1] / "configs" / "pilot.toml"
    config = tomllib.loads(path.read_text())
    assert config["horizons_minutes"] == [15]
    assert len(config["assets"]) == 3
    assert config["timezone"] == "America/New_York"
