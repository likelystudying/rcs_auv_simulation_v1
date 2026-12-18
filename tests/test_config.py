import json

import pytest

from pi_auv.config import ConfigError, ThrusterConfig, VehicleConfig, from_dict, load, validate


def test_default_config_is_valid(config):
    assert validate(config) == []


def test_round_trip_through_dict(config):
    assert from_dict(config.to_dict()) == config


def test_save_and_load(tmp_path, config):
    path = tmp_path / "vehicle.json"
    config.save(path)
    loaded = load(path)
    assert loaded == config
    assert json.loads(path.read_text())["name"] == "pi-auv"


def test_partial_override():
    cfg = from_dict({"name": "test", "safety": {"max_depth_m": 10.0}})
    assert cfg.name == "test"
    assert cfg.safety.max_depth_m == 10.0
    assert cfg.safety.battery_warn_soc == 0.3


def test_unknown_key_rejected():
    with pytest.raises(ConfigError, match="unknown keys"):
        from_dict({"bogus": 1})


def test_nested_unknown_key_rejected():
    with pytest.raises(ConfigError):
        from_dict({"hull": {"colour": "yellow"}})


def test_non_mapping_section_rejected():
    with pytest.raises(ConfigError):
        from_dict({"hull": 3})


def test_lists_become_tuples():
    cfg = from_dict({"environment": {"current_ned": [0.1, 0.0, 0.0]}})
    assert cfg.environment.current_ned == (0.1, 0.0, 0.0)


def test_thrusters_parsed():
    cfg = from_dict({"thrusters": [{"name": "a", "channel": 0, "position": [0, 0, 0], "direction": [1, 0, 0]}]})
    assert isinstance(cfg.thrusters[0], ThrusterConfig)
    assert cfg.thrusters[0].direction == (1, 0, 0)


@pytest.mark.parametrize(
    "mutate,fragment",
    [
        (lambda c: setattr(c, "sim_dt", 0), "sim_dt"),
        (lambda c: setattr(c.control, "rate_hz", 1000), "physics rate"),
        (lambda c: setattr(c.hull, "mass_kg", -1), "mass"),
        (lambda c: setattr(c, "thrusters", []), "thruster"),
        (lambda c: setattr(c.safety, "battery_abort_soc", 0.5), "battery"),
    ],
)
def test_validation_problems(mutate, fragment):
    cfg = VehicleConfig()
    mutate(cfg)
    assert any(fragment in p for p in validate(cfg))


def test_duplicate_channels_detected():
    cfg = VehicleConfig()
    cfg.thrusters[1].channel = cfg.thrusters[0].channel
    assert "thruster channels must be unique" in validate(cfg)


def test_invalid_config_raises():
    with pytest.raises(ConfigError):
        from_dict({"sim_dt": -1})
