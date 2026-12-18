"""Vehicle configuration loaded from JSON with typed defaults."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any


@dataclass
class ThrusterConfig:
    name: str
    channel: int
    position: tuple[float, float, float]
    direction: tuple[float, float, float]
    max_thrust_n: float = 30.0
    min_thrust_n: float = -25.0
    reversed: bool = False


@dataclass
class HullConfig:
    mass_kg: float = 12.0
    buoyancy_n: float = 119.0
    length_m: float = 0.9
    radius_m: float = 0.08
    center_of_buoyancy: tuple[float, float, float] = (0.0, 0.0, -0.05)
    inertia: tuple[float, float, float] = (0.04, 0.6, 0.6)
    linear_drag: tuple[float, float, float, float, float, float] = (4.0, 12.0, 12.0, 0.8, 4.0, 4.0)
    quadratic_drag: tuple[float, float, float, float, float, float] = (8.0, 30.0, 30.0, 0.2, 2.0, 2.0)
    added_mass: tuple[float, float, float, float, float, float] = (1.0, 6.0, 6.0, 0.01, 0.3, 0.3)
    fin_lift: float = 30.0
    fin_lever_m: float = 0.4


@dataclass
class BatteryConfig:
    cells: int = 4
    capacity_ah: float = 10.0
    cell_full_v: float = 4.2
    cell_empty_v: float = 3.3
    internal_resistance_ohm: float = 0.05
    idle_current_a: float = 0.8


@dataclass
class ControlConfig:
    rate_hz: float = 20.0
    depth_kp: float = 40.0
    depth_ki: float = 2.0
    depth_kd: float = 20.0
    heading_kp: float = 3.0
    heading_ki: float = 0.05
    heading_kd: float = 1.0
    surge_kp: float = 25.0
    surge_ki: float = 4.0
    surge_kd: float = 0.0
    pitch_kp: float = 6.0
    pitch_kd: float = 1.5
    max_surge_mps: float = 1.5


@dataclass
class SafetyConfig:
    max_depth_m: float = 30.0
    min_altitude_m: float = 1.0
    battery_warn_soc: float = 0.3
    battery_abort_soc: float = 0.15
    watchdog_timeout_s: float = 1.0
    max_mission_time_s: float = 3600.0
    geofence_radius_m: float = 500.0
    max_pitch_rad: float = 0.8
    max_roll_rad: float = 0.8


@dataclass
class EnvironmentConfig:
    water_density: float = 1025.0
    surface_pressure_pa: float = 101325.0
    seafloor_depth_m: float = 40.0
    current_ned: tuple[float, float, float] = (0.0, 0.0, 0.0)
    current_noise: float = 0.0
    water_temp_c: float = 12.0
    seed: int | None = 1


@dataclass
class SensorNoiseConfig:
    accel_std: float = 0.02
    gyro_std: float = 0.002
    gyro_bias_walk: float = 1e-5
    mag_std: float = 0.5
    depth_std: float = 0.01
    sonar_std: float = 0.05
    sonar_max_range_m: float = 30.0
    sonar_dropout_prob: float = 0.0


def default_thrusters() -> list[ThrusterConfig]:
    return [
        ThrusterConfig("port", 0, (-0.35, -0.12, 0.0), (1.0, 0.0, 0.0)),
        ThrusterConfig("starboard", 1, (-0.35, 0.12, 0.0), (1.0, 0.0, 0.0)),
        ThrusterConfig("vertical_fwd", 2, (0.25, 0.0, 0.0), (0.0, 0.0, 1.0)),
        ThrusterConfig("vertical_aft", 3, (-0.25, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ]


@dataclass
class VehicleConfig:
    name: str = "pi-auv"
    hull: HullConfig = field(default_factory=HullConfig)
    battery: BatteryConfig = field(default_factory=BatteryConfig)
    control: ControlConfig = field(default_factory=ControlConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    environment: EnvironmentConfig = field(default_factory=EnvironmentConfig)
    noise: SensorNoiseConfig = field(default_factory=SensorNoiseConfig)
    thrusters: list[ThrusterConfig] = field(default_factory=default_thrusters)
    sim_dt: float = 0.01
    telemetry_dir: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.to_json())


class ConfigError(ValueError):
    pass


def _coerce(cls: type, data: Any) -> Any:
    if not is_dataclass(cls):
        return data
    if not isinstance(data, dict):
        raise ConfigError(f"expected mapping for {cls.__name__}, got {type(data).__name__}")
    known = {f.name: f for f in fields(cls)}
    unknown = set(data) - set(known)
    if unknown:
        raise ConfigError(f"unknown keys for {cls.__name__}: {sorted(unknown)}")
    kwargs: dict[str, Any] = {}
    for name, value in data.items():
        target = _NESTED.get((cls.__name__, name))
        if target is not None:
            kwargs[name] = _coerce(target, value)
        elif name == "thrusters":
            kwargs[name] = [_coerce(ThrusterConfig, item) for item in value]
        elif isinstance(value, list):
            kwargs[name] = tuple(value)
        else:
            kwargs[name] = value
    return cls(**kwargs)


_NESTED: dict[tuple[str, str], type] = {
    ("VehicleConfig", "hull"): HullConfig,
    ("VehicleConfig", "battery"): BatteryConfig,
    ("VehicleConfig", "control"): ControlConfig,
    ("VehicleConfig", "safety"): SafetyConfig,
    ("VehicleConfig", "environment"): EnvironmentConfig,
    ("VehicleConfig", "noise"): SensorNoiseConfig,
}


def validate(config: VehicleConfig) -> list[str]:
    problems: list[str] = []
    if config.sim_dt <= 0:
        problems.append("sim_dt must be positive")
    if config.control.rate_hz <= 0:
        problems.append("control.rate_hz must be positive")
    if config.sim_dt > 0 and config.control.rate_hz > 1.0 / config.sim_dt:
        problems.append("control.rate_hz cannot exceed physics rate")
    if config.hull.mass_kg <= 0:
        problems.append("hull.mass_kg must be positive")
    if not config.thrusters:
        problems.append("at least one thruster is required")
    channels = [t.channel for t in config.thrusters]
    if len(channels) != len(set(channels)):
        problems.append("thruster channels must be unique")
    names = [t.name for t in config.thrusters]
    if len(names) != len(set(names)):
        problems.append("thruster names must be unique")
    if not 0 < config.safety.battery_abort_soc < config.safety.battery_warn_soc < 1:
        problems.append("battery thresholds must satisfy 0 < abort < warn < 1")
    if config.safety.max_depth_m >= config.environment.seafloor_depth_m + 100:
        problems.append("max_depth_m is unrealistically deep for the environment")
    return problems


def from_dict(data: dict[str, Any]) -> VehicleConfig:
    config = _coerce(VehicleConfig, data)
    problems = validate(config)
    if problems:
        raise ConfigError("; ".join(problems))
    return config


def load(path: str | Path) -> VehicleConfig:
    return from_dict(json.loads(Path(path).read_text()))
