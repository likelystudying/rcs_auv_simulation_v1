"""Shared data types passed between subsystems."""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import Any

import numpy as np


class VehicleMode(enum.Enum):
    BOOT = "boot"
    IDLE = "idle"
    ARMED = "armed"
    MISSION = "mission"
    MANUAL = "manual"
    SURFACING = "surfacing"
    ABORT = "abort"
    SHUTDOWN = "shutdown"


class Severity(enum.IntEnum):
    INFO = 0
    WARNING = 1
    CRITICAL = 2
    FATAL = 3


@dataclass
class Pose:
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    roll: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0

    def position(self) -> np.ndarray:
        return np.array([self.x, self.y, self.z])

    def attitude(self) -> np.ndarray:
        return np.array([self.roll, self.pitch, self.yaw])

    def copy(self) -> "Pose":
        return Pose(self.x, self.y, self.z, self.roll, self.pitch, self.yaw)


@dataclass
class Twist:
    u: float = 0.0
    v: float = 0.0
    w: float = 0.0
    p: float = 0.0
    q: float = 0.0
    r: float = 0.0

    def linear(self) -> np.ndarray:
        return np.array([self.u, self.v, self.w])

    def angular(self) -> np.ndarray:
        return np.array([self.p, self.q, self.r])


@dataclass
class ImuReading:
    timestamp: float
    accel: np.ndarray
    gyro: np.ndarray
    mag: np.ndarray
    temperature: float = 20.0


@dataclass
class DepthReading:
    timestamp: float
    pressure_pa: float
    depth_m: float
    temperature: float = 15.0


@dataclass
class BatteryReading:
    timestamp: float
    voltage: float
    current: float
    state_of_charge: float
    temperature: float = 25.0


@dataclass
class SonarReading:
    timestamp: float
    range_m: float | None
    confidence: float
    bearing: float = 0.0


@dataclass
class LeakReading:
    timestamp: float
    leaking: bool
    probe_ids: tuple[int, ...] = ()


@dataclass
class SensorSnapshot:
    """Everything the vehicle measured on a single tick."""

    timestamp: float
    imu: ImuReading | None = None
    depth: DepthReading | None = None
    battery: BatteryReading | None = None
    sonar: SonarReading | None = None
    leak: LeakReading | None = None
    extras: dict[str, Any] = field(default_factory=dict)


@dataclass
class NavState:
    timestamp: float
    pose: Pose
    velocity: Twist
    depth: float
    altitude: float | None = None
    valid: bool = True


@dataclass
class Setpoint:
    """High level motion request produced by autonomy and consumed by control."""

    surge: float = 0.0
    heading: float | None = None
    depth: float | None = None
    yaw_rate: float | None = None
    sway: float = 0.0
    hold: bool = False

    def is_stop(self) -> bool:
        return self.surge == 0.0 and self.sway == 0.0 and self.heading is None and self.depth is None


@dataclass
class Wrench:
    """Generalized force in body frame: [X, Y, Z, K, M, N]."""

    fx: float = 0.0
    fy: float = 0.0
    fz: float = 0.0
    tx: float = 0.0
    ty: float = 0.0
    tz: float = 0.0

    def as_array(self) -> np.ndarray:
        return np.array([self.fx, self.fy, self.fz, self.tx, self.ty, self.tz])

    @classmethod
    def from_array(cls, arr: np.ndarray) -> "Wrench":
        values = [float(v) for v in arr]
        if len(values) != 6:
            raise ValueError("wrench array must have 6 elements")
        return cls(*values)


@dataclass
class Event:
    timestamp: float
    source: str
    message: str
    severity: Severity = Severity.INFO
    data: dict[str, Any] = field(default_factory=dict)
