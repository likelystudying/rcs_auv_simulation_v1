"""Small math helpers: angles, rotations, saturation."""

from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np

TWO_PI = 2.0 * math.pi
GRAVITY = 9.80665


def clamp(value: float, low: float, high: float) -> float:
    if low > high:
        raise ValueError("low must be <= high")
    return max(low, min(high, value))


def wrap_angle(angle: float) -> float:
    """Wrap an angle in radians to [-pi, pi)."""
    wrapped = (angle + math.pi) % TWO_PI - math.pi
    return wrapped


def wrap_degrees(angle: float) -> float:
    return (angle + 180.0) % 360.0 - 180.0


def heading_error(target: float, current: float) -> float:
    return wrap_angle(target - current)


def deadband(value: float, width: float) -> float:
    if abs(value) <= width:
        return 0.0
    return value - math.copysign(width, value)


def rate_limit(previous: float, target: float, max_rate: float, dt: float) -> float:
    if dt <= 0:
        return previous
    max_step = max_rate * dt
    delta = clamp(target - previous, -max_step, max_step)
    return previous + delta


def rotation_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Body-to-world rotation (ZYX convention)."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


def euler_rate_matrix(roll: float, pitch: float) -> np.ndarray:
    """Map body angular rates (p, q, r) to Euler angle rates."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp = math.cos(pitch)
    if abs(cp) < 1e-6:
        cp = math.copysign(1e-6, cp)
    tp = math.tan(pitch)
    return np.array(
        [
            [1.0, sr * tp, cr * tp],
            [0.0, cr, -sr],
            [0.0, sr / cp, cr / cp],
        ]
    )


def quat_from_euler(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return np.array(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ]
    )


def euler_from_quat(q: Sequence[float]) -> tuple[float, float, float]:
    w, x, y, z = q
    sinr = 2 * (w * x + y * z)
    cosr = 1 - 2 * (x * x + y * y)
    roll = math.atan2(sinr, cosr)
    sinp = 2 * (w * y - z * x)
    sinp = clamp(sinp, -1.0, 1.0)
    pitch = math.asin(sinp)
    siny = 2 * (w * z + x * y)
    cosy = 1 - 2 * (y * y + z * z)
    yaw = math.atan2(siny, cosy)
    return roll, pitch, yaw


def quat_normalize(q: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(q))
    if norm == 0.0:
        return np.array([1.0, 0.0, 0.0, 0.0])
    return q / norm


def mean_angle(angles: Iterable[float]) -> float:
    values = list(angles)
    if not values:
        raise ValueError("mean_angle requires at least one angle")
    s = sum(math.sin(a) for a in values)
    c = sum(math.cos(a) for a in values)
    return math.atan2(s, c)


def distance_2d(a: Sequence[float], b: Sequence[float]) -> float:
    return math.hypot(b[0] - a[0], b[1] - a[1])


def bearing(a: Sequence[float], b: Sequence[float]) -> float:
    """Bearing from a to b in radians, NED frame (0 = north/+x, positive clockwise)."""
    return math.atan2(b[1] - a[1], b[0] - a[0])


class LowPassFilter:
    """First-order IIR low pass filter."""

    def __init__(self, alpha: float, initial: float | None = None) -> None:
        if not 0.0 < alpha <= 1.0:
            raise ValueError("alpha must be in (0, 1]")
        self.alpha = alpha
        self.value = initial

    def update(self, sample: float) -> float:
        if self.value is None:
            self.value = sample
        else:
            self.value = self.alpha * sample + (1.0 - self.alpha) * self.value
        return self.value

    def reset(self, value: float | None = None) -> None:
        self.value = value


class MovingAverage:
    def __init__(self, window: int) -> None:
        if window < 1:
            raise ValueError("window must be >= 1")
        self.window = window
        self._samples: list[float] = []

    def update(self, sample: float) -> float:
        self._samples.append(sample)
        if len(self._samples) > self.window:
            self._samples.pop(0)
        return self.value

    @property
    def value(self) -> float:
        if not self._samples:
            return 0.0
        return sum(self._samples) / len(self._samples)

    def __len__(self) -> int:
        return len(self._samples)
