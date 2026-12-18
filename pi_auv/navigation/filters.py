"""Building-block filters for navigation."""

from __future__ import annotations

import math

import numpy as np

from pi_auv.mathutil import wrap_angle


def tilt_from_accel(accel: np.ndarray) -> tuple[float, float]:
    fx, fy, fz = float(accel[0]), float(accel[1]), float(accel[2])
    roll = math.atan2(-fy, -fz)
    pitch = math.atan2(fx, math.hypot(fy, fz))
    return roll, pitch


def heading_from_mag(mag: np.ndarray, roll: float, pitch: float) -> float:
    mx, my, mz = float(mag[0]), float(mag[1]), float(mag[2])
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    y1 = cr * my - sr * mz
    z1 = sr * my + cr * mz
    x_level = cp * mx + sp * z1
    y_level = y1
    return math.atan2(-y_level, x_level)


class AttitudeFilter:
    """Complementary filter fusing gyro rates with accel tilt and magnetic heading."""

    def __init__(self, tilt_gain: float = 0.02, heading_gain: float = 0.02, accel_trust_band: float = 1.5, declination: float = 0.0) -> None:
        self.tilt_gain = tilt_gain
        self.heading_gain = heading_gain
        self.accel_trust_band = accel_trust_band
        self.declination = declination
        self.roll = 0.0
        self.pitch = 0.0
        self.yaw = 0.0
        self.initialized = False

    def initialize(self, accel: np.ndarray, mag: np.ndarray) -> None:
        self.roll, self.pitch = tilt_from_accel(accel)
        self.yaw = wrap_angle(heading_from_mag(mag, self.roll, self.pitch) + self.declination)
        self.initialized = True

    def update(self, accel: np.ndarray, gyro: np.ndarray, mag: np.ndarray, dt: float) -> tuple[float, float, float]:
        if not self.initialized:
            self.initialize(accel, mag)
            return self.roll, self.pitch, self.yaw
        p, q, r = float(gyro[0]), float(gyro[1]), float(gyro[2])
        sr, cr = math.sin(self.roll), math.cos(self.roll)
        cp = max(math.cos(self.pitch), 1e-3)
        tp = math.tan(self.pitch)
        roll_rate = p + sr * tp * q + cr * tp * r
        pitch_rate = cr * q - sr * r
        yaw_rate = (sr * q + cr * r) / cp
        self.roll = wrap_angle(self.roll + roll_rate * dt)
        self.pitch = self.pitch + pitch_rate * dt
        self.yaw = wrap_angle(self.yaw + yaw_rate * dt)
        g_norm = float(np.linalg.norm(accel))
        if abs(g_norm - 9.80665) < self.accel_trust_band:
            acc_roll, acc_pitch = tilt_from_accel(accel)
            self.roll = wrap_angle(self.roll + self.tilt_gain * wrap_angle(acc_roll - self.roll))
            self.pitch = self.pitch + self.tilt_gain * (acc_pitch - self.pitch)
        mag_yaw = wrap_angle(heading_from_mag(mag, self.roll, self.pitch) + self.declination)
        self.yaw = wrap_angle(self.yaw + self.heading_gain * wrap_angle(mag_yaw - self.yaw))
        return self.roll, self.pitch, self.yaw


class AlphaBetaFilter:
    """Tracks a scalar value and its rate (used for depth and altitude)."""

    def __init__(self, alpha: float = 0.5, beta: float = 0.1) -> None:
        if not (0 < alpha <= 1 and 0 <= beta <= 2):
            raise ValueError("invalid alpha/beta")
        self.alpha = alpha
        self.beta = beta
        self.value: float | None = None
        self.rate = 0.0

    def predict(self, dt: float) -> float | None:
        if self.value is None:
            return None
        self.value += self.rate * dt
        return self.value

    def update(self, measurement: float, dt: float) -> float:
        if self.value is None or dt <= 0:
            self.value = measurement
            self.rate = 0.0
            return self.value
        predicted = self.value + self.rate * dt
        residual = measurement - predicted
        self.value = predicted + self.alpha * residual
        self.rate += self.beta * residual / dt
        return self.value

    def reset(self) -> None:
        self.value = None
        self.rate = 0.0


class SurgeModel:
    """Estimates forward speed from commanded surge force using a drag model.

    Without a DVL the vehicle has no direct speed measurement, so dead
    reckoning relies on this model. Replace with a DVL-backed estimator when
    hardware allows.
    """

    def __init__(self, mass: float, linear_drag: float, quadratic_drag: float) -> None:
        self.mass = mass
        self.linear_drag = linear_drag
        self.quadratic_drag = quadratic_drag
        self.speed = 0.0

    def update(self, surge_force: float, dt: float) -> float:
        drag = self.linear_drag * self.speed + self.quadratic_drag * abs(self.speed) * self.speed
        self.speed += (surge_force - drag) / self.mass * dt
        return self.speed

    def reset(self) -> None:
        self.speed = 0.0
