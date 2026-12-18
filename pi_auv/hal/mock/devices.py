"""Mock device implementations that sample the simulated world."""

from __future__ import annotations

import math

import numpy as np

from pi_auv.config import BatteryConfig, SensorNoiseConfig, ThrusterConfig
from pi_auv.hal.interfaces import (
    BatteryMonitor,
    DepthSensor,
    DeviceError,
    Imu,
    LeakSensor,
    Sonar,
    Thruster,
)
from pi_auv.hal.mock.bus import EscProfile, MockPwmController
from pi_auv.hal.mock.faults import FaultInjector
from pi_auv.hal.mock.truth import TruthProvider
from pi_auv.mathutil import GRAVITY, clamp, rotation_matrix
from pi_auv.types import BatteryReading, DepthReading, ImuReading, LeakReading, SonarReading

EARTH_FIELD_NED = np.array([20.0, 0.0, 45.0])


class _SimDevice:
    """Mixin giving mock devices access to truth, RNG and fault injection."""

    name: str
    truth: TruthProvider
    rng: np.random.Generator
    faults: FaultInjector

    def _init_sim(self, truth: TruthProvider, rng: np.random.Generator | None, faults: FaultInjector | None) -> None:
        self.truth = truth
        self.rng = rng if rng is not None else np.random.default_rng(0)
        self.faults = faults if faults is not None else FaultInjector()
        self._last_value: object | None = None

    def _fault(self, kind: str) -> bool:
        return self.faults.has(self.name, kind, self.truth.now())

    def _fault_mag(self, kind: str) -> float:
        return self.faults.magnitude(self.name, kind, self.truth.now())

    def _check_dead(self) -> None:
        if self._fault("dead"):
            self.mark_fault("simulated device death")
            raise DeviceError(f"{self.name}: no response")


class MockThruster(Thruster):
    """Thruster driven through a mock PWM channel.

    Includes a first-order motor lag so commanded and actual thrust differ.
    """

    def __init__(self, config: ThrusterConfig, pwm: MockPwmController, time_constant_s: float = 0.1, esc: EscProfile | None = None) -> None:
        super().__init__(config.name)
        self.config = config
        self.pwm = pwm
        self.esc = esc or EscProfile()
        self.time_constant_s = time_constant_s
        self._command = 0.0
        self._actual = 0.0
        self.failed = False

    def _open(self) -> None:
        if not self.pwm.enabled:
            self.pwm.enable()
        self.pwm.set_pulse_us(self.config.channel, self.esc.neutral_us)

    def _close(self) -> None:
        if self.pwm.enabled:
            self.pwm.set_pulse_us(self.config.channel, self.esc.neutral_us)
        self._command = 0.0

    def set_command(self, command: float) -> None:
        self.require_ready()
        if math.isnan(command):
            raise DeviceError(f"{self.name}: NaN command")
        command = clamp(command, -1.0, 1.0)
        if self.config.reversed:
            command = -command
        self._command = command
        self.pwm.set_pulse_us(self.config.channel, self.esc.to_pulse(command))

    @property
    def command(self) -> float:
        return -self._command if self.config.reversed else self._command

    def step(self, dt: float) -> None:
        pulse = self.pwm.pulse_us(self.config.channel)
        powered = self.healthy and self.pwm.enabled and pulse > 0
        target = self.esc.to_command(pulse) if powered and not self.failed else 0.0
        if self.time_constant_s <= 0:
            self._actual = target
        else:
            alpha = min(1.0, dt / self.time_constant_s)
            self._actual += alpha * (target - self._actual)

    def thrust_newtons(self) -> float:
        cmd = self._actual
        if cmd >= 0:
            return cmd * abs(cmd) * self.config.max_thrust_n
        return cmd * abs(cmd) * abs(self.config.min_thrust_n)

    def current_draw(self) -> float:
        return 18.0 * abs(self._actual) ** 1.5


class MockImu(_SimDevice, Imu):
    """9-DOF IMU producing specific force, angular rate and magnetic field."""

    def __init__(self, name: str, truth: TruthProvider, noise: SensorNoiseConfig, rng: np.random.Generator | None = None, faults: FaultInjector | None = None) -> None:
        super().__init__(name)
        self._init_sim(truth, rng, faults)
        self.noise = noise
        self.gyro_bias = np.zeros(3)
        self.gyro_offset = np.zeros(3)
        self._last: ImuReading | None = None

    def calibrate(self, samples: int = 100) -> None:
        self.require_ready()
        acc = np.zeros(3)
        for _ in range(samples):
            acc += self._raw_gyro()
        self.gyro_offset = acc / samples

    def _raw_gyro(self) -> np.ndarray:
        tw = self.truth.true_twist()
        self.gyro_bias += self.rng.normal(0.0, self.noise.gyro_bias_walk, 3)
        return tw.angular() + self.gyro_bias + self.rng.normal(0.0, self.noise.gyro_std, 3)

    def read(self) -> ImuReading:
        self.require_ready()
        self._check_dead()
        self.read_count += 1
        if self._fault("stuck") and self._last is not None:
            return self._last
        pose = self.truth.true_pose()
        rot = rotation_matrix(pose.roll, pose.pitch, pose.yaw)
        accel = self.truth.true_specific_force() + self.rng.normal(0.0, self.noise.accel_std, 3)
        extra = self._fault_mag("noise")
        if extra > 0:
            accel = accel + self.rng.normal(0.0, extra, 3)
        gyro = self._raw_gyro() - self.gyro_offset + self._fault_mag("bias")
        mag = rot.T @ EARTH_FIELD_NED + self.rng.normal(0.0, self.noise.mag_std, 3)
        reading = ImuReading(self.truth.now(), accel, gyro, mag, self.truth.water_temperature())
        self._last = reading
        return reading


class MockDepthSensor(_SimDevice, DepthSensor):
    """Bar30-style pressure sensor."""

    def __init__(self, name: str, truth: TruthProvider, noise: SensorNoiseConfig, water_density: float = 1025.0, rng: np.random.Generator | None = None, faults: FaultInjector | None = None) -> None:
        super().__init__(name)
        self._init_sim(truth, rng, faults)
        self.noise = noise
        self.water_density = water_density
        self.surface_pressure = 101325.0
        self._last: DepthReading | None = None

    def zero(self) -> None:
        self.require_ready()
        self.surface_pressure = self.truth.true_pressure()

    def pressure_to_depth(self, pressure: float) -> float:
        return (pressure - self.surface_pressure) / (self.water_density * GRAVITY)

    def read(self) -> DepthReading:
        self.require_ready()
        self._check_dead()
        self.read_count += 1
        if self._fault("stuck") and self._last is not None:
            return self._last
        noise_pa = self.noise.depth_std * self.water_density * GRAVITY
        pressure = self.truth.true_pressure() + self.rng.normal(0.0, noise_pa)
        pressure += self._fault_mag("bias") * self.water_density * GRAVITY
        extra = self._fault_mag("noise")
        if extra > 0:
            pressure += self.rng.normal(0.0, extra * self.water_density * GRAVITY)
        reading = DepthReading(self.truth.now(), pressure, self.pressure_to_depth(pressure), self.truth.water_temperature())
        self._last = reading
        return reading


class MockBatteryMonitor(_SimDevice, BatteryMonitor):
    """Coulomb-counting battery model with simple voltage sag."""

    def __init__(self, name: str, truth: TruthProvider, config: BatteryConfig, initial_soc: float = 1.0, faults: FaultInjector | None = None) -> None:
        super().__init__(name)
        self._init_sim(truth, None, faults)
        self.config = config
        self.soc = clamp(initial_soc, 0.0, 1.0)
        self.consumed_ah = 0.0
        self._last_time: float | None = None

    def open_circuit_voltage(self) -> float:
        cell = self.config.cell_empty_v + (self.config.cell_full_v - self.config.cell_empty_v) * self.soc
        return cell * self.config.cells

    def integrate(self, current: float, dt: float) -> None:
        if dt <= 0:
            return
        used = current * dt / 3600.0
        self.consumed_ah += used
        self.soc = clamp(self.soc - used / self.config.capacity_ah, 0.0, 1.0)

    def sample(self) -> None:
        now = self.truth.now()
        current = self.config.idle_current_a + self.truth.electrical_load()
        if self._last_time is not None:
            self.integrate(current, now - self._last_time)
        self._last_time = now

    def read(self) -> BatteryReading:
        self.require_ready()
        self._check_dead()
        self.read_count += 1
        self.sample()
        current = self.config.idle_current_a + self.truth.electrical_load()
        voltage = self.open_circuit_voltage() - current * self.config.internal_resistance_ohm
        voltage -= self._fault_mag("bias")
        return BatteryReading(self.truth.now(), voltage, current, self.soc)


class MockLeakSensor(_SimDevice, LeakSensor):
    """Set of conductive probes in the hull; trips when the world reports flooding."""

    def __init__(self, name: str, truth: TruthProvider, probes: int = 2, faults: FaultInjector | None = None) -> None:
        super().__init__(name)
        self._init_sim(truth, None, faults)
        self.probes = probes

    def read(self) -> LeakReading:
        self.require_ready()
        self._check_dead()
        self.read_count += 1
        leaking = self.truth.flooded() or self._fault("flood")
        probes = tuple(range(self.probes)) if leaking else ()
        return LeakReading(self.truth.now(), leaking, probes)


class MockSonar(_SimDevice, Sonar):
    """Downward-looking single beam echosounder (Ping-style altimeter)."""

    def __init__(self, name: str, truth: TruthProvider, noise: SensorNoiseConfig, rng: np.random.Generator | None = None, faults: FaultInjector | None = None) -> None:
        super().__init__(name)
        self._init_sim(truth, rng, faults)
        self.noise = noise

    def read(self) -> SonarReading:
        self.require_ready()
        self._check_dead()
        self.read_count += 1
        now = self.truth.now()
        altitude = self.truth.true_altitude()
        if altitude is None or altitude > self.noise.sonar_max_range_m or self._fault("dropout"):
            return SonarReading(now, None, 0.0)
        if self.noise.sonar_dropout_prob > 0 and self.rng.random() < self.noise.sonar_dropout_prob:
            return SonarReading(now, None, 0.0)
        pose = self.truth.true_pose()
        tilt = math.cos(pose.roll) * math.cos(pose.pitch)
        slant = altitude / max(tilt, 0.2)
        measured = max(0.0, slant + self.rng.normal(0.0, self.noise.sonar_std))
        confidence = clamp(1.0 - measured / self.noise.sonar_max_range_m, 0.0, 1.0)
        return SonarReading(now, measured, confidence)
