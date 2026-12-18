"""Abstract device interfaces shared by real and simulated hardware."""

from __future__ import annotations

import abc
import enum

from pi_auv.types import BatteryReading, DepthReading, ImuReading, LeakReading, SonarReading


class DeviceError(RuntimeError):
    """Raised when a device cannot complete a request."""


class DeviceState(enum.Enum):
    UNINITIALIZED = "uninitialized"
    READY = "ready"
    FAULT = "fault"
    CLOSED = "closed"


class Device(abc.ABC):
    """Base class handling the device lifecycle."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.state = DeviceState.UNINITIALIZED
        self.fault_reason: str | None = None
        self.read_count = 0
        self.error_count = 0

    def open(self) -> None:
        if self.state is DeviceState.CLOSED:
            raise DeviceError(f"{self.name}: cannot reopen a closed device")
        self._open()
        self.state = DeviceState.READY
        self.fault_reason = None

    def close(self) -> None:
        if self.state is not DeviceState.CLOSED:
            self._close()
        self.state = DeviceState.CLOSED

    def mark_fault(self, reason: str) -> None:
        self.state = DeviceState.FAULT
        self.fault_reason = reason
        self.error_count += 1

    def require_ready(self) -> None:
        if self.state is not DeviceState.READY:
            raise DeviceError(f"{self.name}: device not ready ({self.state.value})")

    @property
    def healthy(self) -> bool:
        return self.state is DeviceState.READY

    def _open(self) -> None:
        """Hook for subclasses to initialize hardware."""

    def _close(self) -> None:
        """Hook for subclasses to release hardware."""

    def __enter__(self) -> "Device":
        self.open()
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class Thruster(Device):
    """A single bidirectional thruster driven by a normalized command in [-1, 1]."""

    @abc.abstractmethod
    def set_command(self, command: float) -> None: ...

    @property
    @abc.abstractmethod
    def command(self) -> float: ...

    def stop(self) -> None:
        self.set_command(0.0)


class Imu(Device):
    @abc.abstractmethod
    def read(self) -> ImuReading: ...

    def calibrate(self, samples: int = 100) -> None:
        """Optional calibration hook."""


class DepthSensor(Device):
    @abc.abstractmethod
    def read(self) -> DepthReading: ...

    def zero(self) -> None:
        """Optional: capture current pressure as surface reference."""


class BatteryMonitor(Device):
    @abc.abstractmethod
    def read(self) -> BatteryReading: ...


class LeakSensor(Device):
    @abc.abstractmethod
    def read(self) -> LeakReading: ...


class Sonar(Device):
    """Single-beam altimeter / range finder."""

    @abc.abstractmethod
    def read(self) -> SonarReading: ...
