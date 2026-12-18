"""Stub drivers for real hardware on a Raspberry Pi."""

from __future__ import annotations

from pathlib import Path

from pi_auv.hal.interfaces import DepthSensor, DeviceError, Imu, LeakSensor, Sonar, Thruster
from pi_auv.types import DepthReading, ImuReading, LeakReading, SonarReading


def is_raspberry_pi(model_path: str = "/proc/device-tree/model") -> bool:
    try:
        return "raspberry pi" in Path(model_path).read_text(errors="ignore").lower()
    except OSError:
        return False


class _NotWired:
    name: str
    driver_hint = ""

    def _open(self) -> None:
        raise DeviceError(f"{self.name}: real driver not implemented ({self.driver_hint})")


class Pca9685Thruster(_NotWired, Thruster):
    driver_hint = "PCA9685 PWM over I2C, e.g. adafruit-circuitpython-pca9685"

    def __init__(self, name: str, channel: int, i2c_address: int = 0x40) -> None:
        super().__init__(name)
        self.channel = channel
        self.i2c_address = i2c_address
        self._command = 0.0

    def set_command(self, command: float) -> None:
        self.require_ready()

    @property
    def command(self) -> float:
        return self._command


class Bno055Imu(_NotWired, Imu):
    driver_hint = "BNO055 over I2C"

    def read(self) -> ImuReading:
        self.require_ready()
        raise DeviceError("unreachable")


class Bar30DepthSensor(_NotWired, DepthSensor):
    driver_hint = "MS5837 (Bar30) over I2C"

    def read(self) -> DepthReading:
        self.require_ready()
        raise DeviceError("unreachable")


class GpioLeakSensor(_NotWired, LeakSensor):
    driver_hint = "GPIO input, e.g. gpiozero"

    def read(self) -> LeakReading:
        self.require_ready()
        raise DeviceError("unreachable")


class PingAltimeter(_NotWired, Sonar):
    driver_hint = "Ping sonar over UART, e.g. bluerobotics-ping"

    def read(self) -> SonarReading:
        self.require_ready()
        raise DeviceError("unreachable")
