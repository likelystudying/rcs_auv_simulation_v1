"""Mock Raspberry Pi buses: I2C register map and a PCA9685-style PWM driver."""

from __future__ import annotations

from collections import defaultdict
from typing import Callable

from pi_auv.hal.interfaces import DeviceError
from pi_auv.mathutil import clamp


class MockI2CBus:
    """Emulates an I2C bus with per-address register maps.

    Register handlers can be attached so reads return live simulated values.
    """

    def __init__(self, bus_id: int = 1) -> None:
        self.bus_id = bus_id
        self._registers: dict[int, dict[int, int]] = defaultdict(dict)
        self._read_hooks: dict[tuple[int, int], Callable[[], int]] = {}
        self._present: set[int] = set()
        self.transactions = 0

    def attach(self, address: int) -> None:
        if not 0x03 <= address <= 0x77:
            raise DeviceError(f"invalid 7-bit I2C address 0x{address:02x}")
        self._present.add(address)

    def detach(self, address: int) -> None:
        self._present.discard(address)

    def scan(self) -> list[int]:
        return sorted(self._present)

    def on_read(self, address: int, register: int, hook: Callable[[], int]) -> None:
        self._read_hooks[(address, register)] = hook

    def _check(self, address: int) -> None:
        self.transactions += 1
        if address not in self._present:
            raise DeviceError(f"I2C NACK at 0x{address:02x}")

    def write_byte(self, address: int, register: int, value: int) -> None:
        self._check(address)
        if not 0 <= value <= 0xFF:
            raise DeviceError("byte value out of range")
        self._registers[address][register] = value

    def read_byte(self, address: int, register: int) -> int:
        self._check(address)
        hook = self._read_hooks.get((address, register))
        if hook is not None:
            return hook() & 0xFF
        return self._registers[address].get(register, 0)

    def read_block(self, address: int, register: int, length: int) -> list[int]:
        return [self.read_byte(address, register + i) for i in range(length)]

    def write_block(self, address: int, register: int, data: list[int]) -> None:
        for i, value in enumerate(data):
            self.write_byte(address, register + i, value)


class MockPwmController:
    """PCA9685-like 16 channel PWM generator used for ESCs."""

    CHANNELS = 16

    def __init__(self, frequency_hz: float = 50.0) -> None:
        self.frequency_hz = frequency_hz
        self._pulse_us = [0.0] * self.CHANNELS
        self.enabled = False

    def enable(self) -> None:
        self.enabled = True

    def disable(self) -> None:
        self.enabled = False
        self._pulse_us = [0.0] * self.CHANNELS

    def set_pulse_us(self, channel: int, pulse_us: float) -> None:
        if not 0 <= channel < self.CHANNELS:
            raise DeviceError(f"PWM channel {channel} out of range")
        if not self.enabled:
            raise DeviceError("PWM controller disabled")
        period_us = 1e6 / self.frequency_hz
        self._pulse_us[channel] = clamp(pulse_us, 0.0, period_us)

    def pulse_us(self, channel: int) -> float:
        return self._pulse_us[channel]

    def duty_cycle(self, channel: int) -> float:
        return self._pulse_us[channel] * self.frequency_hz / 1e6


class EscProfile:
    """Maps normalized command to ESC pulse width (bidirectional ESC)."""

    def __init__(self, neutral_us: float = 1500.0, span_us: float = 400.0, deadband_us: float = 25.0) -> None:
        self.neutral_us = neutral_us
        self.span_us = span_us
        self.deadband_us = deadband_us

    def to_pulse(self, command: float) -> float:
        command = clamp(command, -1.0, 1.0)
        if command == 0.0:
            return self.neutral_us
        sign = 1.0 if command > 0 else -1.0
        usable = self.span_us - self.deadband_us
        return self.neutral_us + sign * (self.deadband_us + abs(command) * usable)

    def to_command(self, pulse_us: float) -> float:
        offset = pulse_us - self.neutral_us
        if abs(offset) <= self.deadband_us:
            return 0.0
        sign = 1.0 if offset > 0 else -1.0
        usable = self.span_us - self.deadband_us
        return clamp(sign * (abs(offset) - self.deadband_us) / usable, -1.0, 1.0)
