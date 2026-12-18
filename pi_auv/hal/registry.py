"""Registry that owns device instances and opens/closes them together."""

from __future__ import annotations

from typing import Iterator, TypeVar

from pi_auv.hal.interfaces import (
    BatteryMonitor,
    DepthSensor,
    Device,
    DeviceError,
    Imu,
    LeakSensor,
    Sonar,
    Thruster,
)

T = TypeVar("T", bound=Device)


class DeviceRegistry:
    def __init__(self) -> None:
        self._devices: dict[str, Device] = {}

    def add(self, device: Device) -> Device:
        if device.name in self._devices:
            raise DeviceError(f"duplicate device name: {device.name}")
        self._devices[device.name] = device
        return device

    def get(self, name: str) -> Device:
        try:
            return self._devices[name]
        except KeyError as exc:
            raise DeviceError(f"unknown device: {name}") from exc

    def of_type(self, kind: type[T]) -> list[T]:
        return [d for d in self._devices.values() if isinstance(d, kind)]

    def first(self, kind: type[T]) -> T | None:
        found = self.of_type(kind)
        return found[0] if found else None

    @property
    def thrusters(self) -> list[Thruster]:
        return self.of_type(Thruster)

    @property
    def imu(self) -> Imu | None:
        return self.first(Imu)

    @property
    def depth(self) -> DepthSensor | None:
        return self.first(DepthSensor)

    @property
    def battery(self) -> BatteryMonitor | None:
        return self.first(BatteryMonitor)

    @property
    def leak(self) -> LeakSensor | None:
        return self.first(LeakSensor)

    @property
    def sonar(self) -> Sonar | None:
        return self.first(Sonar)

    def open_all(self) -> list[str]:
        failed: list[str] = []
        for device in self._devices.values():
            try:
                device.open()
            except DeviceError as exc:
                device.mark_fault(str(exc))
                failed.append(device.name)
        return failed

    def close_all(self) -> None:
        for device in self._devices.values():
            if isinstance(device, Thruster) and device.healthy:
                device.stop()
            device.close()

    def stop_thrusters(self) -> None:
        for thruster in self.thrusters:
            try:
                thruster.stop()
            except DeviceError:
                continue

    def health(self) -> dict[str, str]:
        return {name: d.state.value for name, d in self._devices.items()}

    def __iter__(self) -> Iterator[Device]:
        return iter(self._devices.values())

    def __len__(self) -> int:
        return len(self._devices)

    def __contains__(self, name: object) -> bool:
        return name in self._devices
