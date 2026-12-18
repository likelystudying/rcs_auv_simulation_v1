"""Hardware abstraction layer.

Every device the vehicle talks to is described by an abstract interface in
``pi_auv.hal.interfaces``. The simulator provides mock implementations in
``pi_auv.hal.mock``. Real Raspberry Pi drivers should implement the same
interfaces and be registered with :class:`pi_auv.hal.registry.DeviceRegistry`.
"""

from pi_auv.hal.interfaces import (
    BatteryMonitor,
    DepthSensor,
    Device,
    DeviceError,
    DeviceState,
    Imu,
    LeakSensor,
    Sonar,
    Thruster,
)
from pi_auv.hal.registry import DeviceRegistry

__all__ = [
    "BatteryMonitor",
    "Device",
    "DeviceError",
    "DeviceRegistry",
    "DeviceState",
    "DepthSensor",
    "Imu",
    "LeakSensor",
    "Sonar",
    "Thruster",
]
