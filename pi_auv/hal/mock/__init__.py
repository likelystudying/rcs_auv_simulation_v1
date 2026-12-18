"""Simulated hardware backed by the physics world."""

from pi_auv.hal.mock.bus import MockI2CBus, MockPwmController
from pi_auv.hal.mock.devices import (
    MockBatteryMonitor,
    MockDepthSensor,
    MockImu,
    MockLeakSensor,
    MockSonar,
    MockThruster,
)
from pi_auv.hal.mock.faults import FaultInjector
from pi_auv.hal.mock.truth import TruthProvider

__all__ = [
    "FaultInjector",
    "MockBatteryMonitor",
    "MockDepthSensor",
    "MockI2CBus",
    "MockImu",
    "MockLeakSensor",
    "MockPwmController",
    "MockSonar",
    "MockThruster",
    "TruthProvider",
]
