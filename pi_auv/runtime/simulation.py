"""Simulation harness: wires the world, mock devices and vehicle software."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from pi_auv.autonomy.executive import MissionExecutive
from pi_auv.autonomy.interfaces import AutonomyPolicy, CompositePerception, PerceptionModule
from pi_auv.autonomy.mission import Mission
from pi_auv.autonomy.perception import DepthEnvelopePerception, SeafloorPerception
from pi_auv.config import VehicleConfig
from pi_auv.hal.mock.devices import MockBatteryMonitor, MockDepthSensor, MockImu, MockLeakSensor, MockSonar
from pi_auv.hal.mock.faults import FaultInjector
from pi_auv.hal.registry import DeviceRegistry
from pi_auv.navigation.estimator import Estimator, TruthEstimator
from pi_auv.runtime.vehicle import TickResult, Vehicle
from pi_auv.sim.environment import Bathymetry, Environment
from pi_auv.sim.world import World
from pi_auv.types import VehicleMode


@dataclass
class SimulationResult:
    duration: float
    final_mode: VehicleMode
    ticks: int
    summary: dict[str, float] = field(default_factory=dict)
    mission_complete: bool = False
    mission_failed: bool = False


def build_devices(world: World, config: VehicleConfig, faults: FaultInjector, rng: np.random.Generator, initial_soc: float = 1.0) -> DeviceRegistry:
    registry = DeviceRegistry()
    for thruster in world.thrusters:
        registry.add(thruster)
    registry.add(MockImu("imu", world, config.noise, rng, faults))
    registry.add(MockDepthSensor("depth", world, config.noise, config.environment.water_density, rng, faults))
    registry.add(MockBatteryMonitor("battery", world, config.battery, initial_soc, faults))
    registry.add(MockLeakSensor("leak", world, faults=faults))
    registry.add(MockSonar("altimeter", world, config.noise, rng, faults))
    return registry


def default_perception(config: VehicleConfig) -> PerceptionModule:
    return CompositePerception([SeafloorPerception(hazard_altitude_m=config.safety.min_altitude_m), DepthEnvelopePerception(config.safety.max_depth_m)])


class Simulation:
    def __init__(
        self,
        config: VehicleConfig | None = None,
        mission: Mission | None = None,
        policy: AutonomyPolicy | None = None,
        perception: PerceptionModule | None = None,
        estimator_factory: Callable[[World, VehicleConfig], Estimator] | None = None,
        bathymetry: Bathymetry | None = None,
        initial_soc: float = 1.0,
    ) -> None:
        self.config = config or VehicleConfig()
        self.environment = Environment(self.config.environment, bathymetry)
        self.world = World(self.config, self.environment)
        self.faults = FaultInjector()
        self.rng = np.random.default_rng(self.config.environment.seed)
        self.devices = build_devices(self.world, self.config, self.faults, self.rng, initial_soc)
        if policy is None and mission is not None:
            policy = MissionExecutive(mission)
        estimator = estimator_factory(self.world, self.config) if estimator_factory else None
        self.vehicle = Vehicle(self.config, self.devices, self.world.now, estimator, perception or default_perception(self.config), policy)
        self.vehicle.truth_hook = self.world.true_pose
        self.control_period = 1.0 / self.config.control.rate_hz
        self.ticks = 0
        self._next_control = 0.0
        self.tick_callbacks: list[Callable[[TickResult], None]] = []

    @classmethod
    def with_truth_navigation(cls, **kwargs: object) -> "Simulation":
        return cls(estimator_factory=lambda world, cfg: TruthEstimator(world), **kwargs)  # type: ignore[arg-type]

    def boot(self) -> list[str]:
        return self.vehicle.boot()

    def step(self) -> TickResult | None:
        result = None
        if self.world.time + 1e-9 >= self._next_control:
            result = self.vehicle.tick(self.control_period)
            self.ticks += 1
            self._next_control += self.control_period
            for callback in self.tick_callbacks:
                callback(result)
        self.world.step(self.config.sim_dt)
        return result

    def run(self, duration: float, until: Callable[["Simulation"], bool] | None = None) -> SimulationResult:
        start = self.world.time
        steps = int(round(duration / self.config.sim_dt))
        for _ in range(steps):
            self.step()
            if until is not None and until(self):
                break
        status = self.vehicle.policy.status() if self.vehicle.policy else None
        return SimulationResult(
            self.world.time - start,
            self.vehicle.mode,
            self.ticks,
            self.vehicle.telemetry.summary(),
            bool(status and status.complete),
            bool(status and status.failed),
        )

    def run_mission(self, timeout: float = 600.0) -> SimulationResult:
        if self.vehicle.mode is VehicleMode.BOOT:
            self.boot()
        if not self.vehicle.arm():
            raise RuntimeError("vehicle refused to arm")
        if not self.vehicle.start_mission():
            raise RuntimeError("vehicle refused to start mission")

        def finished(sim: "Simulation") -> bool:
            mode = sim.vehicle.mode
            return mode in (VehicleMode.ARMED, VehicleMode.IDLE, VehicleMode.ABORT) and sim.vehicle.mission_start is not None

        return self.run(timeout, until=finished)
