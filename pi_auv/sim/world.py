"""Simulated world: owns ground truth and steps physics.

``World`` implements :class:`pi_auv.hal.mock.truth.TruthProvider` so mock
sensors can sample it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pi_auv.config import VehicleConfig
from pi_auv.hal.mock.bus import MockPwmController
from pi_auv.hal.mock.devices import MockThruster
from pi_auv.sim.dynamics import RigidBodyDynamics, VehicleState
from pi_auv.sim.environment import Environment
from pi_auv.sim.thrust import allocation_matrix
from pi_auv.types import Pose, Twist


@dataclass
class ContactEvent:
    time: float
    kind: str
    position: tuple[float, float, float]


class World:
    def __init__(self, config: VehicleConfig, environment: Environment | None = None, initial: VehicleState | None = None) -> None:
        self.config = config
        self.environment = environment or Environment(config.environment)
        self.dynamics = RigidBodyDynamics(config.hull, self.environment.density)
        self.state = initial.copy() if initial else VehicleState()
        self.time = 0.0
        self.pwm = MockPwmController()
        self.thrusters = [MockThruster(t, self.pwm) for t in config.thrusters]
        self._alloc = allocation_matrix(config.thrusters)
        self._flooded = False
        self.flood_time: float | None = None
        self.contacts: list[ContactEvent] = []
        self.external_wrench = np.zeros(6)

    def now(self) -> float:
        return self.time

    def true_pose(self) -> Pose:
        return self.state.pose()

    def true_twist(self) -> Twist:
        return self.state.twist()

    def true_specific_force(self) -> np.ndarray:
        return self.dynamics.specific_force(self.state)

    def true_pressure(self) -> float:
        return self.environment.pressure_at(self.state.depth)

    def true_altitude(self) -> float | None:
        eta = self.state.eta
        alt = self.environment.altitude(eta[0], eta[1], eta[2])
        return alt if self.state.depth > 0.05 else None

    def water_temperature(self) -> float:
        return self.environment.temperature_at(self.state.depth)

    def flooded(self) -> bool:
        return self._flooded

    def electrical_load(self) -> float:
        return sum(t.current_draw() for t in self.thrusters)

    def schedule_flood(self, at_time: float) -> None:
        self.flood_time = at_time

    def thruster_wrench(self) -> np.ndarray:
        forces = np.array([t.thrust_newtons() for t in self.thrusters])
        return self._alloc @ forces

    def step(self, dt: float) -> None:
        if dt <= 0:
            raise ValueError("dt must be positive")
        for thruster in self.thrusters:
            thruster.step(dt)
        self.environment.step(dt)
        tau = self.thruster_wrench() + self.external_wrench
        current = self.environment.water_velocity(self.state.depth)
        self.state = self.dynamics.step(self.state, tau, current, dt)
        self.time += dt
        self._handle_contacts()
        if self.flood_time is not None and self.time >= self.flood_time:
            self._flooded = True

    def _handle_contacts(self) -> None:
        eta, nu = self.state.eta, self.state.nu
        floor = self.environment.seafloor_depth(eta[0], eta[1])
        if eta[2] > floor:
            eta[2] = floor
            nu[2] = min(nu[2], 0.0)
            nu[0] *= 0.5
            self.contacts.append(ContactEvent(self.time, "seafloor", (eta[0], eta[1], eta[2])))
        ceiling = -self.config.hull.radius_m * 2
        if eta[2] < ceiling:
            eta[2] = ceiling
            nu[2] = max(nu[2], 0.0)

    def run(self, duration: float, dt: float | None = None) -> None:
        dt = dt or self.config.sim_dt
        steps = int(round(duration / dt))
        for _ in range(steps):
            self.step(dt)
