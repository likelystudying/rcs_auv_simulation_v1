from __future__ import annotations

import pytest

from pi_auv.config import VehicleConfig
from pi_auv.runtime.simulation import Simulation
from pi_auv.sim.world import World
from pi_auv.types import NavState, Pose, SensorSnapshot, Twist


@pytest.fixture
def config() -> VehicleConfig:
    return VehicleConfig()


@pytest.fixture
def world(config: VehicleConfig) -> World:
    w = World(config)
    for thruster in w.thrusters:
        thruster.open()
    return w


@pytest.fixture
def sim(config: VehicleConfig) -> Simulation:
    simulation = Simulation(config=config)
    simulation.boot()
    return simulation


def make_nav(x: float = 0.0, y: float = 0.0, depth: float = 0.0, yaw: float = 0.0, u: float = 0.0, altitude: float | None = None, t: float = 0.0, roll: float = 0.0, pitch: float = 0.0) -> NavState:
    return NavState(t, Pose(x, y, depth, roll, pitch, yaw), Twist(u=u), depth, altitude)


def make_snapshot(t: float = 0.0, **kwargs: object) -> SensorSnapshot:
    return SensorSnapshot(t, **kwargs)  # type: ignore[arg-type]
