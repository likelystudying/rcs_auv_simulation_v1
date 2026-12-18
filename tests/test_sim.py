import math

import numpy as np
import pytest

from pi_auv.config import EnvironmentConfig, HullConfig, ThrusterConfig, VehicleConfig
from pi_auv.mathutil import GRAVITY
from pi_auv.sim.dynamics import RigidBodyDynamics, VehicleState
from pi_auv.sim.environment import Bathymetry, CurrentModel, Environment
from pi_auv.sim.thrust import allocation_matrix, controllable_axes, thrust_to_wrench
from pi_auv.sim.world import World


def test_bathymetry_flat_and_sloped():
    flat = Bathymetry(base_depth=20)
    assert flat.depth_at(100, -50) == 20
    sloped = Bathymetry(base_depth=20, slope_x=0.1)
    assert sloped.depth_at(10, 0) == pytest.approx(21)
    assert Bathymetry(base_depth=5, slope_x=-1).depth_at(10, 0) == 0.0


def test_bathymetry_ridges_and_obstacles():
    b = Bathymetry(base_depth=20, ridge_amplitude=2, ridge_wavelength=40)
    assert b.depth_at(10, 0) == pytest.approx(18)
    b.add_obstacle(0, 0, 5, 10)
    assert b.depth_at(0, 0) == pytest.approx(20 - 10)
    with pytest.raises(ValueError):
        b.add_obstacle(0, 0, -1, 1)


def test_environment_pressure_and_temperature():
    env = Environment(EnvironmentConfig())
    assert env.pressure_at(0) == pytest.approx(101325)
    assert env.pressure_at(10) == pytest.approx(101325 + 1025 * GRAVITY * 10)
    assert env.pressure_at(-1) == pytest.approx(101325)
    assert env.temperature_at(5) == 12.0
    assert env.temperature_at(15) == pytest.approx(9.0)
    assert env.temperature_at(30) == pytest.approx(6.0)
    assert env.altitude(0, 0, 10) == pytest.approx(30)


def test_current_decays_with_depth():
    model = CurrentModel((1.0, 0.0, 0.0), decay_depth=10.0)
    assert model.at(0)[0] == pytest.approx(1.0)
    assert model.at(10)[0] == pytest.approx(math.exp(-1))


def test_current_gusts_are_bounded():
    model = CurrentModel((0.0, 0.0, 0.0), noise_std=0.1, rng=np.random.default_rng(3))
    for _ in range(2000):
        model.step(0.1)
    assert np.all(np.abs(model.at(0)) < 1.0)


def test_allocation_matrix_columns():
    thrusters = [ThrusterConfig("a", 0, (-0.3, 0.1, 0.0), (1.0, 0.0, 0.0)), ThrusterConfig("b", 1, (0.2, 0.0, 0.0), (0.0, 0.0, 2.0))]
    b = allocation_matrix(thrusters)
    assert b.shape == (6, 2)
    assert np.allclose(b[:, 0], [1, 0, 0, 0, 0, -0.1])
    assert np.allclose(b[:, 1], [0, 0, 1, 0, -0.2, 0])
    assert controllable_axes(b) == [0, 2, 4, 5]
    assert np.allclose(thrust_to_wrench(thrusters, [2.0, 0.0])[:3], [2, 0, 0])
    with pytest.raises(ValueError):
        thrust_to_wrench(thrusters, [1.0])


def test_allocation_rejects_zero_direction():
    with pytest.raises(ValueError):
        allocation_matrix([ThrusterConfig("z", 0, (0, 0, 0), (0, 0, 0))])


def test_submerged_fraction():
    dyn = RigidBodyDynamics(HullConfig(radius_m=0.1))
    assert dyn.submerged_fraction(1.0) == 1.0
    assert dyn.submerged_fraction(-1.0) == 0.0
    assert dyn.submerged_fraction(0.0) == pytest.approx(0.5)


def test_restoring_is_net_buoyant_when_submerged():
    hull = HullConfig()
    dyn = RigidBodyDynamics(hull)
    f = dyn.restoring(np.array([0, 0, 5.0, 0, 0, 0]))
    assert f[2] == pytest.approx(hull.mass_kg * GRAVITY - hull.buoyancy_n)
    assert f[2] < 0


def test_restoring_moment_rights_vehicle():
    dyn = RigidBodyDynamics(HullConfig())
    roll_moment = dyn.restoring(np.array([0, 0, 5.0, 0.3, 0, 0]))[3]
    pitch_moment = dyn.restoring(np.array([0, 0, 5.0, 0, 0.3, 0]))[4]
    assert roll_moment < 0
    assert pitch_moment < 0


def test_damping_opposes_motion():
    dyn = RigidBodyDynamics(HullConfig())
    nu = np.array([1.0, -0.5, 0.2, 0.1, -0.1, 0.3])
    assert np.all(np.sign(dyn.damping(nu)) == -np.sign(nu))


def test_fin_forces_stabilize_pitch():
    dyn = RigidBodyDynamics(HullConfig())
    fins = dyn.fin_forces(np.array([1.0, 0, 0.2, 0, 0, 0]))
    assert fins[2] < 0
    assert fins[4] < 0


def test_kinematics_moves_along_heading():
    dyn = RigidBodyDynamics(HullConfig())
    eta = np.array([0, 0, 0, 0, 0, math.pi / 2])
    d = dyn.kinematics(eta, np.array([1.0, 0, 0, 0, 0, 0]))
    assert d[:3] == pytest.approx([0, 1, 0], abs=1e-9)


def test_rk4_step_constant_thrust_accelerates():
    dyn = RigidBodyDynamics(HullConfig())
    state = VehicleState(eta=np.array([0, 0, 5.0, 0, 0, 0]))
    tau = np.array([20.0, 0, 0, 0, 0, 0])
    for _ in range(500):
        state = dyn.step(state, tau, np.zeros(3), 0.01)
    assert state.nu[0] > 0.5
    assert state.eta[0] > 1.0


def test_terminal_velocity_reached():
    dyn = RigidBodyDynamics(HullConfig())
    state = VehicleState(eta=np.array([0, 0, 5.0, 0, 0, 0]))
    tau = np.array([20.0, 0, 0, 0, 0, 0])
    for _ in range(4000):
        state = dyn.step(state, tau, np.zeros(3), 0.01)
    assert abs(state.nu_dot[0]) < 1e-3


def test_specific_force_at_rest():
    dyn = RigidBodyDynamics(HullConfig())
    state = VehicleState()
    assert dyn.specific_force(state) == pytest.approx([0, 0, -GRAVITY])


def test_state_copy_is_independent():
    s = VehicleState()
    c = s.copy()
    c.eta[0] = 5
    assert s.eta[0] == 0
    assert s.pose().x == 0
    assert c.twist().u == 0


def test_world_positive_buoyancy_floats_up(world):
    world.state.eta[2] = 5.0
    world.run(20.0)
    assert world.state.depth < 4.0
    assert world.state.nu[2] < 0


def test_world_forward_thrust_moves_vehicle(world):
    world.state.eta[2] = 3.0
    world.thrusters[0].set_command(0.8)
    world.thrusters[1].set_command(0.8)
    world.run(5.0)
    assert world.state.eta[0] > 2.0
    assert abs(world.state.eta[1]) < 0.5


def test_world_differential_thrust_turns(world):
    world.state.eta[2] = 3.0
    world.thrusters[0].set_command(0.6)
    world.thrusters[1].set_command(-0.6)
    world.run(2.0)
    assert world.state.eta[5] > 0.3


def test_world_seafloor_contact(world):
    world.state.eta[2] = world.config.environment.seafloor_depth_m - 0.05
    world.thrusters[2].set_command(1.0)
    world.thrusters[3].set_command(1.0)
    world.run(2.0)
    assert world.contacts
    assert world.state.depth <= world.config.environment.seafloor_depth_m + 1e-9


def test_world_truth_provider_interface(world):
    world.state.eta[2] = 4.0
    assert world.true_pressure() > 101325
    assert world.true_altitude() == pytest.approx(36.0)
    assert world.water_temperature() == 12.0
    assert world.electrical_load() == 0.0
    assert not world.flooded()


def test_world_altitude_none_at_surface(world):
    assert world.true_altitude() is None


def test_world_rejects_bad_dt(world):
    with pytest.raises(ValueError):
        world.step(0.0)


def test_world_current_drifts_vehicle():
    cfg = VehicleConfig()
    cfg.environment.current_ned = (0.0, 0.3, 0.0)
    w = World(cfg)
    w.state.eta[2] = 2.0
    w.run(20.0)
    assert w.state.eta[1] > 1.0


def test_world_external_wrench(world):
    world.state.eta[2] = 3.0
    world.external_wrench = np.array([0, 10.0, 0, 0, 0, 0])
    world.run(3.0)
    assert world.state.eta[1] > 0.5


def test_unpowered_thrusters_produce_no_thrust(config):
    w = World(config)
    w.state.eta[2] = 3.0
    w.run(1.0)
    assert abs(w.state.eta[0]) < 1e-6
