import math

import numpy as np
import pytest

from pi_auv.config import ControlConfig, ThrusterConfig, VehicleConfig
from pi_auv.control.allocator import ThrustAllocator
from pi_auv.control.autopilot import Autopilot
from pi_auv.control.pid import PID, PIDGains
from pi_auv.types import Setpoint, Wrench
from tests.conftest import make_nav


def test_pid_proportional_only():
    pid = PID(PIDGains(kp=2.0))
    assert pid.update(1.0, 0.0, 0.1) == pytest.approx(2.0)


def test_pid_integral_accumulates():
    pid = PID(PIDGains(ki=1.0))
    for _ in range(10):
        out = pid.update(1.0, 0.0, 0.1)
    assert out == pytest.approx(1.0)


def test_pid_derivative_on_measurement():
    pid = PID(PIDGains(kd=1.0))
    pid.update(0.0, 0.0, 0.1)
    assert pid.update(0.0, 1.0, 0.1) == pytest.approx(-10.0)


def test_pid_uses_supplied_rate():
    pid = PID(PIDGains(kd=2.0))
    assert pid.update(0.0, 0.0, 0.1, measurement_rate=0.5) == pytest.approx(-1.0)


def test_pid_output_limit_and_antiwindup():
    pid = PID(PIDGains(kp=1.0, ki=1.0), output_limit=1.0)
    for _ in range(100):
        pid.update(10.0, 0.0, 0.1)
    assert pid.last_output == 1.0
    assert pid.integral < 1.0
    assert pid.update(-10.0, 0.0, 0.1) == -1.0


def test_pid_integral_limit():
    pid = PID(PIDGains(ki=1.0), integral_limit=0.5)
    for _ in range(100):
        pid.update(1.0, 0.0, 0.1)
    assert pid.integral == pytest.approx(0.5)


def test_pid_angular_wraps_error():
    pid = PID(PIDGains(kp=1.0), angular=True)
    out = pid.update(math.radians(179), math.radians(-179), 0.1)
    assert out == pytest.approx(math.radians(-2))


def test_pid_reset_and_zero_dt():
    pid = PID(PIDGains(kp=1.0, ki=1.0))
    pid.update(1.0, 0.0, 0.1)
    assert pid.update(5.0, 0.0, 0.0) == pid.last_output
    pid.reset()
    assert pid.integral == 0.0 and pid.last_output == 0.0


def test_pid_invalid_parameters():
    with pytest.raises(ValueError):
        PID(PIDGains(), output_limit=0)
    with pytest.raises(ValueError):
        PID(PIDGains(), derivative_alpha=0)


def test_gains_scaled():
    assert PIDGains(1, 2, 3).scaled(2) == PIDGains(2, 4, 6)


def test_allocator_surge_split_evenly():
    alloc = ThrustAllocator(VehicleConfig().thrusters)
    cmds = alloc.allocate(Wrench(fx=20.0))
    assert cmds[0] == pytest.approx(cmds[1])
    assert cmds[2] == pytest.approx(0.0, abs=1e-9)
    assert alloc.achieved(cmds)[0] == pytest.approx(20.0)


def test_allocator_yaw_uses_differential():
    alloc = ThrustAllocator(VehicleConfig().thrusters)
    forces = alloc.forces(Wrench(tz=1.0))
    assert forces[0] == pytest.approx(-forces[1])
    assert alloc.achieved(alloc.allocate(Wrench(tz=1.0)))[5] == pytest.approx(1.0)


def test_allocator_heave_and_pitch():
    alloc = ThrustAllocator(VehicleConfig().thrusters)
    achieved = alloc.achieved(alloc.allocate(Wrench(fz=10.0, ty=0.5)))
    assert achieved[2] == pytest.approx(10.0)
    assert achieved[4] == pytest.approx(0.5)


def test_allocator_saturation_preserves_direction():
    alloc = ThrustAllocator(VehicleConfig().thrusters)
    cmds = alloc.allocate(Wrench(fx=1000.0, tz=50.0))
    assert max(abs(c) for c in cmds) == pytest.approx(1.0)
    achieved = alloc.achieved(cmds)
    assert achieved[5] / achieved[0] == pytest.approx(0.05, rel=1e-3)


def test_allocator_force_to_command():
    t = ThrusterConfig("t", 0, (0, 0, 0), (1, 0, 0), max_thrust_n=40.0, min_thrust_n=-20.0)
    assert ThrustAllocator.force_to_command(10.0, t) == pytest.approx(0.5)
    assert ThrustAllocator.force_to_command(-5.0, t) == pytest.approx(-0.5)
    assert ThrustAllocator.force_to_command(0.0, t) == 0.0


def test_allocator_validation():
    with pytest.raises(ValueError):
        ThrustAllocator([])
    with pytest.raises(ValueError):
        ThrustAllocator(VehicleConfig().thrusters, weights=[1, 1])


def test_allocator_weights_shift_effort():
    thrusters = [
        ThrusterConfig("a", 0, (0.0, 0.0, 0.0), (0, 0, 1)),
        ThrusterConfig("b", 1, (0.0, 0.0, 0.0), (0, 0, 1)),
    ]
    weighted = ThrustAllocator(thrusters, weights=[1, 10]).forces(np.array([0, 0, 10.0, 0, 0, 0]))
    assert weighted.sum() == pytest.approx(10.0)
    assert weighted[0] > weighted[1]


def test_autopilot_depth_pushes_down_when_shallow():
    ap = Autopilot(ControlConfig())
    wrench = ap.compute(Setpoint(depth=5.0), make_nav(depth=1.0), 0.05)
    assert wrench.fz > 0
    assert ap.status.depth_error == pytest.approx(4.0)


def test_autopilot_no_depth_setpoint_means_no_heave():
    ap = Autopilot(ControlConfig())
    assert ap.compute(Setpoint(), make_nav(depth=3.0), 0.05).fz == 0.0


def test_autopilot_heading_turns_toward_target():
    ap = Autopilot(ControlConfig())
    assert ap.compute(Setpoint(heading=1.0), make_nav(yaw=0.0), 0.05).tz > 0
    ap.reset()
    assert ap.compute(Setpoint(heading=-1.0), make_nav(yaw=0.0), 0.05).tz < 0


def test_autopilot_yaw_rate_mode():
    ap = Autopilot(ControlConfig())
    assert ap.compute(Setpoint(yaw_rate=0.2), make_nav(), 0.05).tz > 0


def test_autopilot_surge_ramps():
    ap = Autopilot(ControlConfig())
    first = ap.compute(Setpoint(surge=1.0), make_nav(), 0.05).fx
    for _ in range(40):
        last = ap.compute(Setpoint(surge=1.0), make_nav(), 0.05).fx
    assert 0 < first < last


def test_autopilot_clamps_surge_and_depth():
    cfg = ControlConfig(max_surge_mps=0.5)
    ap = Autopilot(cfg)
    ap.max_surge_accel = 100.0
    ap.compute(Setpoint(surge=10.0, depth=1000.0), make_nav(), 0.05)
    assert ap.status.surge_error == pytest.approx(0.5)
    assert ap.status.depth_error == pytest.approx(ap.safety.max_depth_m)


def test_autopilot_levels_pitch():
    ap = Autopilot(ControlConfig())
    assert ap.compute(Setpoint(), make_nav(pitch=0.3), 0.05).ty < 0
