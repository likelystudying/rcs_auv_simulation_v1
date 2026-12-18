import math

import numpy as np
import pytest

from pi_auv.config import HullConfig, SensorNoiseConfig
from pi_auv.hal.mock.devices import EARTH_FIELD_NED
from pi_auv.mathutil import GRAVITY, rotation_matrix
from pi_auv.navigation.estimator import DeadReckoningEstimator, TruthEstimator
from pi_auv.navigation.filters import AlphaBetaFilter, AttitudeFilter, SurgeModel, heading_from_mag, tilt_from_accel
from pi_auv.types import DepthReading, ImuReading, Pose, SensorSnapshot, SonarReading, Wrench


def imu_for(roll, pitch, yaw, gyro=(0.0, 0.0, 0.0), t=0.0):
    rot = rotation_matrix(roll, pitch, yaw)
    accel = rot.T @ np.array([0.0, 0.0, -GRAVITY])
    mag = rot.T @ EARTH_FIELD_NED
    return ImuReading(t, accel, np.array(gyro), mag)


@pytest.mark.parametrize("roll,pitch", [(0.0, 0.0), (0.3, 0.0), (0.0, -0.4), (0.2, 0.25)])
def test_tilt_from_accel(roll, pitch):
    reading = imu_for(roll, pitch, 1.0)
    assert tilt_from_accel(reading.accel) == pytest.approx((roll, pitch), abs=1e-9)


@pytest.mark.parametrize("yaw", [0.0, 1.0, -2.0, 3.0])
@pytest.mark.parametrize("roll,pitch", [(0.0, 0.0), (0.2, -0.3)])
def test_heading_from_mag_tilt_compensated(yaw, roll, pitch):
    reading = imu_for(roll, pitch, yaw)
    assert heading_from_mag(reading.mag, roll, pitch) == pytest.approx(yaw, abs=1e-9)


def test_attitude_filter_initializes_from_sensors():
    f = AttitudeFilter()
    r = imu_for(0.1, -0.2, 0.7)
    assert f.update(r.accel, r.gyro, r.mag, 0.05) == pytest.approx((0.1, -0.2, 0.7), abs=1e-9)
    assert f.initialized


def test_attitude_filter_integrates_gyro():
    f = AttitudeFilter(tilt_gain=0.0, heading_gain=0.0)
    r = imu_for(0, 0, 0)
    f.initialize(r.accel, r.mag)
    for _ in range(100):
        f.update(r.accel, np.array([0.0, 0.0, 0.1]), r.mag, 0.1)
    assert f.yaw == pytest.approx(1.0, abs=1e-6)


def test_attitude_filter_corrects_drift():
    f = AttitudeFilter(heading_gain=0.1)
    r = imu_for(0, 0, 0.5)
    f.initialize(r.accel, r.mag)
    f.yaw = 0.0
    for _ in range(200):
        f.update(r.accel, np.zeros(3), r.mag, 0.05)
    assert f.yaw == pytest.approx(0.5, abs=1e-3)


def test_attitude_filter_ignores_accel_under_dynamics():
    f = AttitudeFilter(tilt_gain=1.0)
    r = imu_for(0, 0, 0)
    f.initialize(r.accel, r.mag)
    f.update(r.accel * 2.0 + np.array([5.0, 0, 0]), np.zeros(3), r.mag, 0.05)
    assert f.pitch == pytest.approx(0.0)


def test_alpha_beta_tracks_ramp():
    f = AlphaBetaFilter(0.5, 0.1)
    assert f.predict(0.1) is None
    for i in range(200):
        f.update(0.5 * i * 0.1, 0.1)
    assert f.rate == pytest.approx(0.5, rel=1e-2)
    before = f.value
    f.predict(1.0)
    assert f.value == pytest.approx(before + f.rate)
    f.reset()
    assert f.value is None


def test_alpha_beta_validation():
    with pytest.raises(ValueError):
        AlphaBetaFilter(alpha=0)


def test_surge_model_terminal_speed():
    model = SurgeModel(mass=13.0, linear_drag=4.0, quadratic_drag=8.0)
    for _ in range(5000):
        model.update(20.0, 0.01)
    assert 4.0 * model.speed + 8.0 * model.speed**2 == pytest.approx(20.0, rel=1e-3)
    model.reset()
    assert model.speed == 0


def snapshot(t, roll=0.0, pitch=0.0, yaw=0.0, depth=None, sonar=None):
    return SensorSnapshot(
        t,
        imu=imu_for(roll, pitch, yaw, t=t),
        depth=None if depth is None else DepthReading(t, 0.0, depth),
        sonar=None if sonar is None else SonarReading(t, sonar, 0.9),
    )


def test_dead_reckoning_moves_along_heading():
    est = DeadReckoningEstimator(HullConfig())
    for i in range(400):
        nav = est.update(snapshot(i * 0.05, yaw=math.pi / 2, depth=2.0), Wrench(fx=20.0), 0.05)
    assert nav.pose.y > 5.0
    assert abs(nav.pose.x) < 0.1
    assert nav.depth == pytest.approx(2.0, abs=1e-3)
    assert nav.valid


def test_dead_reckoning_flags_missing_sensors():
    est = DeadReckoningEstimator(HullConfig())
    nav = est.update(SensorSnapshot(0.0), Wrench(), 0.05)
    assert not nav.valid
    assert nav.depth == 0.0


def test_dead_reckoning_altitude_from_sonar():
    est = DeadReckoningEstimator(HullConfig())
    nav = est.update(snapshot(0.0, depth=5.0, sonar=10.0), Wrench(), 0.05)
    assert nav.altitude == pytest.approx(10.0)


def test_dead_reckoning_position_fix_and_reset():
    est = DeadReckoningEstimator(HullConfig())
    est.correct_position(10.0, -4.0)
    assert (est.x, est.y) == (10.0, -4.0)
    assert est.position_fixes == 1
    est.reset(Pose(1.0, 2.0))
    assert (est.x, est.y) == (1.0, 2.0)


def test_truth_estimator(world):
    world.state.eta[:3] = [1.0, 2.0, 3.0]
    nav = TruthEstimator(world).update(SensorSnapshot(0.0), Wrench(), 0.05)
    assert (nav.pose.x, nav.pose.y, nav.depth) == (1.0, 2.0, 3.0)


def test_estimator_against_simulated_imu(world):
    from pi_auv.hal.mock.devices import MockImu

    imu = MockImu("imu", world, SensorNoiseConfig(), np.random.default_rng(1))
    imu.open()
    world.state.eta[5] = 1.2
    f = AttitudeFilter()
    for _ in range(50):
        r = imu.read()
        f.update(r.accel, r.gyro, r.mag, 0.05)
    assert f.yaw == pytest.approx(1.2, abs=0.05)
