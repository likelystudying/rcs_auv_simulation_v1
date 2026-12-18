import math

import numpy as np
import pytest

from pi_auv import mathutil as mu


def test_clamp_bounds():
    assert mu.clamp(5, 0, 1) == 1
    assert mu.clamp(-5, 0, 1) == 0
    assert mu.clamp(0.5, 0, 1) == 0.5


def test_clamp_rejects_inverted_bounds():
    with pytest.raises(ValueError):
        mu.clamp(0, 1, 0)


@pytest.mark.parametrize("angle,expected", [(0.0, 0.0), (math.pi * 3, -math.pi), (-math.pi / 2, -math.pi / 2), (2 * math.pi + 0.1, 0.1)])
def test_wrap_angle(angle, expected):
    assert mu.wrap_angle(angle) == pytest.approx(expected)


def test_wrap_degrees():
    assert mu.wrap_degrees(190) == pytest.approx(-170)
    assert mu.wrap_degrees(-190) == pytest.approx(170)


def test_heading_error_takes_short_way():
    assert mu.heading_error(math.radians(170), math.radians(-170)) == pytest.approx(math.radians(-20))


def test_deadband():
    assert mu.deadband(0.05, 0.1) == 0.0
    assert mu.deadband(0.5, 0.1) == pytest.approx(0.4)
    assert mu.deadband(-0.5, 0.1) == pytest.approx(-0.4)


def test_rate_limit_steps():
    assert mu.rate_limit(0.0, 10.0, 1.0, 0.5) == pytest.approx(0.5)
    assert mu.rate_limit(0.0, -10.0, 1.0, 0.5) == pytest.approx(-0.5)
    assert mu.rate_limit(0.0, 0.2, 1.0, 0.5) == pytest.approx(0.2)
    assert mu.rate_limit(3.0, 10.0, 1.0, 0.0) == 3.0


def test_rotation_matrix_is_orthonormal():
    r = mu.rotation_matrix(0.3, -0.2, 1.1)
    assert np.allclose(r @ r.T, np.eye(3))
    assert np.linalg.det(r) == pytest.approx(1.0)


def test_rotation_yaw_only():
    r = mu.rotation_matrix(0, 0, math.pi / 2)
    assert np.allclose(r @ np.array([1, 0, 0]), [0, 1, 0])


def test_quaternion_round_trip():
    angles = (0.2, -0.4, 2.5)
    q = mu.quat_from_euler(*angles)
    assert np.linalg.norm(q) == pytest.approx(1.0)
    assert mu.euler_from_quat(q) == pytest.approx(angles)


def test_quat_normalize_handles_zero():
    assert np.allclose(mu.quat_normalize(np.zeros(4)), [1, 0, 0, 0])
    assert np.linalg.norm(mu.quat_normalize(np.array([2.0, 0, 0, 0]))) == pytest.approx(1.0)


def test_euler_rate_matrix_identity_at_level():
    assert np.allclose(mu.euler_rate_matrix(0, 0), np.eye(3))


def test_mean_angle_across_wrap():
    assert abs(mu.wrap_angle(mu.mean_angle([math.pi - 0.1, -math.pi + 0.1]) - math.pi)) < 1e-9
    with pytest.raises(ValueError):
        mu.mean_angle([])


def test_distance_and_bearing():
    assert mu.distance_2d((0, 0), (3, 4)) == 5
    assert mu.bearing((0, 0), (0, 1)) == pytest.approx(math.pi / 2)


def test_low_pass_filter_converges():
    f = mu.LowPassFilter(0.5)
    assert f.update(10) == 10
    assert f.update(0) == 5
    f.reset()
    assert f.value is None
    with pytest.raises(ValueError):
        mu.LowPassFilter(0)


def test_moving_average_window():
    m = mu.MovingAverage(3)
    assert m.value == 0.0
    for v in (1, 2, 3, 4):
        m.update(v)
    assert m.value == pytest.approx(3)
    assert len(m) == 3
    with pytest.raises(ValueError):
        mu.MovingAverage(0)
