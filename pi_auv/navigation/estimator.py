"""Navigation estimators producing :class:`NavState` from sensor snapshots."""

from __future__ import annotations

import abc
import math

from pi_auv.config import HullConfig
from pi_auv.navigation.filters import AlphaBetaFilter, AttitudeFilter, SurgeModel
from pi_auv.types import NavState, Pose, SensorSnapshot, Twist, Wrench


class Estimator(abc.ABC):
    """Interface for state estimators.

    ``update`` receives the latest sensors and the wrench the controller
    requested on the previous tick (useful for model-based prediction).
    """

    @abc.abstractmethod
    def update(self, sensors: SensorSnapshot, applied: Wrench, dt: float) -> NavState: ...

    @abc.abstractmethod
    def reset(self, pose: Pose | None = None) -> None: ...

    def correct_position(self, x: float, y: float) -> None:
        """Absolute position fix (e.g. GPS at surface, acoustic beacon)."""
        raise NotImplementedError


class DeadReckoningEstimator(Estimator):
    def __init__(self, hull: HullConfig, initial: Pose | None = None) -> None:
        self.attitude = AttitudeFilter()
        self.depth_filter = AlphaBetaFilter(alpha=0.4, beta=0.05)
        self.altitude_filter = AlphaBetaFilter(alpha=0.6, beta=0.02)
        mass = hull.mass_kg + hull.added_mass[0]
        self.surge = SurgeModel(mass, hull.linear_drag[0], hull.quadratic_drag[0])
        self.x = 0.0
        self.y = 0.0
        self.last_altitude: float | None = None
        self.last_time: float | None = None
        self.position_fixes = 0
        self.reset(initial)

    def reset(self, pose: Pose | None = None) -> None:
        pose = pose or Pose()
        self.x, self.y = pose.x, pose.y
        self.attitude = AttitudeFilter()
        self.depth_filter.reset()
        self.altitude_filter.reset()
        self.surge.reset()
        self.last_altitude = None

    def correct_position(self, x: float, y: float) -> None:
        self.x, self.y = x, y
        self.position_fixes += 1

    def update(self, sensors: SensorSnapshot, applied: Wrench, dt: float) -> NavState:
        roll = pitch = yaw = 0.0
        p = q = r = 0.0
        valid = True
        if sensors.imu is not None:
            roll, pitch, yaw = self.attitude.update(sensors.imu.accel, sensors.imu.gyro, sensors.imu.mag, dt)
            p, q, r = (float(v) for v in sensors.imu.gyro)
        else:
            roll, pitch, yaw = self.attitude.roll, self.attitude.pitch, self.attitude.yaw
            valid = False
        if sensors.depth is not None:
            depth = self.depth_filter.update(sensors.depth.depth_m, dt)
        else:
            depth = self.depth_filter.predict(dt)
            valid = False
        depth = 0.0 if depth is None else depth
        if sensors.sonar is not None and sensors.sonar.range_m is not None:
            vertical = sensors.sonar.range_m * math.cos(roll) * math.cos(pitch)
            self.last_altitude = self.altitude_filter.update(vertical, dt)
        speed = self.surge.update(applied.fx, dt)
        horizontal = speed * math.cos(pitch)
        self.x += horizontal * math.cos(yaw) * dt
        self.y += horizontal * math.sin(yaw) * dt
        pose = Pose(self.x, self.y, depth, roll, pitch, yaw)
        twist = Twist(u=speed, w=self.depth_filter.rate, p=p, q=q, r=r)
        return NavState(sensors.timestamp, pose, twist, depth, self.last_altitude, valid)


class TruthEstimator(Estimator):
    """Cheating estimator that reads ground truth; useful for controller tuning."""

    def __init__(self, world: object) -> None:
        self.world = world

    def reset(self, pose: Pose | None = None) -> None:
        return None

    def correct_position(self, x: float, y: float) -> None:
        return None

    def update(self, sensors: SensorSnapshot, applied: Wrench, dt: float) -> NavState:
        pose = self.world.true_pose()  # type: ignore[attr-defined]
        twist = self.world.true_twist()  # type: ignore[attr-defined]
        altitude = self.world.true_altitude()  # type: ignore[attr-defined]
        return NavState(sensors.timestamp, pose, twist, pose.z, altitude, True)
