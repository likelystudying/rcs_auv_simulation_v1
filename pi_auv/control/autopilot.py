"""Cascaded autopilot: setpoint + navigation state -> body wrench."""

from __future__ import annotations

import math
from dataclasses import dataclass

from pi_auv.config import ControlConfig, SafetyConfig
from pi_auv.control.pid import PID, PIDGains
from pi_auv.mathutil import clamp, rate_limit
from pi_auv.types import NavState, Setpoint, Wrench


@dataclass
class AutopilotStatus:
    depth_error: float = 0.0
    heading_error: float = 0.0
    surge_error: float = 0.0
    pitch_command: float = 0.0
    saturated: bool = False


class Autopilot:
    def __init__(self, control: ControlConfig, safety: SafetyConfig | None = None, max_force: float = 50.0, max_torque: float = 10.0) -> None:
        self.config = control
        self.safety = safety or SafetyConfig()
        self.max_force = max_force
        self.max_torque = max_torque
        self.depth_pid = PID(PIDGains(control.depth_kp, control.depth_ki, control.depth_kd), output_limit=max_force, integral_limit=5.0)
        self.heading_pid = PID(PIDGains(control.heading_kp, control.heading_ki, control.heading_kd), output_limit=max_torque, integral_limit=2.0, angular=True)
        self.surge_pid = PID(PIDGains(control.surge_kp, control.surge_ki, control.surge_kd), output_limit=max_force, integral_limit=3.0)
        self.pitch_pid = PID(PIDGains(control.pitch_kp, 0.0, control.pitch_kd), output_limit=max_torque, angular=True)
        self.status = AutopilotStatus()
        self._surge_ref = 0.0
        self.max_surge_accel = 0.5

    def reset(self) -> None:
        for pid in (self.depth_pid, self.heading_pid, self.surge_pid, self.pitch_pid):
            pid.reset()
        self._surge_ref = 0.0
        self.status = AutopilotStatus()

    def compute(self, setpoint: Setpoint, nav: NavState, dt: float) -> Wrench:
        wrench = Wrench()
        surge_target = clamp(setpoint.surge, -self.config.max_surge_mps, self.config.max_surge_mps)
        self._surge_ref = rate_limit(self._surge_ref, surge_target, self.max_surge_accel, dt)
        if setpoint.hold and setpoint.surge == 0.0:
            self._surge_ref = 0.0
        wrench.fx = self.surge_pid.update(self._surge_ref, nav.velocity.u, dt)
        self.status.surge_error = self._surge_ref - nav.velocity.u
        if setpoint.depth is not None:
            target_depth = clamp(setpoint.depth, 0.0, self.safety.max_depth_m)
            wrench.fz = self.depth_pid.update(target_depth, nav.depth, dt)
            self.status.depth_error = target_depth - nav.depth
        else:
            self.depth_pid.reset()
        if setpoint.heading is not None:
            wrench.tz = self.heading_pid.update(setpoint.heading, nav.pose.yaw, dt, measurement_rate=nav.velocity.r)
            self.status.heading_error = math.remainder(setpoint.heading - nav.pose.yaw, 2 * math.pi)
        elif setpoint.yaw_rate is not None:
            wrench.tz = clamp(self.config.heading_kd * (setpoint.yaw_rate - nav.velocity.r) * 4.0, -self.max_torque, self.max_torque)
        else:
            self.heading_pid.reset()
        wrench.ty = self.pitch_pid.update(0.0, nav.pose.pitch, dt, measurement_rate=nav.velocity.q)
        self.status.pitch_command = wrench.ty
        self.status.saturated = abs(wrench.fx) >= self.max_force or abs(wrench.fz) >= self.max_force
        return wrench
