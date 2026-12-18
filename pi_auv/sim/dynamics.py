"""Simplified 6-DOF rigid body dynamics for a torpedo-style AUV.

Frames follow marine convention: NED world frame (z down) and a body frame
with x forward, y starboard, z down.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from pi_auv.config import HullConfig
from pi_auv.mathutil import GRAVITY, euler_rate_matrix, rotation_matrix, wrap_angle
from pi_auv.types import Pose, Twist


@dataclass
class VehicleState:
    eta: np.ndarray = field(default_factory=lambda: np.zeros(6))
    nu: np.ndarray = field(default_factory=lambda: np.zeros(6))
    nu_dot: np.ndarray = field(default_factory=lambda: np.zeros(6))

    def pose(self) -> Pose:
        return Pose(*[float(v) for v in self.eta])

    def twist(self) -> Twist:
        return Twist(*[float(v) for v in self.nu])

    def copy(self) -> "VehicleState":
        return VehicleState(self.eta.copy(), self.nu.copy(), self.nu_dot.copy())

    @property
    def depth(self) -> float:
        return float(self.eta[2])


class RigidBodyDynamics:
    def __init__(self, hull: HullConfig, water_density: float = 1025.0) -> None:
        self.hull = hull
        self.water_density = water_density
        inertia = np.array(hull.inertia)
        rigid = np.concatenate([np.full(3, hull.mass_kg), inertia])
        self.mass_diag = rigid + np.array(hull.added_mass)
        self.inv_mass = 1.0 / self.mass_diag
        self.linear_drag = np.array(hull.linear_drag)
        self.quadratic_drag = np.array(hull.quadratic_drag)
        self.r_cb = np.array(hull.center_of_buoyancy)

    def submerged_fraction(self, depth: float) -> float:
        r = self.hull.radius_m
        if depth >= r:
            return 1.0
        if depth <= -r:
            return 0.0
        return (depth + r) / (2.0 * r)

    def restoring(self, eta: np.ndarray) -> np.ndarray:
        roll, pitch, yaw = eta[3], eta[4], eta[5]
        rot = rotation_matrix(roll, pitch, yaw)
        weight = self.hull.mass_kg * GRAVITY
        buoyancy = self.hull.buoyancy_n * self.submerged_fraction(eta[2])
        f_g = rot.T @ np.array([0.0, 0.0, weight])
        f_b = rot.T @ np.array([0.0, 0.0, -buoyancy])
        torque = np.cross(self.r_cb, f_b)
        return np.concatenate([f_g + f_b, torque])

    def damping(self, nu_rel: np.ndarray) -> np.ndarray:
        return -(self.linear_drag * nu_rel + self.quadratic_drag * np.abs(nu_rel) * nu_rel)

    def coriolis(self, nu: np.ndarray) -> np.ndarray:
        m = self.mass_diag
        u, v, w, p, q, r = nu
        lin = np.array([m[0] * u, m[1] * v, m[2] * w])
        ang = np.array([m[3] * p, m[4] * q, m[5] * r])
        omega = np.array([p, q, r])
        f = -np.cross(omega, lin)
        t = -np.cross(omega, ang) - np.cross(np.array([u, v, w]), lin)
        return np.concatenate([f, t])

    def fin_forces(self, nu_rel: np.ndarray) -> np.ndarray:
        """Passive stern fin lift that weathervanes the hull into the flow."""
        u, v, w = nu_rel[0], nu_rel[1], nu_rel[2]
        k, lever = self.hull.fin_lift, self.hull.fin_lever_m
        fy = -k * u * v
        fz = -k * u * w
        fin_position = np.array([-lever, 0.0, 0.0])
        force = np.array([0.0, fy, fz])
        return np.concatenate([force, np.cross(fin_position, force)])

    def kinematics(self, eta: np.ndarray, nu: np.ndarray) -> np.ndarray:
        rot = rotation_matrix(eta[3], eta[4], eta[5])
        pos_dot = rot @ nu[:3]
        ang_dot = euler_rate_matrix(eta[3], eta[4]) @ nu[3:]
        return np.concatenate([pos_dot, ang_dot])

    def accelerations(self, eta: np.ndarray, nu: np.ndarray, tau: np.ndarray, current_ned: np.ndarray) -> np.ndarray:
        rot = rotation_matrix(eta[3], eta[4], eta[5])
        current_body = rot.T @ current_ned
        nu_rel = nu.copy()
        nu_rel[:3] -= current_body
        total = tau + self.restoring(eta) + self.damping(nu_rel) + self.coriolis(nu_rel) + self.fin_forces(nu_rel)
        return total * self.inv_mass

    def derivatives(self, eta: np.ndarray, nu: np.ndarray, tau: np.ndarray, current_ned: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.kinematics(eta, nu), self.accelerations(eta, nu, tau, current_ned)

    def step(self, state: VehicleState, tau: np.ndarray, current_ned: np.ndarray, dt: float) -> VehicleState:
        """Advance using classic RK4."""
        eta, nu = state.eta, state.nu
        k1e, k1n = self.derivatives(eta, nu, tau, current_ned)
        k2e, k2n = self.derivatives(eta + 0.5 * dt * k1e, nu + 0.5 * dt * k1n, tau, current_ned)
        k3e, k3n = self.derivatives(eta + 0.5 * dt * k2e, nu + 0.5 * dt * k2n, tau, current_ned)
        k4e, k4n = self.derivatives(eta + dt * k3e, nu + dt * k3n, tau, current_ned)
        new_eta = eta + dt / 6.0 * (k1e + 2 * k2e + 2 * k3e + k4e)
        new_nu = nu + dt / 6.0 * (k1n + 2 * k2n + 2 * k3n + k4n)
        new_eta[3] = wrap_angle(new_eta[3])
        new_eta[5] = wrap_angle(new_eta[5])
        nu_dot = (new_nu - nu) / dt
        return VehicleState(new_eta, new_nu, nu_dot)

    def specific_force(self, state: VehicleState) -> np.ndarray:
        """What an accelerometer at the CG would measure (body frame)."""
        rot = rotation_matrix(state.eta[3], state.eta[4], state.eta[5])
        gravity_body = rot.T @ np.array([0.0, 0.0, GRAVITY])
        return state.nu_dot[:3] - gravity_body
