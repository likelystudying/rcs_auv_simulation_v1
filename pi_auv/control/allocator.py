"""Thrust allocation: desired body wrench -> per-thruster normalized commands."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from pi_auv.config import ThrusterConfig
from pi_auv.mathutil import clamp
from pi_auv.sim.thrust import allocation_matrix, controllable_axes
from pi_auv.types import Wrench


class ThrustAllocator:
    """Weighted pseudo-inverse allocator with proportional saturation scaling."""

    def __init__(self, thrusters: Sequence[ThrusterConfig], weights: Sequence[float] | None = None) -> None:
        if not thrusters:
            raise ValueError("allocator needs at least one thruster")
        self.thrusters = list(thrusters)
        self.matrix = allocation_matrix(self.thrusters)
        n = len(self.thrusters)
        w = np.ones(n) if weights is None else np.asarray(weights, dtype=float)
        if w.shape != (n,) or np.any(w <= 0):
            raise ValueError("weights must be positive, one per thruster")
        w_inv = np.diag(1.0 / w)
        self.axes = controllable_axes(self.matrix)
        b = self.matrix[self.axes]
        self.pinv = w_inv @ b.T @ np.linalg.pinv(b @ w_inv @ b.T)

    def forces(self, wrench: Wrench | np.ndarray) -> np.ndarray:
        tau = wrench.as_array() if isinstance(wrench, Wrench) else np.asarray(wrench, dtype=float)
        return self.pinv @ tau[self.axes]

    def saturate(self, forces: np.ndarray) -> np.ndarray:
        scale = 1.0
        for f, t in zip(forces, self.thrusters):
            limit = t.max_thrust_n if f >= 0 else abs(t.min_thrust_n)
            if limit > 0 and abs(f) > limit:
                scale = min(scale, limit / abs(f))
        return forces * scale

    @staticmethod
    def force_to_command(force: float, thruster: ThrusterConfig) -> float:
        limit = thruster.max_thrust_n if force >= 0 else abs(thruster.min_thrust_n)
        if limit <= 0:
            return 0.0
        ratio = clamp(abs(force) / limit, 0.0, 1.0)
        return math.copysign(math.sqrt(ratio), force) if force != 0 else 0.0

    def allocate(self, wrench: Wrench | np.ndarray) -> list[float]:
        forces = self.saturate(self.forces(wrench))
        return [self.force_to_command(f, t) for f, t in zip(forces, self.thrusters)]

    def achieved(self, commands: Sequence[float]) -> np.ndarray:
        forces = []
        for c, t in zip(commands, self.thrusters):
            limit = t.max_thrust_n if c >= 0 else abs(t.min_thrust_n)
            forces.append(math.copysign(c * c * limit, c))
        return self.matrix @ np.array(forces)
