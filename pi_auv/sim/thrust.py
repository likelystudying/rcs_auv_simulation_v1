"""Thruster geometry: maps individual thrust to a body wrench."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from pi_auv.config import ThrusterConfig


def allocation_matrix(thrusters: Sequence[ThrusterConfig]) -> np.ndarray:
    """6xN matrix B such that tau = B @ f for thrust magnitudes f."""
    columns = []
    for t in thrusters:
        direction = np.array(t.direction, dtype=float)
        norm = np.linalg.norm(direction)
        if norm == 0:
            raise ValueError(f"thruster {t.name} has zero direction")
        direction /= norm
        position = np.array(t.position, dtype=float)
        torque = np.cross(position, direction)
        columns.append(np.concatenate([direction, torque]))
    return np.column_stack(columns) if columns else np.zeros((6, 0))


def thrust_to_wrench(thrusters: Sequence[ThrusterConfig], forces: Sequence[float]) -> np.ndarray:
    if len(forces) != len(thrusters):
        raise ValueError("forces length must match thrusters")
    return allocation_matrix(thrusters) @ np.asarray(forces, dtype=float)


def controllable_axes(matrix: np.ndarray, tol: float = 1e-9) -> list[int]:
    return [i for i in range(matrix.shape[0]) if np.any(np.abs(matrix[i]) > tol)]
