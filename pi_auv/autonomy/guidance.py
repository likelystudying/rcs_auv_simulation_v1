"""Path guidance laws and pattern generators."""

from __future__ import annotations

import math
from typing import Sequence

from pi_auv.mathutil import wrap_angle


def line_of_sight(position: Sequence[float], start: Sequence[float], goal: Sequence[float], lookahead: float) -> float:
    """Lookahead-based LOS guidance returning a desired heading.

    The vehicle steers toward a point ``lookahead`` metres ahead of its
    projection on the start->goal segment, which converges onto the line.
    """
    if lookahead <= 0:
        raise ValueError("lookahead must be positive")
    dx, dy = goal[0] - start[0], goal[1] - start[1]
    length = math.hypot(dx, dy)
    if length < 1e-6:
        return math.atan2(goal[1] - position[1], goal[0] - position[0])
    path_angle = math.atan2(dy, dx)
    ex = position[0] - start[0]
    ey = position[1] - start[1]
    cross_track = -ex * math.sin(path_angle) + ey * math.cos(path_angle)
    return wrap_angle(path_angle + math.atan2(-cross_track, lookahead))


def cross_track_error(position: Sequence[float], start: Sequence[float], goal: Sequence[float]) -> float:
    dx, dy = goal[0] - start[0], goal[1] - start[1]
    length = math.hypot(dx, dy)
    if length < 1e-9:
        return math.hypot(position[0] - start[0], position[1] - start[1])
    return ((position[0] - start[0]) * dy - (position[1] - start[1]) * dx) / length


def along_track_progress(position: Sequence[float], start: Sequence[float], goal: Sequence[float]) -> float:
    """Fraction of the segment completed (may exceed [0, 1])."""
    dx, dy = goal[0] - start[0], goal[1] - start[1]
    length_sq = dx * dx + dy * dy
    if length_sq < 1e-12:
        return 1.0
    return ((position[0] - start[0]) * dx + (position[1] - start[1]) * dy) / length_sq


def lawnmower(origin: Sequence[float], width: float, height: float, spacing: float, heading: float = 0.0) -> list[tuple[float, float]]:
    """Boustrophedon survey pattern covering a rectangle rotated by ``heading``."""
    if width <= 0 or height <= 0 or spacing <= 0:
        raise ValueError("width, height and spacing must be positive")
    lanes = max(1, int(math.floor(height / spacing)) + 1)
    points: list[tuple[float, float]] = []
    for lane in range(lanes):
        offset = min(lane * spacing, height)
        xs = (0.0, width) if lane % 2 == 0 else (width, 0.0)
        for along in xs:
            points.append((along, offset))
    c, s = math.cos(heading), math.sin(heading)
    return [(origin[0] + c * a - s * b, origin[1] + s * a + c * b) for a, b in points]


def spiral(center: Sequence[float], radius: float, turns: int, points_per_turn: int = 12) -> list[tuple[float, float]]:
    if radius <= 0 or turns <= 0 or points_per_turn < 3:
        raise ValueError("invalid spiral parameters")
    total = turns * points_per_turn
    result = []
    for i in range(1, total + 1):
        frac = i / total
        angle = 2.0 * math.pi * i / points_per_turn
        result.append((center[0] + radius * frac * math.cos(angle), center[1] + radius * frac * math.sin(angle)))
    return result


def path_length(points: Sequence[Sequence[float]]) -> float:
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(points, points[1:]))
