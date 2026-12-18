"""Classical (rule-based) perception modules."""

from __future__ import annotations

import math
from collections import deque

from pi_auv.autonomy.interfaces import Detection, Perception, PerceptionModule
from pi_auv.types import NavState, SensorSnapshot


class NullPerception(PerceptionModule):
    name = "null"

    def process(self, sensors: SensorSnapshot, nav: NavState) -> Perception:
        return Perception(sensors.timestamp)


class SeafloorPerception(PerceptionModule):
    """Reports the seafloor and flags terrain hazards from the altimeter."""

    name = "seafloor"

    def __init__(self, hazard_altitude_m: float = 2.0, min_confidence: float = 0.2, history: int = 10) -> None:
        self.hazard_altitude_m = hazard_altitude_m
        self.min_confidence = min_confidence
        self._history: deque[float] = deque(maxlen=history)

    def reset(self) -> None:
        self._history.clear()

    def closing_rate(self, dt: float) -> float:
        if len(self._history) < 2 or dt <= 0:
            return 0.0
        return (self._history[0] - self._history[-1]) / (dt * (len(self._history) - 1))

    def process(self, sensors: SensorSnapshot, nav: NavState) -> Perception:
        result = Perception(sensors.timestamp)
        sonar = sensors.sonar
        if sonar is None or sonar.range_m is None or sonar.confidence < self.min_confidence:
            return result
        vertical = sonar.range_m * math.cos(nav.pose.roll) * math.cos(nav.pose.pitch)
        self._history.append(vertical)
        floor = (nav.pose.x, nav.pose.y, nav.depth + vertical)
        result.detections.append(Detection("seafloor", sonar.confidence, floor, vertical, None))
        if vertical < self.hazard_altitude_m:
            result.hazards.append("low_altitude")
        return result


class DepthEnvelopePerception(PerceptionModule):
    """Flags when the vehicle is near configured depth limits."""

    name = "depth_envelope"

    def __init__(self, max_depth_m: float, margin_m: float = 1.0) -> None:
        self.max_depth_m = max_depth_m
        self.margin_m = margin_m

    def process(self, sensors: SensorSnapshot, nav: NavState) -> Perception:
        result = Perception(sensors.timestamp)
        if nav.depth > self.max_depth_m - self.margin_m:
            result.hazards.append("near_max_depth")
        return result
