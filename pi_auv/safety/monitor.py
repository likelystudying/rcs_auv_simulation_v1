"""Rule-based safety monitor that escalates to surface or abort."""

from __future__ import annotations

import enum
import math
from dataclasses import dataclass, field
from typing import Callable

from pi_auv.config import SafetyConfig
from pi_auv.types import Event, NavState, SensorSnapshot, Severity


class SafetyAction(enum.IntEnum):
    NONE = 0
    WARN = 1
    SURFACE = 2
    ABORT = 3


@dataclass
class SafetyReport:
    action: SafetyAction = SafetyAction.NONE
    events: list[Event] = field(default_factory=list)

    def escalate(self, action: SafetyAction, event: Event) -> None:
        self.events.append(event)
        if action > self.action:
            self.action = action

    @property
    def ok(self) -> bool:
        return self.action is SafetyAction.NONE


Rule = Callable[[SensorSnapshot, NavState, "SafetyMonitor", SafetyReport], None]


class SafetyMonitor:
    def __init__(self, config: SafetyConfig, home: tuple[float, float] = (0.0, 0.0)) -> None:
        self.config = config
        self.home = home
        self.mission_start: float | None = None
        self.latched = SafetyAction.NONE
        self.extra_rules: list[Rule] = []
        self._missing_counts: dict[str, int] = {}
        self.missing_limit = 10

    def add_rule(self, rule: Rule) -> None:
        self.extra_rules.append(rule)

    def start_mission(self, t: float) -> None:
        self.mission_start = t

    def reset(self) -> None:
        self.latched = SafetyAction.NONE
        self.mission_start = None
        self._missing_counts.clear()

    def _event(self, t: float, message: str, severity: Severity, **data: object) -> Event:
        return Event(t, "safety", message, severity, dict(data))

    def _track_missing(self, name: str, present: bool, t: float, report: SafetyReport) -> None:
        if present:
            self._missing_counts[name] = 0
            return
        count = self._missing_counts.get(name, 0) + 1
        self._missing_counts[name] = count
        if count == self.missing_limit:
            report.escalate(SafetyAction.SURFACE, self._event(t, f"{name} sensor lost", Severity.CRITICAL, sensor=name))

    def evaluate(self, sensors: SensorSnapshot, nav: NavState) -> SafetyReport:
        report = SafetyReport()
        t = sensors.timestamp
        c = self.config
        if sensors.leak is not None and sensors.leak.leaking:
            report.escalate(SafetyAction.ABORT, self._event(t, "leak detected", Severity.FATAL, probes=list(sensors.leak.probe_ids)))
        if sensors.battery is not None:
            soc = sensors.battery.state_of_charge
            if soc <= c.battery_abort_soc:
                report.escalate(SafetyAction.SURFACE, self._event(t, "battery critical", Severity.CRITICAL, soc=soc))
            elif soc <= c.battery_warn_soc:
                report.escalate(SafetyAction.WARN, self._event(t, "battery low", Severity.WARNING, soc=soc))
        if nav.depth > c.max_depth_m:
            report.escalate(SafetyAction.SURFACE, self._event(t, "max depth exceeded", Severity.CRITICAL, depth=nav.depth))
        if nav.altitude is not None and nav.altitude < c.min_altitude_m and nav.depth > 0.5:
            report.escalate(SafetyAction.WARN, self._event(t, "low altitude", Severity.WARNING, altitude=nav.altitude))
        if abs(nav.pose.roll) > c.max_roll_rad or abs(nav.pose.pitch) > c.max_pitch_rad:
            report.escalate(SafetyAction.WARN, self._event(t, "attitude limit", Severity.WARNING, roll=nav.pose.roll, pitch=nav.pose.pitch))
        distance = math.hypot(nav.pose.x - self.home[0], nav.pose.y - self.home[1])
        if distance > c.geofence_radius_m:
            report.escalate(SafetyAction.SURFACE, self._event(t, "geofence breach", Severity.CRITICAL, distance=distance))
        if self.mission_start is not None and t - self.mission_start > c.max_mission_time_s:
            report.escalate(SafetyAction.SURFACE, self._event(t, "mission timeout", Severity.CRITICAL))
        self._track_missing("depth", sensors.depth is not None, t, report)
        self._track_missing("imu", sensors.imu is not None, t, report)
        for rule in self.extra_rules:
            rule(sensors, nav, self, report)
        if report.action >= SafetyAction.SURFACE and report.action > self.latched:
            self.latched = report.action
        if self.latched > report.action:
            report.action = self.latched
        return report
