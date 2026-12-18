"""Behaviors: each converts one mission task into setpoints until done."""

from __future__ import annotations

import abc
import enum
import math

from pi_auv.autonomy.guidance import along_track_progress, line_of_sight
from pi_auv.autonomy.interfaces import AutonomyContext
from pi_auv.autonomy.mission import Task, TaskKind
from pi_auv.mathutil import clamp, wrap_angle
from pi_auv.types import Setpoint


class BehaviorResult(enum.Enum):
    RUNNING = "running"
    SUCCESS = "success"
    FAILURE = "failure"


class Behavior(abc.ABC):
    def __init__(self, task: Task) -> None:
        self.task = task
        self.start_time: float | None = None
        self.result = BehaviorResult.RUNNING
        self.message = ""

    def elapsed(self, context: AutonomyContext) -> float:
        if self.start_time is None:
            return 0.0
        return context.time - self.start_time

    def tick(self, context: AutonomyContext) -> Setpoint:
        if self.start_time is None:
            self.start_time = context.time
            self.on_start(context)
        if self.task.timeout_s is not None and self.elapsed(context) > self.task.timeout_s:
            self.result = BehaviorResult.FAILURE
            self.message = f"timeout after {self.task.timeout_s:.1f}s"
            return Setpoint(hold=True, depth=context.nav.depth)
        return self.step(context)

    def on_start(self, context: AutonomyContext) -> None:
        """Hook run on the first tick."""

    @abc.abstractmethod
    def step(self, context: AutonomyContext) -> Setpoint: ...

    def progress(self, context: AutonomyContext) -> float:
        return 0.0

    @property
    def done(self) -> bool:
        return self.result is not BehaviorResult.RUNNING


class DiveBehavior(Behavior):
    def __init__(self, task: Task, tolerance: float = 0.3, settle_s: float = 3.0) -> None:
        super().__init__(task)
        self.tolerance = task.get("tolerance", tolerance)
        self.settle_s = settle_s
        self._in_band_since: float | None = None
        self._heading: float | None = None

    def on_start(self, context: AutonomyContext) -> None:
        self._heading = context.nav.pose.yaw

    def step(self, context: AutonomyContext) -> Setpoint:
        target = self.task.get("depth")
        if abs(context.nav.depth - target) <= self.tolerance:
            if self._in_band_since is None:
                self._in_band_since = context.time
            elif context.time - self._in_band_since >= self.settle_s:
                self.result = BehaviorResult.SUCCESS
        else:
            self._in_band_since = None
        return Setpoint(surge=self.task.get("speed", 0.2), heading=self._heading, depth=target)

    def progress(self, context: AutonomyContext) -> float:
        target = self.task.get("depth")
        return clamp(context.nav.depth / target, 0.0, 1.0) if target else 1.0


class GotoBehavior(Behavior):
    def __init__(self, task: Task, acceptance_radius: float = 2.0, lookahead: float = 5.0, default_depth: float = 2.0) -> None:
        super().__init__(task)
        self.acceptance_radius = task.get("radius", acceptance_radius)
        self.lookahead = lookahead
        self.default_depth = default_depth
        self.goal = (task.get("x"), task.get("y"))
        self.origin: tuple[float, float] | None = None

    def on_start(self, context: AutonomyContext) -> None:
        self.origin = (context.nav.pose.x, context.nav.pose.y)

    def distance(self, context: AutonomyContext) -> float:
        return math.hypot(self.goal[0] - context.nav.pose.x, self.goal[1] - context.nav.pose.y)

    def step(self, context: AutonomyContext) -> Setpoint:
        position = (context.nav.pose.x, context.nav.pose.y)
        distance = self.distance(context)
        if distance <= self.acceptance_radius:
            self.result = BehaviorResult.SUCCESS
        assert self.origin is not None
        heading = line_of_sight(position, self.origin, self.goal, self.lookahead)
        speed = self.task.get("speed", 1.0)
        heading_err = abs(wrap_angle(heading - context.nav.pose.yaw))
        if heading_err > math.radians(60):
            speed *= 0.3
        if distance < 2 * self.acceptance_radius:
            speed *= 0.5
        return Setpoint(surge=speed, heading=heading, depth=self.task.get("depth", self.default_depth))

    def progress(self, context: AutonomyContext) -> float:
        if self.origin is None:
            return 0.0
        return clamp(along_track_progress((context.nav.pose.x, context.nav.pose.y), self.origin, self.goal), 0.0, 1.0)


class HoldBehavior(Behavior):
    def __init__(self, task: Task) -> None:
        super().__init__(task)
        self._depth: float | None = None
        self._heading: float | None = None

    def on_start(self, context: AutonomyContext) -> None:
        self._depth = self.task.get("depth", context.nav.depth)
        self._heading = self.task.get("heading", context.nav.pose.yaw)

    def step(self, context: AutonomyContext) -> Setpoint:
        if self.elapsed(context) >= self.task.get("duration"):
            self.result = BehaviorResult.SUCCESS
        return Setpoint(surge=0.0, heading=self._heading, depth=self._depth, hold=True)

    def progress(self, context: AutonomyContext) -> float:
        return clamp(self.elapsed(context) / self.task.get("duration"), 0.0, 1.0)


class HeadingBehavior(Behavior):
    def step(self, context: AutonomyContext) -> Setpoint:
        if self.elapsed(context) >= self.task.get("duration"):
            self.result = BehaviorResult.SUCCESS
        return Setpoint(surge=self.task.get("speed", 0.5), heading=self.task.get("heading"), depth=self.task.get("depth", context.nav.depth))


class AltitudeBehavior(Behavior):
    """Terrain following: hold a fixed altitude above the seafloor."""

    def __init__(self, task: Task, gain: float = 1.0) -> None:
        super().__init__(task)
        self.gain = gain
        self._heading: float | None = None

    def on_start(self, context: AutonomyContext) -> None:
        self._heading = self.task.get("heading", context.nav.pose.yaw)

    def step(self, context: AutonomyContext) -> Setpoint:
        if self.elapsed(context) >= self.task.get("duration"):
            self.result = BehaviorResult.SUCCESS
        altitude = context.nav.altitude
        target_alt = self.task.get("altitude")
        if altitude is None:
            depth = context.nav.depth
        else:
            depth = max(0.0, context.nav.depth + self.gain * (altitude - target_alt))
        return Setpoint(surge=self.task.get("speed", 0.5), heading=self._heading, depth=depth)


class SurfaceBehavior(Behavior):
    def __init__(self, task: Task, surface_depth: float = 0.3) -> None:
        super().__init__(task)
        self.surface_depth = task.get("surface_depth", surface_depth)

    def step(self, context: AutonomyContext) -> Setpoint:
        if context.nav.depth <= self.surface_depth:
            self.result = BehaviorResult.SUCCESS
        return Setpoint(surge=0.0, heading=None, depth=0.0)


def make_behavior(task: Task, acceptance_radius: float = 2.0, default_depth: float = 2.0) -> Behavior:
    if task.kind is TaskKind.DIVE:
        return DiveBehavior(task)
    if task.kind is TaskKind.GOTO:
        return GotoBehavior(task, acceptance_radius=acceptance_radius, default_depth=default_depth)
    if task.kind is TaskKind.HOLD:
        return HoldBehavior(task)
    if task.kind is TaskKind.HEADING:
        return HeadingBehavior(task)
    if task.kind is TaskKind.ALTITUDE:
        return AltitudeBehavior(task)
    if task.kind is TaskKind.SURFACE:
        return SurfaceBehavior(task)
    raise ValueError(f"no behavior for task kind {task.kind}")
