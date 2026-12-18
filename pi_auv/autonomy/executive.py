"""Mission executive: the default rule-based :class:`AutonomyPolicy`."""

from __future__ import annotations

from pi_auv.autonomy.behaviors import Behavior, BehaviorResult, make_behavior
from pi_auv.autonomy.interfaces import AutonomyContext, AutonomyPolicy, PolicyStatus
from pi_auv.autonomy.mission import Mission
from pi_auv.types import Setpoint


class MissionExecutive(AutonomyPolicy):
    """Runs mission tasks sequentially.

    ``on_failure`` controls what happens when a task fails: ``"abort"`` stops
    the mission, ``"skip"`` moves on to the next task.
    """

    name = "executive"

    def __init__(self, mission: Mission, on_failure: str = "abort", hazard_response: bool = True) -> None:
        if on_failure not in ("abort", "skip"):
            raise ValueError("on_failure must be 'abort' or 'skip'")
        self.mission = mission.expand()
        self.on_failure = on_failure
        self.hazard_response = hazard_response
        self.index = 0
        self.current: Behavior | None = None
        self.history: list[tuple[str, str, str]] = []
        self._status = PolicyStatus()
        self._complete = False
        self._failed = False

    def start(self, context: AutonomyContext) -> None:
        self.index = 0
        self.current = None
        self.history.clear()
        self._complete = len(self.mission) == 0
        self._failed = False

    def stop(self) -> None:
        self.current = None

    def _advance(self) -> None:
        self.index += 1
        self.current = None
        if self.index >= len(self.mission):
            self._complete = True

    def _hazard_setpoint(self, context: AutonomyContext) -> Setpoint | None:
        if not self.hazard_response:
            return None
        hazards = context.perception.hazards
        if "low_altitude" in hazards or "near_max_depth" in hazards:
            return Setpoint(surge=0.0, heading=context.nav.pose.yaw, depth=max(0.0, context.nav.depth - 1.0))
        return None

    def decide(self, context: AutonomyContext) -> Setpoint:
        if self._complete or self._failed:
            return Setpoint(depth=0.0)
        override = self._hazard_setpoint(context)
        if override is not None:
            self._status.message = "hazard avoidance"
            return override
        if self.current is None:
            task = self.mission.tasks[self.index]
            self.current = make_behavior(task, self.mission.acceptance_radius, self.mission.default_depth)
        setpoint = self.current.tick(context)
        if self.current.done:
            result = self.current.result
            self.history.append((self.current.task.name, result.value, self.current.message))
            if result is BehaviorResult.FAILURE and self.on_failure == "abort":
                self._failed = True
                self._status.message = f"task {self.current.task.name} failed: {self.current.message}"
            else:
                self._advance()
        return setpoint

    def status(self) -> PolicyStatus:
        active = self.current.task.name if self.current is not None else None
        total = max(len(self.mission), 1)
        return PolicyStatus(active, min(self.index / total, 1.0), self._complete, self._failed, self._status.message)


class HoldStationPolicy(AutonomyPolicy):
    """Trivial policy: hold depth and heading forever. Handy for testing."""

    name = "hold"

    def __init__(self, depth: float = 1.0) -> None:
        self.depth = depth
        self._heading: float | None = None

    def start(self, context: AutonomyContext) -> None:
        self._heading = context.nav.pose.yaw

    def decide(self, context: AutonomyContext) -> Setpoint:
        if self._heading is None:
            self._heading = context.nav.pose.yaw
        return Setpoint(heading=self._heading, depth=self.depth, hold=True)

    def status(self) -> PolicyStatus:
        return PolicyStatus("hold", 0.0, False, False, "")
