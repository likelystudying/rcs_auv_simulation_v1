"""Mission description: an ordered list of tasks, loadable from JSON."""

from __future__ import annotations

import enum
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pi_auv.autonomy.guidance import lawnmower, path_length


class MissionError(ValueError):
    pass


class TaskKind(enum.Enum):
    DIVE = "dive"
    GOTO = "goto"
    HOLD = "hold"
    SURVEY = "survey"
    SURFACE = "surface"
    ALTITUDE = "altitude"
    HEADING = "heading"


@dataclass
class Task:
    kind: TaskKind
    params: dict[str, Any] = field(default_factory=dict)
    timeout_s: float | None = None
    name: str = ""

    def __post_init__(self) -> None:
        if not self.name:
            self.name = self.kind.value
        _validate_task(self)

    def get(self, key: str, default: Any = None) -> Any:
        return self.params.get(key, default)

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {"kind": self.kind.value, "params": dict(self.params), "name": self.name}
        if self.timeout_s is not None:
            data["timeout_s"] = self.timeout_s
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Task":
        try:
            kind = TaskKind(data["kind"])
        except (KeyError, ValueError) as exc:
            raise MissionError(f"invalid task kind in {data!r}") from exc
        return cls(kind, dict(data.get("params", {})), data.get("timeout_s"), data.get("name", ""))


_REQUIRED: dict[TaskKind, tuple[str, ...]] = {
    TaskKind.DIVE: ("depth",),
    TaskKind.GOTO: ("x", "y"),
    TaskKind.HOLD: ("duration",),
    TaskKind.SURVEY: ("origin", "width", "height", "spacing"),
    TaskKind.SURFACE: (),
    TaskKind.ALTITUDE: ("altitude", "duration"),
    TaskKind.HEADING: ("heading", "duration"),
}


def _validate_task(task: Task) -> None:
    missing = [k for k in _REQUIRED[task.kind] if k not in task.params]
    if missing:
        raise MissionError(f"task {task.name!r} missing params: {missing}")
    if task.timeout_s is not None and task.timeout_s <= 0:
        raise MissionError("timeout_s must be positive")
    depth = task.params.get("depth")
    if depth is not None and depth < 0:
        raise MissionError("depth must be non-negative")
    duration = task.params.get("duration")
    if duration is not None and duration <= 0:
        raise MissionError("duration must be positive")


@dataclass
class Mission:
    name: str
    tasks: list[Task] = field(default_factory=list)
    default_depth: float = 2.0
    default_speed: float = 1.0
    acceptance_radius: float = 2.0

    def add(self, task: Task) -> "Mission":
        self.tasks.append(task)
        return self

    def __len__(self) -> int:
        return len(self.tasks)

    def expand(self) -> "Mission":
        """Replace SURVEY tasks with explicit GOTO tasks."""
        expanded: list[Task] = []
        for task in self.tasks:
            if task.kind is TaskKind.SURVEY:
                points = lawnmower(task.get("origin"), task.get("width"), task.get("height"), task.get("spacing"), task.get("heading", 0.0))
                depth = task.get("depth", self.default_depth)
                for i, (x, y) in enumerate(points):
                    expanded.append(Task(TaskKind.GOTO, {"x": x, "y": y, "depth": depth, "speed": task.get("speed", self.default_speed)}, name=f"{task.name}[{i}]"))
            else:
                expanded.append(task)
        return Mission(self.name, expanded, self.default_depth, self.default_speed, self.acceptance_radius)

    def waypoints(self) -> list[tuple[float, float]]:
        return [(t.get("x"), t.get("y")) for t in self.expand().tasks if t.kind is TaskKind.GOTO]

    def estimated_distance(self, start: tuple[float, float] = (0.0, 0.0)) -> float:
        return path_length([start, *self.waypoints()])

    def estimated_duration(self, start: tuple[float, float] = (0.0, 0.0)) -> float:
        travel = self.estimated_distance(start) / max(self.default_speed, 1e-3)
        holds = sum(t.get("duration", 0.0) for t in self.tasks if t.kind in (TaskKind.HOLD, TaskKind.ALTITUDE, TaskKind.HEADING))
        return travel + holds

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "default_depth": self.default_depth,
            "default_speed": self.default_speed,
            "acceptance_radius": self.acceptance_radius,
            "tasks": [t.to_dict() for t in self.tasks],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Mission":
        if "name" not in data:
            raise MissionError("mission requires a name")
        tasks = [Task.from_dict(t) for t in data.get("tasks", [])]
        mission = cls(data["name"], tasks, data.get("default_depth", 2.0), data.get("default_speed", 1.0), data.get("acceptance_radius", 2.0))
        if mission.acceptance_radius <= 0:
            raise MissionError("acceptance_radius must be positive")
        return mission

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "Mission":
        return cls.from_dict(json.loads(Path(path).read_text()))


def square_mission(side: float = 20.0, depth: float = 3.0, speed: float = 1.0) -> Mission:
    mission = Mission("square", default_depth=depth, default_speed=speed)
    mission.add(Task(TaskKind.DIVE, {"depth": depth}, timeout_s=60))
    for x, y in ((side, 0.0), (side, side), (0.0, side), (0.0, 0.0)):
        mission.add(Task(TaskKind.GOTO, {"x": x, "y": y, "depth": depth, "speed": speed}, timeout_s=side * 4 / max(speed, 0.1)))
    mission.add(Task(TaskKind.SURFACE, {}, timeout_s=120))
    return mission
