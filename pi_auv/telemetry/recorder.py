"""In-memory telemetry buffer with CSV and JSON Lines export."""

from __future__ import annotations

import csv
import json
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterable, Iterator

from pi_auv.types import Event, Severity


@dataclass
class TelemetryFrame:
    time: float
    mode: str
    x: float
    y: float
    depth: float
    roll: float
    pitch: float
    yaw: float
    surge: float
    altitude: float | None
    battery_soc: float | None
    setpoint_depth: float | None
    setpoint_heading: float | None
    setpoint_surge: float
    true_x: float | None = None
    true_y: float | None = None
    true_depth: float | None = None
    active_task: str | None = None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


FIELDS = list(TelemetryFrame.__dataclass_fields__)


class TelemetryRecorder:
    def __init__(self, capacity: int = 100_000, decimation: int = 1) -> None:
        if capacity < 1 or decimation < 1:
            raise ValueError("capacity and decimation must be >= 1")
        self.frames: deque[TelemetryFrame] = deque(maxlen=capacity)
        self.decimation = decimation
        self._counter = 0

    def record(self, frame: TelemetryFrame) -> bool:
        self._counter += 1
        if (self._counter - 1) % self.decimation:
            return False
        self.frames.append(frame)
        return True

    def __len__(self) -> int:
        return len(self.frames)

    def __iter__(self) -> Iterator[TelemetryFrame]:
        return iter(self.frames)

    def latest(self) -> TelemetryFrame | None:
        return self.frames[-1] if self.frames else None

    def column(self, name: str) -> list[object]:
        if name not in FIELDS:
            raise KeyError(name)
        return [getattr(f, name) for f in self.frames]

    def between(self, start: float, end: float) -> list[TelemetryFrame]:
        return [f for f in self.frames if start <= f.time <= end]

    def write_csv(self, path: str | Path) -> int:
        with open(path, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            for frame in self.frames:
                writer.writerow(frame.to_dict())
        return len(self.frames)

    def write_jsonl(self, path: str | Path) -> int:
        with open(path, "w") as handle:
            for frame in self.frames:
                handle.write(json.dumps(frame.to_dict()) + "\n")
        return len(self.frames)

    @staticmethod
    def read_jsonl(path: str | Path) -> list[TelemetryFrame]:
        frames = []
        with open(path) as handle:
            for line in handle:
                line = line.strip()
                if line:
                    frames.append(TelemetryFrame(**json.loads(line)))
        return frames

    def summary(self) -> dict[str, float]:
        if not self.frames:
            return {}
        depths = [f.depth for f in self.frames]
        result = {
            "duration_s": self.frames[-1].time - self.frames[0].time,
            "max_depth_m": max(depths),
            "mean_depth_m": sum(depths) / len(depths),
            "frames": float(len(self.frames)),
        }
        errors = [((f.x - f.true_x) ** 2 + (f.y - f.true_y) ** 2) ** 0.5 for f in self.frames if f.true_x is not None and f.true_y is not None]
        if errors:
            result["final_nav_error_m"] = errors[-1]
            result["max_nav_error_m"] = max(errors)
        return result


class EventLog:
    def __init__(self, capacity: int = 10_000) -> None:
        self.events: deque[Event] = deque(maxlen=capacity)
        self._subscribers: list[Callable[[Event], None]] = []

    def subscribe(self, callback: Callable[[Event], None]) -> None:
        self._subscribers.append(callback)

    def emit(self, event: Event) -> None:
        self.events.append(event)
        for callback in self._subscribers:
            callback(event)

    def extend(self, events: Iterable[Event]) -> None:
        for event in events:
            self.emit(event)

    def log(self, time: float, source: str, message: str, severity: Severity = Severity.INFO, **data: object) -> Event:
        event = Event(time, source, message, severity, dict(data))
        self.emit(event)
        return event

    def filter(self, min_severity: Severity = Severity.INFO, source: str | None = None) -> list[Event]:
        return [e for e in self.events if e.severity >= min_severity and (source is None or e.source == source)]

    def messages(self) -> list[str]:
        return [e.message for e in self.events]

    def __len__(self) -> int:
        return len(self.events)
