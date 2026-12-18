import csv

import pytest

from pi_auv.telemetry.recorder import FIELDS, EventLog, TelemetryFrame, TelemetryRecorder
from pi_auv.types import Severity


def frame(t, depth=1.0, x=0.0, true_x=None):
    return TelemetryFrame(t, "mission", x, 0.0, depth, 0, 0, 0, 0.5, None, 0.9, 2.0, 0.0, 0.5, true_x, 0.0 if true_x is not None else None, depth, "goto")


def test_record_and_query():
    rec = TelemetryRecorder()
    for i in range(10):
        rec.record(frame(i * 0.1, depth=i))
    assert len(rec) == 10
    assert rec.latest().depth == 9
    assert rec.column("depth")[:3] == [0, 1, 2]
    assert len(rec.between(0.25, 0.55)) == 3
    with pytest.raises(KeyError):
        rec.column("nope")


def test_decimation_and_capacity():
    rec = TelemetryRecorder(capacity=3, decimation=2)
    stored = [rec.record(frame(i)) for i in range(10)]
    assert stored == [True, False] * 5
    assert [f.time for f in rec] == [4, 6, 8]
    with pytest.raises(ValueError):
        TelemetryRecorder(capacity=0)


def test_csv_export(tmp_path):
    rec = TelemetryRecorder()
    rec.record(frame(0.0))
    rec.record(frame(0.1))
    path = tmp_path / "t.csv"
    assert rec.write_csv(path) == 2
    rows = list(csv.DictReader(path.open()))
    assert list(rows[0]) == FIELDS
    assert rows[1]["time"] == "0.1"


def test_jsonl_round_trip(tmp_path):
    rec = TelemetryRecorder()
    rec.record(frame(0.0, true_x=1.0))
    path = tmp_path / "t.jsonl"
    rec.write_jsonl(path)
    assert TelemetryRecorder.read_jsonl(path) == list(rec)


def test_summary():
    rec = TelemetryRecorder()
    assert rec.summary() == {}
    rec.record(frame(0.0, depth=1.0, x=0.0, true_x=0.0))
    rec.record(frame(10.0, depth=3.0, x=4.0, true_x=1.0))
    s = rec.summary()
    assert s["duration_s"] == 10.0
    assert s["max_depth_m"] == 3.0
    assert s["mean_depth_m"] == 2.0
    assert s["final_nav_error_m"] == pytest.approx(3.0)


def test_event_log_filter_and_subscribe():
    log = EventLog()
    seen = []
    log.subscribe(seen.append)
    log.log(0.0, "a", "hello")
    log.log(1.0, "b", "uh oh", Severity.CRITICAL, code=3)
    assert len(log) == 2
    assert [e.message for e in log.filter(Severity.WARNING)] == ["uh oh"]
    assert [e.message for e in log.filter(source="a")] == ["hello"]
    assert log.messages() == ["hello", "uh oh"]
    assert seen[1].data == {"code": 3}
