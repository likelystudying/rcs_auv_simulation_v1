import math

import pytest

from pi_auv.autonomy.guidance import along_track_progress, cross_track_error, lawnmower, line_of_sight, path_length, spiral
from pi_auv.autonomy.mission import Mission, MissionError, Task, TaskKind, square_mission


def test_los_on_path_points_along_path():
    assert line_of_sight((5, 0), (0, 0), (10, 0), 5.0) == pytest.approx(0.0)


def test_los_converges_toward_line():
    assert line_of_sight((5, 3), (0, 0), (10, 0), 5.0) < 0
    assert line_of_sight((5, -3), (0, 0), (10, 0), 5.0) > 0


def test_los_degenerate_segment():
    assert line_of_sight((0, 0), (1, 1), (1, 1), 2.0) == pytest.approx(math.pi / 4)
    with pytest.raises(ValueError):
        line_of_sight((0, 0), (0, 0), (1, 0), 0)


def test_cross_track_and_progress():
    assert cross_track_error((5, 2), (0, 0), (10, 0)) == pytest.approx(-2.0)
    assert along_track_progress((5, 2), (0, 0), (10, 0)) == pytest.approx(0.5)
    assert along_track_progress((0, 0), (1, 1), (1, 1)) == 1.0
    assert cross_track_error((3, 4), (0, 0), (0, 0)) == pytest.approx(5.0)


def test_lawnmower_pattern():
    pts = lawnmower((0, 0), 10, 4, 2)
    assert pts == [(0, 0), (10, 0), (10, 2), (0, 2), (0, 4), (10, 4)]
    assert path_length(pts) == pytest.approx(10 * 3 + 2 * 2)


def test_lawnmower_rotated():
    pts = lawnmower((0, 0), 10, 1, 2, heading=math.pi / 2)
    assert pts[1] == pytest.approx((0, 10))


def test_lawnmower_validation():
    with pytest.raises(ValueError):
        lawnmower((0, 0), 0, 1, 1)


def test_spiral():
    pts = spiral((0, 0), 10, 2, 8)
    assert len(pts) == 16
    assert math.hypot(*pts[-1]) == pytest.approx(10)
    with pytest.raises(ValueError):
        spiral((0, 0), 1, 1, 2)


def test_task_requires_params():
    with pytest.raises(MissionError, match="missing"):
        Task(TaskKind.GOTO, {"x": 1})
    with pytest.raises(MissionError):
        Task(TaskKind.DIVE, {"depth": -1})
    with pytest.raises(MissionError):
        Task(TaskKind.HOLD, {"duration": 0})
    with pytest.raises(MissionError):
        Task(TaskKind.SURFACE, timeout_s=-1)


def test_task_round_trip():
    t = Task(TaskKind.GOTO, {"x": 1, "y": 2}, timeout_s=10, name="wp1")
    assert Task.from_dict(t.to_dict()) == t
    assert Task(TaskKind.SURFACE).name == "surface"
    with pytest.raises(MissionError):
        Task.from_dict({"kind": "teleport"})


def test_mission_expand_survey():
    m = Mission("survey")
    m.add(Task(TaskKind.SURVEY, {"origin": [0, 0], "width": 10, "height": 4, "spacing": 2, "depth": 3}))
    expanded = m.expand()
    assert len(expanded) == 6
    assert all(t.kind is TaskKind.GOTO for t in expanded.tasks)
    assert expanded.tasks[0].get("depth") == 3
    assert len(m.waypoints()) == 6


def test_mission_estimates():
    m = square_mission(side=10, speed=2.0)
    assert m.estimated_distance() == pytest.approx(40)
    assert m.estimated_duration() == pytest.approx(20)
    m.add(Task(TaskKind.HOLD, {"duration": 5}))
    assert m.estimated_duration() == pytest.approx(25)


def test_mission_save_load(tmp_path):
    m = square_mission()
    path = tmp_path / "m.json"
    m.save(path)
    loaded = Mission.load(path)
    assert loaded.to_dict() == m.to_dict()


def test_mission_from_dict_validation():
    with pytest.raises(MissionError):
        Mission.from_dict({"tasks": []})
    with pytest.raises(MissionError):
        Mission.from_dict({"name": "x", "acceptance_radius": 0})
