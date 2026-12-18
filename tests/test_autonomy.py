import math

import pytest

from pi_auv.autonomy import plugins
from pi_auv.autonomy.behaviors import (
    AltitudeBehavior,
    BehaviorResult,
    DiveBehavior,
    GotoBehavior,
    HeadingBehavior,
    HoldBehavior,
    SurfaceBehavior,
    make_behavior,
)
from pi_auv.autonomy.executive import HoldStationPolicy, MissionExecutive
from pi_auv.autonomy.interfaces import AutonomyContext, AutonomyPolicy, CompositePerception, Detection, Perception, PerceptionModule, PolicyStatus
from pi_auv.autonomy.mission import Mission, Task, TaskKind
from pi_auv.autonomy.perception import DepthEnvelopePerception, NullPerception, SeafloorPerception
from pi_auv.types import SensorSnapshot, Setpoint, SonarReading
from tests.conftest import make_nav


def ctx(t=0.0, perception=None, **nav):
    return AutonomyContext(t, make_nav(t=t, **nav), perception or Perception(t))


def test_perception_helpers():
    p = Perception(1.0, [Detection("rock", 0.9, range_m=5.0), Detection("rock", 0.8, range_m=2.0), Detection("fish", 0.5)])
    assert len(p.of_kind("rock")) == 2
    assert p.closest().range_m == 2.0
    assert p.closest("fish") is None
    merged = p.merge(Perception(2.0, hazards=["x"]))
    assert merged.timestamp == 2.0 and merged.hazards == ["x"] and len(merged.detections) == 3


def test_null_perception():
    assert NullPerception().process(SensorSnapshot(1.0), make_nav()).detections == []


def test_seafloor_perception_detects_and_flags():
    module = SeafloorPerception(hazard_altitude_m=2.0)
    snap = SensorSnapshot(0.0, sonar=SonarReading(0.0, 1.5, 0.9))
    result = module.process(snap, make_nav(depth=10.0))
    assert result.detections[0].kind == "seafloor"
    assert result.detections[0].position[2] == pytest.approx(11.5)
    assert "low_altitude" in result.hazards


def test_seafloor_perception_ignores_low_confidence():
    module = SeafloorPerception(min_confidence=0.5)
    snap = SensorSnapshot(0.0, sonar=SonarReading(0.0, 1.0, 0.1))
    assert module.process(snap, make_nav()).detections == []
    assert module.process(SensorSnapshot(0.0), make_nav()).detections == []


def test_seafloor_closing_rate():
    module = SeafloorPerception()
    for alt in (10.0, 9.0, 8.0):
        module.process(SensorSnapshot(0.0, sonar=SonarReading(0.0, alt, 0.9)), make_nav())
    assert module.closing_rate(1.0) == pytest.approx(1.0)
    module.reset()
    assert module.closing_rate(1.0) == 0.0


def test_depth_envelope():
    module = DepthEnvelopePerception(max_depth_m=10.0, margin_m=1.0)
    assert module.process(SensorSnapshot(0.0), make_nav(depth=9.5)).hazards == ["near_max_depth"]
    assert module.process(SensorSnapshot(0.0), make_nav(depth=5.0)).hazards == []


def test_composite_perception_merges():
    comp = CompositePerception([SeafloorPerception(hazard_altitude_m=5), DepthEnvelopePerception(10, 1)])
    result = comp.process(SensorSnapshot(0.0, sonar=SonarReading(0.0, 2.0, 0.9)), make_nav(depth=9.5))
    assert set(result.hazards) == {"low_altitude", "near_max_depth"}
    comp.reset()


def test_dive_behavior_waits_to_settle():
    b = DiveBehavior(Task(TaskKind.DIVE, {"depth": 3.0}), settle_s=2.0)
    sp = b.tick(ctx(0.0, depth=0.0, yaw=0.5))
    assert sp.depth == 3.0 and sp.heading == 0.5
    b.tick(ctx(1.0, depth=3.0))
    assert not b.done
    b.tick(ctx(3.5, depth=3.1))
    assert b.result is BehaviorResult.SUCCESS
    assert b.progress(ctx(depth=1.5)) == pytest.approx(0.5)


def test_behavior_timeout():
    b = DiveBehavior(Task(TaskKind.DIVE, {"depth": 3.0}, timeout_s=5.0))
    b.tick(ctx(0.0))
    sp = b.tick(ctx(6.0, depth=1.0))
    assert b.result is BehaviorResult.FAILURE
    assert "timeout" in b.message
    assert sp.hold


def test_goto_behavior_heads_to_goal_and_finishes():
    b = GotoBehavior(Task(TaskKind.GOTO, {"x": 0.0, "y": 20.0, "depth": 2.0, "speed": 1.0}), acceptance_radius=1.0)
    sp = b.tick(ctx(0.0, yaw=math.pi / 2))
    assert sp.heading == pytest.approx(math.pi / 2)
    assert sp.surge == pytest.approx(1.0)
    assert b.progress(ctx(x=0, y=10)) == pytest.approx(0.5)
    b.tick(ctx(10.0, x=0.0, y=19.5))
    assert b.result is BehaviorResult.SUCCESS


def test_goto_slows_when_pointing_wrong_way():
    b = GotoBehavior(Task(TaskKind.GOTO, {"x": 20.0, "y": 0.0, "speed": 1.0}))
    sp = b.tick(ctx(0.0, yaw=math.pi))
    assert sp.surge == pytest.approx(0.3)


def test_hold_behavior():
    b = HoldBehavior(Task(TaskKind.HOLD, {"duration": 5.0}))
    sp = b.tick(ctx(0.0, depth=2.0, yaw=1.0))
    assert sp.hold and sp.depth == 2.0 and sp.heading == 1.0
    assert b.progress(ctx(2.5)) == pytest.approx(0.5)
    b.tick(ctx(5.0))
    assert b.done


def test_heading_behavior():
    b = HeadingBehavior(Task(TaskKind.HEADING, {"heading": 1.0, "duration": 2.0, "speed": 0.4}))
    sp = b.tick(ctx(0.0, depth=3.0))
    assert sp.heading == 1.0 and sp.depth == 3.0 and sp.surge == 0.4
    b.tick(ctx(2.0))
    assert b.done


def test_altitude_behavior_adjusts_depth():
    b = AltitudeBehavior(Task(TaskKind.ALTITUDE, {"altitude": 3.0, "duration": 10.0}))
    assert b.tick(ctx(0.0, depth=5.0, altitude=5.0)).depth == pytest.approx(7.0)
    assert b.tick(ctx(1.0, depth=5.0, altitude=1.0)).depth == pytest.approx(3.0)
    assert b.tick(ctx(2.0, depth=5.0, altitude=None)).depth == pytest.approx(5.0)


def test_surface_behavior():
    b = SurfaceBehavior(Task(TaskKind.SURFACE))
    assert b.tick(ctx(0.0, depth=5.0)).depth == 0.0
    b.tick(ctx(1.0, depth=0.1))
    assert b.done


def test_make_behavior_dispatch():
    assert isinstance(make_behavior(Task(TaskKind.HOLD, {"duration": 1})), HoldBehavior)
    assert isinstance(make_behavior(Task(TaskKind.SURFACE)), SurfaceBehavior)
    with pytest.raises(ValueError):
        make_behavior(Task(TaskKind.SURVEY, {"origin": (0, 0), "width": 1, "height": 1, "spacing": 1}))


def test_executive_runs_tasks_in_order():
    mission = Mission("m", [Task(TaskKind.HOLD, {"duration": 1.0}, name="a"), Task(TaskKind.SURFACE, name="b")])
    ex = MissionExecutive(mission)
    ex.start(ctx())
    ex.decide(ctx(0.0, depth=2.0))
    assert ex.status().active_task == "a"
    ex.decide(ctx(1.0, depth=2.0))
    ex.decide(ctx(1.1, depth=0.1))
    status = ex.status()
    assert status.complete and not status.failed
    assert [h[0] for h in ex.history] == ["a", "b"]
    assert ex.decide(ctx(2.0)).depth == 0.0


def test_executive_abort_on_failure():
    mission = Mission("m", [Task(TaskKind.DIVE, {"depth": 5.0}, timeout_s=1.0), Task(TaskKind.SURFACE)])
    ex = MissionExecutive(mission)
    ex.start(ctx())
    ex.decide(ctx(0.0))
    ex.decide(ctx(2.0))
    assert ex.status().failed
    assert "failed" in ex.status().message


def test_executive_skip_on_failure():
    mission = Mission("m", [Task(TaskKind.DIVE, {"depth": 5.0}, timeout_s=1.0), Task(TaskKind.SURFACE)])
    ex = MissionExecutive(mission, on_failure="skip")
    ex.start(ctx())
    ex.decide(ctx(0.0))
    ex.decide(ctx(2.0))
    assert not ex.status().failed
    assert ex.index == 1


def test_executive_hazard_override():
    ex = MissionExecutive(Mission("m", [Task(TaskKind.HOLD, {"duration": 10})]))
    ex.start(ctx())
    sp = ex.decide(ctx(0.0, depth=5.0, perception=Perception(0.0, hazards=["low_altitude"])))
    assert sp.depth == pytest.approx(4.0)
    assert ex.status().message == "hazard avoidance"


def test_executive_validation_and_empty_mission():
    with pytest.raises(ValueError):
        MissionExecutive(Mission("m"), on_failure="panic")
    ex = MissionExecutive(Mission("m"))
    ex.start(ctx())
    assert ex.status().complete


def test_hold_station_policy():
    p = HoldStationPolicy(depth=2.0)
    p.start(ctx(yaw=0.3))
    sp = p.decide(ctx())
    assert sp.depth == 2.0 and sp.heading == 0.3
    assert not p.status().complete


class EchoPolicy(AutonomyPolicy):
    name = "echo"

    def decide(self, context):
        return Setpoint(surge=0.1)

    def status(self):
        return PolicyStatus("echo")


class CountingPerception(PerceptionModule):
    def __init__(self):
        self.calls = 0

    def process(self, sensors, nav):
        self.calls += 1
        return Perception(sensors.timestamp)


def test_plugin_registration_round_trip():
    plugins.register_policy("echo_test")(lambda *a, **k: EchoPolicy())
    plugins.register_perception("count_test")(lambda **k: CountingPerception())
    try:
        assert "echo_test" in plugins.available_policies()
        assert isinstance(plugins.create_policy("echo_test"), EchoPolicy)
        assert isinstance(plugins.create_perception("count_test"), CountingPerception)
        with pytest.raises(plugins.PluginError):
            plugins.register_policy("echo_test")(lambda: EchoPolicy())
        plugins.register_policy("echo_test", replace=True)(lambda: EchoPolicy())
    finally:
        plugins.unregister("echo_test")
        plugins.unregister("count_test")
    assert "echo_test" not in plugins.available_policies()


def test_plugin_errors():
    with pytest.raises(plugins.PluginError):
        plugins.create_policy("does-not-exist")
    with pytest.raises(plugins.PluginError):
        plugins.create_perception("does-not-exist")
    plugins.register_policy("bad_test")(lambda: object())
    plugins.register_perception("bad_test")(lambda: object())
    try:
        with pytest.raises(plugins.PluginError):
            plugins.create_policy("bad_test")
        with pytest.raises(plugins.PluginError):
            plugins.create_perception("bad_test")
    finally:
        plugins.unregister("bad_test")


def test_builtin_plugins():
    assert {"executive", "hold"} <= set(plugins.available_policies())
    assert {"null", "seafloor"} <= set(plugins.available_perception())
    assert isinstance(plugins.create_policy("executive", Mission("m")), MissionExecutive)
    assert isinstance(plugins.create_perception("seafloor", hazard_altitude_m=3.0), SeafloorPerception)
