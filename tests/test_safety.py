import numpy as np
import pytest

from pi_auv.config import SafetyConfig
from pi_auv.safety.monitor import SafetyAction, SafetyMonitor, SafetyReport
from pi_auv.safety.watchdog import Watchdog
from pi_auv.types import BatteryReading, DepthReading, Event, ImuReading, LeakReading, SensorSnapshot
from tests.conftest import make_nav


def healthy(t=0.0, soc=0.9, leaking=False):
    return SensorSnapshot(
        t,
        imu=ImuReading(t, np.zeros(3), np.zeros(3), np.zeros(3)),
        depth=DepthReading(t, 0.0, 0.0),
        battery=BatteryReading(t, 16.0, 1.0, soc),
        leak=LeakReading(t, leaking),
    )


def test_nominal_is_ok():
    report = SafetyMonitor(SafetyConfig()).evaluate(healthy(), make_nav(depth=2.0))
    assert report.ok and report.events == []


def test_leak_aborts():
    report = SafetyMonitor(SafetyConfig()).evaluate(healthy(leaking=True), make_nav())
    assert report.action is SafetyAction.ABORT


@pytest.mark.parametrize("soc,action", [(0.9, SafetyAction.NONE), (0.25, SafetyAction.WARN), (0.1, SafetyAction.SURFACE)])
def test_battery_levels(soc, action):
    assert SafetyMonitor(SafetyConfig()).evaluate(healthy(soc=soc), make_nav()).action is action


def test_depth_limit():
    report = SafetyMonitor(SafetyConfig(max_depth_m=10)).evaluate(healthy(), make_nav(depth=11))
    assert report.action is SafetyAction.SURFACE


def test_low_altitude_warns():
    report = SafetyMonitor(SafetyConfig()).evaluate(healthy(), make_nav(depth=5, altitude=0.5))
    assert report.action is SafetyAction.WARN


def test_attitude_limit_warns():
    report = SafetyMonitor(SafetyConfig()).evaluate(healthy(), make_nav(roll=1.2))
    assert report.action is SafetyAction.WARN


def test_geofence():
    monitor = SafetyMonitor(SafetyConfig(geofence_radius_m=50), home=(10, 10))
    assert monitor.evaluate(healthy(), make_nav(x=40, y=10)).ok
    assert monitor.evaluate(healthy(), make_nav(x=100, y=10)).action is SafetyAction.SURFACE


def test_mission_timeout():
    monitor = SafetyMonitor(SafetyConfig(max_mission_time_s=10))
    monitor.start_mission(0.0)
    assert monitor.evaluate(healthy(5.0), make_nav()).ok
    assert monitor.evaluate(healthy(11.0), make_nav()).action is SafetyAction.SURFACE


def test_surface_action_latches_until_reset():
    monitor = SafetyMonitor(SafetyConfig(max_depth_m=10))
    monitor.evaluate(healthy(), make_nav(depth=11))
    assert monitor.evaluate(healthy(), make_nav(depth=5)).action is SafetyAction.SURFACE
    monitor.reset()
    assert monitor.evaluate(healthy(), make_nav(depth=5)).ok


def test_warnings_do_not_latch():
    monitor = SafetyMonitor(SafetyConfig())
    monitor.evaluate(healthy(soc=0.25), make_nav())
    assert monitor.evaluate(healthy(soc=0.9), make_nav()).ok


def test_sensor_loss_detected_after_limit():
    monitor = SafetyMonitor(SafetyConfig())
    monitor.missing_limit = 3
    snap = SensorSnapshot(0.0, battery=BatteryReading(0.0, 16, 1, 0.9))
    actions = [monitor.evaluate(snap, make_nav()).action for _ in range(3)]
    assert actions[:2] == [SafetyAction.NONE, SafetyAction.NONE]
    assert actions[2] is SafetyAction.SURFACE


def test_custom_rule():
    monitor = SafetyMonitor(SafetyConfig())

    def rule(sensors, nav, mon, report):
        if nav.pose.x > 5:
            report.escalate(SafetyAction.WARN, Event(sensors.timestamp, "custom", "too far east"))

    monitor.add_rule(rule)
    report = monitor.evaluate(healthy(), make_nav(x=6))
    assert report.action is SafetyAction.WARN
    assert report.events[0].message == "too far east"


def test_report_escalation_keeps_max():
    report = SafetyReport()
    report.escalate(SafetyAction.SURFACE, Event(0, "a", "x"))
    report.escalate(SafetyAction.WARN, Event(0, "a", "y"))
    assert report.action is SafetyAction.SURFACE
    assert len(report.events) == 2


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def test_watchdog_trips_once():
    clock = FakeClock()
    trips = []
    wd = Watchdog(1.0, clock, on_trip=lambda: trips.append(clock.t))
    assert wd.check()
    wd.kick()
    clock.t = 0.5
    assert wd.check()
    clock.t = 2.0
    assert not wd.check()
    assert not wd.check()
    assert trips == [2.0] and wd.trip_count == 1
    wd.reset()
    assert wd.check() and not wd.tripped


def test_watchdog_validation():
    with pytest.raises(ValueError):
        Watchdog(0, FakeClock())
