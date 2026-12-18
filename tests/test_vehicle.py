import pytest

from pi_auv.autonomy.executive import HoldStationPolicy
from pi_auv.comms.protocol import Command, CommandKind
from pi_auv.hal.interfaces import DeviceState
from pi_auv.runtime.simulation import Simulation
from pi_auv.safety.monitor import SafetyAction
from pi_auv.types import Severity
from pi_auv.types import VehicleMode as M


def test_boot_opens_devices_and_idles(sim):
    assert sim.vehicle.mode is M.IDLE
    assert all(state == "ready" for state in sim.devices.health().values())


def test_mission_requires_policy(sim):
    assert sim.vehicle.arm()
    assert not sim.vehicle.start_mission()
    assert sim.vehicle.mode is M.ARMED


def test_arm_refused_with_faulty_device(sim):
    sim.devices.get("imu").mark_fault("test")
    assert not sim.vehicle.arm()


def test_idle_keeps_thrusters_off(sim):
    for _ in range(20):
        sim.step()
    assert all(t.command == 0.0 for t in sim.devices.thrusters)


def tick(sim):
    sim.run(sim.control_period)


def test_commands_drive_mode_changes(sim):
    v = sim.vehicle
    v.commands.push(Command(CommandKind.ARM, 1))
    tick(sim)
    assert v.mode is M.ARMED
    v.commands.push(Command(CommandKind.MANUAL, 2, {"surge": 0.5, "depth": 1.0}))
    tick(sim)
    assert v.mode is M.MANUAL
    assert v.manual_setpoint.surge == 0.5
    v.commands.push(Command(CommandKind.MANUAL, 3, {"surge": 0.2}))
    tick(sim)
    assert v.manual_setpoint.surge == 0.2
    v.commands.push(Command(CommandKind.SURFACE, 4))
    tick(sim)
    assert v.mode is M.SURFACING
    v.commands.push(Command(CommandKind.ABORT, 5))
    tick(sim)
    assert v.mode is M.ABORT


def test_rejected_command_is_logged(sim):
    sim.vehicle.commands.push(Command(CommandKind.START_MISSION, 1))
    tick(sim)
    assert any("rejected" in m for m in sim.vehicle.events.messages())


def test_ping_and_set_param(sim):
    assert sim.vehicle.handle_command(Command(CommandKind.PING))
    assert sim.vehicle.handle_command(Command(CommandKind.SET_PARAM, args={"name": "gain", "value": 2}))
    assert sim.vehicle.blackboard["gain"] == 2


def test_disarm_stops_thrusters(sim):
    v = sim.vehicle
    v.arm()
    v.handle_command(Command(CommandKind.MANUAL, args={"surge": 1.0}))
    for _ in range(10):
        sim.step()
    assert any(t.command != 0 for t in sim.devices.thrusters)
    v.commands.push(Command(CommandKind.SURFACE))
    tick(sim)
    v.modes.transition(M.ARMED, sim.world.time)
    assert v.disarm()
    assert all(t.command == 0 for t in sim.devices.thrusters)


def test_manual_mode_moves_vehicle(sim):
    v = sim.vehicle
    v.arm()
    v.handle_command(Command(CommandKind.MANUAL, args={"surge": 1.0, "heading": 0.0, "depth": 2.0}))
    sim.run(20.0)
    assert sim.world.state.eta[0] > 5.0
    assert sim.world.state.depth == pytest.approx(2.0, abs=0.5)


def test_hold_station_policy_reaches_depth():
    sim = Simulation(policy=HoldStationPolicy(depth=3.0))
    sim.boot()
    sim.vehicle.arm()
    assert sim.vehicle.start_mission()
    sim.run(30.0)
    assert sim.world.state.depth == pytest.approx(3.0, abs=0.3)
    assert abs(sim.world.state.eta[4]) < 0.2


def test_leak_triggers_abort_and_thrusters_stop():
    sim = Simulation(policy=HoldStationPolicy(depth=3.0))
    sim.boot()
    sim.vehicle.arm()
    sim.vehicle.start_mission()
    sim.world.schedule_flood(5.0)
    sim.run(8.0)
    assert sim.vehicle.mode is M.ABORT
    assert all(t.command == 0 for t in sim.devices.thrusters)
    fatal = sim.vehicle.events.filter(Severity.FATAL)
    assert fatal and fatal[0].message == "leak detected"


def test_low_battery_surfaces():
    sim = Simulation(policy=HoldStationPolicy(depth=3.0), initial_soc=0.1)
    sim.boot()
    sim.vehicle.arm()
    sim.vehicle.start_mission()
    results = []
    sim.tick_callbacks.append(results.append)
    sim.run(1.0)
    assert sim.vehicle.mode is M.SURFACING
    assert results[0].safety is SafetyAction.SURFACE


def test_dead_depth_sensor_triggers_surface():
    sim = Simulation(policy=HoldStationPolicy(depth=3.0))
    sim.boot()
    sim.vehicle.arm()
    sim.vehicle.start_mission()
    sim.faults.add("depth", "dead", 2.0)
    sim.run(4.0)
    assert sim.devices.get("depth").state is DeviceState.FAULT
    assert sim.vehicle.mode is M.SURFACING
    assert "depth sensor lost" in sim.vehicle.events.messages()


def test_shutdown_from_active_mode(sim):
    sim.vehicle.arm()
    sim.vehicle.shutdown()
    assert sim.vehicle.mode is M.SHUTDOWN
    assert set(sim.devices.health().values()) == {"closed"}
    sim.vehicle.shutdown()


def test_telemetry_recorded_with_truth(sim):
    sim.run(1.0)
    frame = sim.vehicle.telemetry.latest()
    assert frame is not None
    assert frame.true_x is not None
    assert len(sim.vehicle.telemetry) == sim.ticks
