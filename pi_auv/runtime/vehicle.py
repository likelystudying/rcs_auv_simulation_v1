"""On-vehicle software: the code that would run on the Raspberry Pi.

``Vehicle`` only talks to hardware through the HAL interfaces, so the same
class drives either mock devices (simulation) or real drivers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from pi_auv.autonomy.interfaces import AutonomyContext, AutonomyPolicy, Perception, PerceptionModule
from pi_auv.autonomy.perception import NullPerception
from pi_auv.comms.protocol import Command, CommandKind, CommandQueue
from pi_auv.config import VehicleConfig
from pi_auv.control.allocator import ThrustAllocator
from pi_auv.control.autopilot import Autopilot
from pi_auv.hal.interfaces import DeviceError
from pi_auv.hal.registry import DeviceRegistry
from pi_auv.navigation.estimator import DeadReckoningEstimator, Estimator
from pi_auv.runtime.state_machine import ModeStateMachine, Transition
from pi_auv.safety.monitor import SafetyAction, SafetyMonitor
from pi_auv.safety.watchdog import Watchdog
from pi_auv.telemetry.recorder import EventLog, TelemetryFrame, TelemetryRecorder
from pi_auv.types import NavState, Pose, SensorSnapshot, Setpoint, Severity, Twist, VehicleMode, Wrench

M = VehicleMode


@dataclass
class TickResult:
    time: float
    mode: VehicleMode
    nav: NavState
    setpoint: Setpoint
    wrench: Wrench
    commands: list[float] = field(default_factory=list)
    safety: SafetyAction = SafetyAction.NONE


class Vehicle:
    def __init__(
        self,
        config: VehicleConfig,
        devices: DeviceRegistry,
        clock: Callable[[], float],
        estimator: Estimator | None = None,
        perception: PerceptionModule | None = None,
        policy: AutonomyPolicy | None = None,
    ) -> None:
        self.config = config
        self.devices = devices
        self.clock = clock
        self.estimator = estimator or DeadReckoningEstimator(config.hull)
        self.perception = perception or NullPerception()
        self.policy = policy
        self.autopilot = Autopilot(config.control, config.safety)
        self.allocator = ThrustAllocator(config.thrusters)
        self.safety = SafetyMonitor(config.safety)
        self.modes = ModeStateMachine()
        self.events = EventLog()
        self.telemetry = TelemetryRecorder()
        self.commands = CommandQueue()
        self.watchdog = Watchdog(config.safety.watchdog_timeout_s, clock)
        self.manual_setpoint = Setpoint()
        self.last_wrench = Wrench()
        self.last_nav = NavState(0.0, Pose(), Twist(), 0.0)
        self.last_perception = Perception(0.0)
        self.last_sensors = SensorSnapshot(0.0)
        self.mission_start: float | None = None
        self.blackboard: dict[str, object] = {}
        self.truth_hook: Callable[[], Pose] | None = None
        self.modes.add_listener(self._on_transition)
        self.modes.add_guard(M.ARMED, self._arm_guard)
        self.modes.add_guard(M.MISSION, self._mission_guard)
        self._thruster_order = {t.name: i for i, t in enumerate(config.thrusters)}

    def _on_transition(self, transition: Transition) -> None:
        self.events.log(transition.time, "modes", f"{transition.source.value} -> {transition.target.value}", Severity.INFO, reason=transition.reason)

    def _arm_guard(self) -> str | None:
        unhealthy = [d.name for d in self.devices if not d.healthy]
        if unhealthy:
            return f"unhealthy devices: {unhealthy}"
        if self.last_sensors.leak is not None and self.last_sensors.leak.leaking:
            return "leak detected"
        return None

    def _mission_guard(self) -> str | None:
        return None if self.policy is not None else "no autonomy policy loaded"

    @property
    def mode(self) -> VehicleMode:
        return self.modes.mode

    def boot(self) -> list[str]:
        failed = self.devices.open_all()
        now = self.clock()
        for name in failed:
            self.events.log(now, "hal", f"device {name} failed to open", Severity.CRITICAL)
        depth = self.devices.depth
        if depth is not None and depth.healthy:
            depth.zero()
        self.modes.transition(M.IDLE, now, "boot complete")
        self.watchdog.reset()
        return failed

    def shutdown(self) -> None:
        self.devices.close_all()
        if self.mode is M.SHUTDOWN:
            return
        now = self.clock()
        if self.mode not in (M.IDLE, M.ABORT, M.BOOT):
            self.modes.transition(M.ABORT, now, "shutdown requested while active")
        self.modes.transition(M.SHUTDOWN, now, "shutdown")

    def arm(self) -> bool:
        return self.modes.try_transition(M.ARMED, self.clock(), "operator")

    def disarm(self) -> bool:
        ok = self.modes.try_transition(M.IDLE, self.clock(), "operator")
        if ok:
            self.devices.stop_thrusters()
        return ok

    def start_mission(self) -> bool:
        now = self.clock()
        if not self.modes.try_transition(M.MISSION, now, "operator"):
            return False
        assert self.policy is not None
        self.mission_start = now
        self.safety.start_mission(now)
        self.autopilot.reset()
        self.perception.reset()
        self.policy.start(self._context(now))
        return True

    def handle_command(self, command: Command) -> bool:
        kind = command.kind
        now = self.clock()
        if kind is CommandKind.ARM:
            return self.arm()
        if kind is CommandKind.DISARM:
            return self.disarm()
        if kind is CommandKind.START_MISSION:
            return self.start_mission()
        if kind is CommandKind.ABORT:
            return self.modes.try_transition(M.ABORT, now, "operator abort")
        if kind is CommandKind.SURFACE:
            return self.modes.try_transition(M.SURFACING, now, "operator surface")
        if kind is CommandKind.MANUAL:
            a = command.args
            self.manual_setpoint = Setpoint(surge=float(a.get("surge", 0.0)), heading=a.get("heading"), depth=a.get("depth"), yaw_rate=a.get("yaw_rate"))
            if self.mode is not M.MANUAL:
                return self.modes.try_transition(M.MANUAL, now, "operator manual")
            return True
        if kind is CommandKind.PING:
            self.events.log(now, "comms", "ping")
            return True
        if kind is CommandKind.SET_PARAM:
            self.blackboard[str(command.args["name"])] = command.args["value"]
            return True
        return False

    def read_sensors(self) -> SensorSnapshot:
        snapshot = SensorSnapshot(self.clock())
        reads = {
            "imu": self.devices.imu,
            "depth": self.devices.depth,
            "battery": self.devices.battery,
            "sonar": self.devices.sonar,
            "leak": self.devices.leak,
        }
        for field_name, device in reads.items():
            if device is None or not device.healthy:
                continue
            try:
                setattr(snapshot, field_name, device.read())  # type: ignore[attr-defined]
            except DeviceError as exc:
                self.events.log(snapshot.timestamp, "hal", str(exc), Severity.WARNING, device=device.name)
        return snapshot

    def _context(self, now: float) -> AutonomyContext:
        soc = self.last_sensors.battery.state_of_charge if self.last_sensors.battery else None
        elapsed = now - self.mission_start if self.mission_start is not None else 0.0
        return AutonomyContext(now, self.last_nav, self.last_perception, elapsed, soc, self.blackboard)

    def _apply_safety(self, action: SafetyAction, now: float) -> None:
        if action is SafetyAction.ABORT and self.mode not in (M.ABORT, M.IDLE, M.SHUTDOWN, M.BOOT):
            self.modes.try_transition(M.ABORT, now, "safety abort")
        elif action is SafetyAction.SURFACE and self.mode in (M.MISSION, M.MANUAL, M.ARMED):
            self.modes.try_transition(M.SURFACING, now, "safety surface")

    def _select_setpoint(self, now: float) -> Setpoint:
        mode = self.mode
        if mode is M.MISSION and self.policy is not None:
            setpoint = self.policy.decide(self._context(now))
            status = self.policy.status()
            if status.failed:
                self.events.log(now, "autonomy", status.message or "mission failed", Severity.CRITICAL)
                self.modes.try_transition(M.SURFACING, now, "mission failed")
            elif status.complete:
                self.events.log(now, "autonomy", "mission complete")
                self.modes.try_transition(M.SURFACING, now, "mission complete")
            return setpoint
        if mode is M.MANUAL:
            return self.manual_setpoint
        if mode is M.SURFACING:
            return Setpoint(depth=0.0, heading=self.last_nav.pose.yaw)
        return Setpoint()

    def _drive(self, setpoint: Setpoint, dt: float) -> tuple[Wrench, list[float]]:
        if not self.modes.thrusters_enabled:
            self.devices.stop_thrusters()
            self.autopilot.reset()
            return Wrench(), [0.0] * len(self.allocator.thrusters)
        wrench = self.autopilot.compute(setpoint, self.last_nav, dt)
        commands = self.allocator.allocate(wrench)
        for thruster in self.devices.thrusters:
            index = self._thruster_order.get(thruster.name)
            if index is None or not thruster.healthy:
                continue
            try:
                thruster.set_command(commands[index])
            except DeviceError as exc:
                self.events.log(self.clock(), "hal", str(exc), Severity.CRITICAL, device=thruster.name)
        return wrench, commands

    def tick(self, dt: float) -> TickResult:
        now = self.clock()
        while (command := self.commands.pop()) is not None:
            if not self.handle_command(command):
                self.events.log(now, "comms", f"command {command.kind.value} rejected in {self.mode.value}", Severity.WARNING)
        sensors = self.read_sensors()
        self.last_sensors = sensors
        self.last_nav = self.estimator.update(sensors, self.last_wrench, dt)
        report = self.safety.evaluate(sensors, self.last_nav)
        self.events.extend(report.events)
        self._apply_safety(report.action, now)
        self.last_perception = self.perception.process(sensors, self.last_nav)
        setpoint = self._select_setpoint(now)
        if self.mode is M.SURFACING and self.last_nav.depth < 0.3 and self.modes.time_in_mode(now) > 1.0:
            self.modes.try_transition(M.ARMED, now, "surfaced")
        wrench, commands = self._drive(setpoint, dt)
        self.last_wrench = wrench
        self.watchdog.kick()
        self._record(now, setpoint)
        return TickResult(now, self.mode, self.last_nav, setpoint, wrench, commands, report.action)

    def _record(self, now: float, setpoint: Setpoint) -> None:
        nav = self.last_nav
        truth = self.truth_hook() if self.truth_hook else None
        soc = self.last_sensors.battery.state_of_charge if self.last_sensors.battery else None
        task = self.policy.status().active_task if self.policy is not None and self.mode is M.MISSION else None
        self.telemetry.record(
            TelemetryFrame(
                now, self.mode.value, nav.pose.x, nav.pose.y, nav.depth, nav.pose.roll, nav.pose.pitch, nav.pose.yaw,
                nav.velocity.u, nav.altitude, soc, setpoint.depth, setpoint.heading, setpoint.surge,
                truth.x if truth else None, truth.y if truth else None, truth.z if truth else None, task,
            )
        )
