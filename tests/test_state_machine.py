import pytest

from pi_auv.runtime.state_machine import TRANSITIONS, InvalidTransition, ModeStateMachine
from pi_auv.types import VehicleMode as M


def test_happy_path():
    sm = ModeStateMachine()
    for target in (M.IDLE, M.ARMED, M.MISSION, M.SURFACING, M.ARMED, M.IDLE, M.SHUTDOWN):
        sm.transition(target, 0.0)
    assert sm.terminal
    assert len(sm.history) == 7


def test_illegal_transition():
    sm = ModeStateMachine()
    with pytest.raises(InvalidTransition):
        sm.transition(M.MISSION, 0.0)
    assert not sm.try_transition(M.MISSION, 0.0)
    with pytest.raises(InvalidTransition, match="already"):
        sm.transition(M.BOOT, 0.0)


def test_guards_block_entry():
    sm = ModeStateMachine(M.IDLE)
    blocked = {"flag": True}
    sm.add_guard(M.ARMED, lambda: "nope" if blocked["flag"] else None)
    assert sm.blocked_reason(M.ARMED) == "nope"
    assert not sm.try_transition(M.ARMED, 0.0)
    blocked["flag"] = False
    assert sm.try_transition(M.ARMED, 0.0)


def test_listeners_and_timing():
    sm = ModeStateMachine(M.IDLE)
    seen = []
    sm.add_listener(seen.append)
    sm.transition(M.ARMED, 5.0, "go")
    assert seen[0].source is M.IDLE and seen[0].reason == "go"
    assert sm.time_in_mode(7.5) == 2.5


def test_thrusters_enabled_modes():
    assert not ModeStateMachine(M.IDLE).thrusters_enabled
    assert ModeStateMachine(M.MISSION).thrusters_enabled
    assert not ModeStateMachine(M.ABORT).thrusters_enabled


def test_every_mode_has_transition_entry():
    assert set(TRANSITIONS) == set(M)
    assert all(M.ABORT in targets for mode, targets in TRANSITIONS.items() if mode not in (M.ABORT, M.SHUTDOWN))
