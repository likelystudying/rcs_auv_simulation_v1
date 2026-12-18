import json

import pytest

from pi_auv.comms.protocol import Command, CommandError, CommandKind, CommandQueue, checksum, encode_status, frame, parse_command, unframe


def test_parse_simple_command():
    cmd = parse_command('{"cmd": "arm", "seq": 3}', received_at=1.5)
    assert cmd.kind is CommandKind.ARM and cmd.seq == 3 and cmd.received_at == 1.5


def test_parse_manual_args():
    cmd = parse_command('{"cmd": "manual", "surge": 0.5, "depth": 2}')
    assert cmd.args == {"surge": 0.5, "depth": 2}


@pytest.mark.parametrize(
    "line",
    [
        "not json",
        "[1, 2]",
        '{"seq": 1}',
        '{"cmd": "launch"}',
        '{"cmd": "arm", "seq": -1}',
        '{"cmd": "arm", "extra": 1}',
        '{"cmd": "manual", "surge": "fast"}',
        '{"cmd": "manual", "surge": true}',
        '{"cmd": "set_param", "name": "x"}',
    ],
)
def test_parse_rejects_bad_input(line):
    with pytest.raises(CommandError):
        parse_command(line)


def test_set_param_allows_bool():
    assert parse_command('{"cmd": "set_param", "name": "lights", "value": true}').args["value"] is True


def test_encode_round_trip():
    cmd = Command(CommandKind.MANUAL, 7, {"surge": 0.2})
    assert parse_command(cmd.encode()) == Command(CommandKind.MANUAL, 7, {"surge": 0.2})


def test_framing_and_checksum():
    body = '{"cmd":"ping"}'
    framed = frame(body)
    assert framed.endswith(checksum(body))
    assert unframe(framed) == body
    assert parse_command(framed).kind is CommandKind.PING
    with pytest.raises(CommandError):
        unframe(body + "*deadbeef")


def test_queue_drops_stale_sequence():
    q = CommandQueue()
    assert q.push(Command(CommandKind.ARM, 2))
    assert not q.push(Command(CommandKind.ARM, 2))
    assert not q.push(Command(CommandKind.ARM, 1))
    assert q.push(Command(CommandKind.PING, 0))
    assert q.push(Command(CommandKind.PING, 0))
    assert len(q) == 3 and q.rejected == 2


def test_queue_push_line_and_drain():
    q = CommandQueue()
    assert q.push_line('{"cmd":"arm","seq":1}')
    assert not q.push_line("garbage")
    assert q.rejected == 1
    assert q.pop().kind is CommandKind.ARM
    assert q.pop() is None
    q.push_line('{"cmd":"ping"}')
    assert len(q.drain()) == 1 and len(q) == 0


def test_encode_status():
    line = encode_status(1.234, "mission", 2.345, 1.0, 2.0, 0.81234, "goto")
    body = unframe(line)
    data = json.loads(body)
    assert data == {"t": 1.23, "mode": "mission", "depth": 2.35, "x": 1.0, "y": 2.0, "soc": 0.812, "task": "goto"}
    assert json.loads(unframe(encode_status(0, "idle", 0, 0, 0, None, None)))["soc"] is None
