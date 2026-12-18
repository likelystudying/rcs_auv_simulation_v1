import pytest

from pi_auv.hal.interfaces import DeviceError
from pi_auv.hal.mock.bus import EscProfile, MockI2CBus, MockPwmController


def test_i2c_scan_and_nack():
    bus = MockI2CBus()
    bus.attach(0x76)
    bus.attach(0x28)
    assert bus.scan() == [0x28, 0x76]
    with pytest.raises(DeviceError, match="NACK"):
        bus.read_byte(0x40, 0)
    bus.detach(0x28)
    assert bus.scan() == [0x76]


def test_i2c_invalid_address():
    with pytest.raises(DeviceError):
        MockI2CBus().attach(0x80)


def test_i2c_register_read_write():
    bus = MockI2CBus()
    bus.attach(0x40)
    bus.write_block(0x40, 0x10, [1, 2, 3])
    assert bus.read_block(0x40, 0x10, 3) == [1, 2, 3]
    assert bus.read_byte(0x40, 0x99) == 0
    assert bus.transactions == 7


def test_i2c_byte_range():
    bus = MockI2CBus()
    bus.attach(0x40)
    with pytest.raises(DeviceError):
        bus.write_byte(0x40, 0, 256)


def test_i2c_read_hook():
    bus = MockI2CBus()
    bus.attach(0x76)
    counter = iter(range(300, 400))
    bus.on_read(0x76, 0x00, lambda: next(counter))
    assert bus.read_byte(0x76, 0) == 300 & 0xFF
    assert bus.read_byte(0x76, 0) == 301 & 0xFF


def test_pwm_requires_enable():
    pwm = MockPwmController()
    with pytest.raises(DeviceError):
        pwm.set_pulse_us(0, 1500)
    pwm.enable()
    pwm.set_pulse_us(0, 1500)
    assert pwm.pulse_us(0) == 1500
    assert pwm.duty_cycle(0) == pytest.approx(0.075)


def test_pwm_channel_range_and_clamp():
    pwm = MockPwmController(frequency_hz=50)
    pwm.enable()
    with pytest.raises(DeviceError):
        pwm.set_pulse_us(16, 1500)
    pwm.set_pulse_us(1, 1e9)
    assert pwm.pulse_us(1) == pytest.approx(20000)


def test_pwm_disable_zeroes_outputs():
    pwm = MockPwmController()
    pwm.enable()
    pwm.set_pulse_us(3, 1700)
    pwm.disable()
    assert pwm.pulse_us(3) == 0.0


@pytest.mark.parametrize("command", [-1.0, -0.5, -0.01, 0.0, 0.01, 0.5, 1.0])
def test_esc_round_trip(command):
    esc = EscProfile()
    assert esc.to_command(esc.to_pulse(command)) == pytest.approx(command)


def test_esc_neutral_and_extremes():
    esc = EscProfile(neutral_us=1500, span_us=400, deadband_us=25)
    assert esc.to_pulse(0) == 1500
    assert esc.to_pulse(1) == 1900
    assert esc.to_pulse(-1) == 1100
    assert esc.to_pulse(5) == 1900
    assert esc.to_command(1510) == 0.0
