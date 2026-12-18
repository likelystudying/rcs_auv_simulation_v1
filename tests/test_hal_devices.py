import math

import numpy as np
import pytest

from pi_auv.config import BatteryConfig, SensorNoiseConfig
from pi_auv.hal.interfaces import DeviceError, DeviceState
from pi_auv.hal.mock.bus import MockPwmController
from pi_auv.hal.mock.devices import MockBatteryMonitor, MockDepthSensor, MockImu, MockLeakSensor, MockSonar, MockThruster
from pi_auv.hal.mock.faults import FaultInjector
from pi_auv.hal.registry import DeviceRegistry
from pi_auv.mathutil import GRAVITY

QUIET = SensorNoiseConfig(accel_std=0.0, gyro_std=0.0, gyro_bias_walk=0.0, mag_std=0.0, depth_std=0.0, sonar_std=0.0)


def test_device_lifecycle(world):
    imu = MockImu("imu", world, QUIET)
    assert imu.state is DeviceState.UNINITIALIZED
    with pytest.raises(DeviceError):
        imu.read()
    with imu:
        assert imu.healthy
        imu.read()
    assert imu.state is DeviceState.CLOSED
    with pytest.raises(DeviceError):
        imu.open()


def test_thruster_command_reaches_pwm(config):
    pwm = MockPwmController()
    t = MockThruster(config.thrusters[0], pwm, time_constant_s=0.0)
    t.open()
    t.set_command(0.5)
    assert t.command == 0.5
    assert pwm.pulse_us(config.thrusters[0].channel) > 1500
    t.step(0.01)
    assert t.thrust_newtons() == pytest.approx(0.25 * config.thrusters[0].max_thrust_n, rel=1e-6)
    assert t.current_draw() > 0


def test_thruster_reversed(config):
    cfg = config.thrusters[0]
    cfg.reversed = True
    pwm = MockPwmController()
    t = MockThruster(cfg, pwm, time_constant_s=0.0)
    t.open()
    t.set_command(0.4)
    assert t.command == pytest.approx(0.4)
    assert pwm.pulse_us(cfg.channel) < 1500


def test_thruster_lag(config):
    t = MockThruster(config.thrusters[0], MockPwmController(), time_constant_s=0.5)
    t.open()
    t.set_command(1.0)
    t.step(0.1)
    assert 0 < t.thrust_newtons() < config.thrusters[0].max_thrust_n


def test_thruster_rejects_nan_and_failure(config):
    t = MockThruster(config.thrusters[0], MockPwmController(), time_constant_s=0.0)
    t.open()
    with pytest.raises(DeviceError):
        t.set_command(float("nan"))
    t.set_command(1.0)
    t.failed = True
    t.step(0.01)
    assert t.thrust_newtons() == 0.0


def test_imu_level_reads_gravity(world):
    imu = MockImu("imu", world, QUIET)
    imu.open()
    reading = imu.read()
    assert reading.accel[2] == pytest.approx(-GRAVITY, abs=0.2)
    assert np.allclose(reading.gyro, 0.0)
    assert reading.mag[0] > 0


def test_imu_calibration_removes_offset(world):
    imu = MockImu("imu", world, QUIET)
    imu.open()
    imu.gyro_bias = np.array([0.01, -0.02, 0.03])
    imu.calibrate(10)
    assert np.allclose(imu.read().gyro, 0.0, atol=1e-9)


def test_imu_stuck_fault_repeats_reading(world):
    faults = FaultInjector()
    imu = MockImu("imu", world, SensorNoiseConfig(), faults=faults)
    imu.open()
    first = imu.read()
    faults.add("imu", "stuck", 0.0)
    assert imu.read() is first


def test_dead_fault_marks_device(world):
    faults = FaultInjector()
    faults.add("imu", "dead", 0.0)
    imu = MockImu("imu", world, QUIET, faults=faults)
    imu.open()
    with pytest.raises(DeviceError):
        imu.read()
    assert imu.state is DeviceState.FAULT
    assert imu.error_count == 1


def test_depth_sensor_tracks_depth(world):
    sensor = MockDepthSensor("depth", world, QUIET)
    sensor.open()
    sensor.zero()
    world.state.eta[2] = 5.0
    assert sensor.read().depth_m == pytest.approx(5.0, abs=1e-6)


def test_depth_bias_fault(world):
    faults = FaultInjector()
    faults.add("depth", "bias", 0.0, magnitude=1.5)
    sensor = MockDepthSensor("depth", world, QUIET, faults=faults)
    sensor.open()
    sensor.zero()
    assert sensor.read().depth_m == pytest.approx(1.5, abs=1e-6)


def test_battery_drains_with_load(world):
    battery = MockBatteryMonitor("battery", world, BatteryConfig(capacity_ah=0.01))
    battery.open()
    start = battery.read()
    world.thrusters[0].set_command(1.0)
    world.run(2.0)
    end = battery.read()
    assert end.state_of_charge < start.state_of_charge
    assert end.current > start.current
    assert end.voltage < start.voltage


def test_battery_voltage_bounds():
    cfg = BatteryConfig(cells=4)

    class Truth:
        def now(self):
            return 0.0

        def electrical_load(self):
            return 0.0

    b = MockBatteryMonitor("b", Truth(), cfg, initial_soc=1.0)
    assert b.open_circuit_voltage() == pytest.approx(16.8)
    b.soc = 0.0
    assert b.open_circuit_voltage() == pytest.approx(13.2)
    b.integrate(1.0, 0.0)
    assert b.consumed_ah == 0.0


def test_leak_sensor_world_flood(world):
    leak = MockLeakSensor("leak", world, probes=3)
    leak.open()
    assert not leak.read().leaking
    world.schedule_flood(0.05)
    world.run(0.1)
    reading = leak.read()
    assert reading.leaking
    assert reading.probe_ids == (0, 1, 2)


def test_leak_sensor_fault(world):
    faults = FaultInjector()
    faults.add("leak", "flood", 0.0)
    leak = MockLeakSensor("leak", world, faults=faults)
    leak.open()
    assert leak.read().leaking


def test_sonar_reports_altitude(world):
    sonar = MockSonar("sonar", world, QUIET)
    sonar.open()
    world.state.eta[2] = 25.0
    reading = sonar.read()
    assert reading.range_m == pytest.approx(world.config.environment.seafloor_depth_m - 25.0)
    assert 0 < reading.confidence < 1


def test_sonar_out_of_range_and_surface(world):
    sonar = MockSonar("sonar", world, QUIET)
    sonar.open()
    assert sonar.read().range_m is None
    world.state.eta[2] = 1.0
    sonar.noise = SensorNoiseConfig(sonar_std=0.0, sonar_max_range_m=5.0)
    assert sonar.read().range_m is None


def test_sonar_slant_range_with_pitch(world):
    sonar = MockSonar("sonar", world, QUIET)
    sonar.open()
    world.state.eta[2] = 25.0
    world.state.eta[4] = 0.3
    expected = (world.config.environment.seafloor_depth_m - 25.0) / math.cos(0.3)
    assert sonar.read().range_m == pytest.approx(expected)


def test_sonar_dropout_fault(world):
    faults = FaultInjector()
    faults.add("sonar", "dropout", 0.0, 1.0)
    sonar = MockSonar("sonar", world, QUIET, faults=faults)
    sonar.open()
    world.state.eta[2] = 25.0
    assert sonar.read().range_m is None
    world.time = 2.0
    assert sonar.read().range_m is not None


def test_fault_injector_validation_and_windows():
    faults = FaultInjector()
    with pytest.raises(ValueError):
        faults.add("x", "melt", 0.0)
    faults.add("x", "bias", 1.0, 2.0, magnitude=0.5)
    faults.add("x", "bias", 1.5, None, magnitude=0.25)
    assert faults.magnitude("x", "bias", 0.5) == 0.0
    assert faults.magnitude("x", "bias", 1.6) == pytest.approx(0.75)
    assert faults.magnitude("x", "bias", 3.0) == pytest.approx(0.25)
    faults.clear()
    assert not faults.has("x", "bias", 1.6)


def test_registry_lookup_and_health(world):
    reg = DeviceRegistry()
    for t in world.thrusters:
        reg.add(t)
    reg.add(MockImu("imu", world, QUIET))
    assert len(reg) == 5
    assert "imu" in reg
    assert reg.imu is reg.get("imu")
    assert reg.depth is None
    assert len(reg.thrusters) == 4
    with pytest.raises(DeviceError):
        reg.add(MockImu("imu", world, QUIET))
    with pytest.raises(DeviceError):
        reg.get("nope")
    assert reg.open_all() == []
    assert set(reg.health().values()) == {"ready"}
    reg.close_all()
    assert set(reg.health().values()) == {"closed"}


def test_registry_records_open_failures():
    from pi_auv.hal.pi import Bno055Imu

    reg = DeviceRegistry()
    reg.add(Bno055Imu("real_imu"))
    assert reg.open_all() == ["real_imu"]
    assert reg.get("real_imu").state is DeviceState.FAULT


def test_is_raspberry_pi(tmp_path):
    from pi_auv.hal.pi import is_raspberry_pi

    model = tmp_path / "model"
    model.write_text("Raspberry Pi 5 Model B Rev 1.0")
    assert is_raspberry_pi(str(model))
    assert not is_raspberry_pi(str(tmp_path / "missing"))


def test_noise_fault_increases_spread(world):
    faults = FaultInjector()
    sensor = MockDepthSensor("depth", world, QUIET, rng=np.random.default_rng(2), faults=faults)
    sensor.open()
    sensor.zero()
    clean = [sensor.read().depth_m for _ in range(50)]
    faults.add("depth", "noise", 0.0, magnitude=0.5)
    noisy = [sensor.read().depth_m for _ in range(50)]
    assert np.std(clean) == pytest.approx(0.0, abs=1e-9)
    assert np.std(noisy) > 0.2
