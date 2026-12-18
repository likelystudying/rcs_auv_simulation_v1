# rcs_auv_simulation_v1

Repository: https://github.com/likelystudying/rcs_auv_simulation_v1
(Python package name: `pi-auv-sim`, import name: `pi_auv`)

Skeleton software stack for a small autonomous underwater vehicle (AUV) meant
to run on a Raspberry Pi. All hardware is simulated: thrusters, IMU, pressure
(depth) sensor, battery monitor, leak probes and a downward altimeter sonar are
mock devices sampling a 6-DOF physics model.

Dependencies: Python 3.10+, `numpy`. Tests need `pytest`.

```bash
pip install -e ".[dev]"
pytest
python -m pi_auv simulate --mission examples/square_mission.json
python -m pi_auv simulate --truth-nav --csv run.csv
python -m pi_auv simulate --flood-at 20        # leak -> abort
python -m pi_auv plan examples/lawnmower_survey.json
python -m pi_auv plugins
```

## Layout

| Package | Role |
|---|---|
| `pi_auv.hal` | Device interfaces (`Thruster`, `Imu`, `DepthSensor`, `BatteryMonitor`, `LeakSensor`, `Sonar`) and `DeviceRegistry` |
| `pi_auv.hal.mock` | Simulated devices, mock I2C bus, PCA9685-style PWM + ESC model, fault injection |
| `pi_auv.hal.pi` | Stubs for real Pi drivers (BNO055, Bar30, PCA9685, Ping, GPIO leak); raise until wired |
| `pi_auv.sim` | Rigid-body dynamics (RK4, drag, added mass, buoyancy, fins), ocean environment (currents, bathymetry, thermocline), `World` ground truth |
| `pi_auv.control` | PID, cascaded autopilot (surge/depth/heading/pitch), weighted pseudo-inverse thrust allocator |
| `pi_auv.navigation` | `Estimator` interface, dead reckoning (complementary attitude filter, alpha-beta depth, surge model), truth estimator |
| `pi_auv.autonomy` | Missions (JSON), behaviors, LOS guidance, lawnmower planner, `MissionExecutive`, perception modules, plugin registry |
| `pi_auv.safety` | Rule-based safety monitor (leak, battery, depth, geofence, sensor loss, timeouts) and watchdog |
| `pi_auv.telemetry` | Telemetry recorder (CSV / JSONL) and event log |
| `pi_auv.comms` | Newline-delimited JSON operator protocol with CRC framing |
| `pi_auv.runtime` | Mode state machine, `Vehicle` main loop (the on-Pi code), `Simulation` harness, CLI |

Frames: NED world frame (z down), body frame x forward / y starboard / z down.
Physics runs at `sim_dt` (100 Hz default), the vehicle loop at `control.rate_hz` (20 Hz).

## Extension points

* **Autonomy policy**: subclass `pi_auv.autonomy.interfaces.AutonomyPolicy`
  (`decide(context) -> Setpoint`, `status()`), then register it:

  ```python
  from pi_auv.autonomy import plugins

  @plugins.register_policy("my_planner")
  def build(mission, **kwargs):
      return MyPlanner(mission)
  ```

  Select it with `python -m pi_auv simulate --policy my_planner`.
* **Perception**: subclass `PerceptionModule` (`process(sensors, nav) -> Perception`),
  register with `plugins.register_perception`, combine with `CompositePerception`.
  Hazards named `low_altitude` / `near_max_depth` already trigger avoidance in the executive.
* **Navigation**: implement `pi_auv.navigation.Estimator` and pass
  `estimator_factory=` to `Simulation`.
* **Safety rules**: `SafetyMonitor.add_rule(fn)`.
* **Real hardware**: implement the HAL interfaces (see `pi_auv/hal/pi/drivers.py`)
  and build a `DeviceRegistry` from them; `Vehicle` does not know whether devices are real.
* **Fault scenarios**: `Simulation.faults.add(device, kind, start, end, magnitude)`
  with kinds `dropout`, `stuck`, `bias`, `noise`, `flood`, `dead`.

No machine-learning models are included; every module uses classical algorithms.

## License

MIT. See [LICENSE](LICENSE).
