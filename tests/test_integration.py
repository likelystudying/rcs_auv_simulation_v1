import json

import pytest

from pi_auv.autonomy.mission import Mission, Task, TaskKind, square_mission
from pi_auv.config import VehicleConfig
from pi_auv.runtime import cli
from pi_auv.runtime.simulation import Simulation
from pi_auv.sim.environment import Bathymetry
from pi_auv.types import VehicleMode as M


def test_square_mission_completes_with_dead_reckoning():
    sim = Simulation(mission=square_mission(side=10.0, depth=2.0))
    result = sim.run_mission(timeout=300.0)
    assert result.mission_complete and not result.mission_failed
    assert result.final_mode is M.ARMED
    assert result.summary["max_depth_m"] == pytest.approx(2.0, abs=0.5)
    assert result.summary["final_nav_error_m"] < 3.0
    assert sim.world.state.depth < 0.5


def test_mission_with_truth_navigation_hits_waypoints():
    mission = Mission("line", [Task(TaskKind.DIVE, {"depth": 2.0}), Task(TaskKind.GOTO, {"x": 15.0, "y": 5.0, "depth": 2.0}), Task(TaskKind.SURFACE)])
    sim = Simulation.with_truth_navigation(mission=mission)
    visited = []
    sim.tick_callbacks.append(lambda r: visited.append((sim.world.state.eta[0], sim.world.state.eta[1])))
    result = sim.run_mission(timeout=200.0)
    assert result.mission_complete
    assert min((x - 15) ** 2 + (y - 5) ** 2 for x, y in visited) ** 0.5 < 2.5


def test_task_timeout_fails_mission_and_surfaces():
    mission = Mission("slow", [Task(TaskKind.GOTO, {"x": 500.0, "y": 0.0}, timeout_s=5.0), Task(TaskKind.SURFACE)])
    sim = Simulation(mission=mission)
    result = sim.run_mission(timeout=60.0)
    assert result.mission_failed
    assert result.final_mode is M.ARMED


def test_terrain_hazard_makes_vehicle_climb():
    bathy = Bathymetry(base_depth=6.0)
    mission = Mission("deep", [Task(TaskKind.DIVE, {"depth": 5.8}, timeout_s=40.0), Task(TaskKind.SURFACE)])
    sim = Simulation(mission=mission, bathymetry=bathy)
    sim.boot()
    sim.vehicle.arm()
    sim.vehicle.start_mission()
    sim.run(30.0)
    assert sim.world.state.depth < 5.5


def test_current_does_not_prevent_completion():
    cfg = VehicleConfig()
    cfg.environment.current_ned = (0.1, 0.1, 0.0)
    mission = Mission("short", [Task(TaskKind.DIVE, {"depth": 2.0}), Task(TaskKind.GOTO, {"x": 10.0, "y": 0.0}), Task(TaskKind.SURFACE)])
    result = Simulation.with_truth_navigation(config=cfg, mission=mission).run_mission(timeout=200.0)
    assert result.mission_complete


def test_run_mission_refuses_without_policy():
    with pytest.raises(RuntimeError):
        Simulation().run_mission(1.0)


def test_cli_plan_and_plugins(tmp_path, capsys):
    path = tmp_path / "m.json"
    square_mission(side=10.0).save(path)
    assert cli.main(["plan", str(path)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["waypoints"] == 4 and out["distance_m"] == 40.0
    assert cli.main(["plugins"]) == 0
    assert "executive" in json.loads(capsys.readouterr().out)["policies"]


def test_cli_show_config(capsys):
    assert cli.main(["show-config"]) == 0
    assert json.loads(capsys.readouterr().out)["name"] == "pi-auv"


def test_cli_simulate_writes_telemetry(tmp_path, capsys):
    mission = tmp_path / "m.json"
    Mission("tiny", [Task(TaskKind.DIVE, {"depth": 1.0}), Task(TaskKind.SURFACE)]).save(mission)
    csv_path = tmp_path / "t.csv"
    code = cli.main(["simulate", "--mission", str(mission), "--truth-nav", "--timeout", "120", "--csv", str(csv_path), "--jsonl", str(tmp_path / "t.jsonl")])
    report = json.loads(capsys.readouterr().out)
    assert code == 0 and report["mission_complete"]
    assert csv_path.read_text().startswith("time,")


def test_cli_simulate_flood(capsys):
    code = cli.main(["simulate", "--timeout", "30", "--flood-at", "3"])
    report = json.loads(capsys.readouterr().out)
    assert code == 1
    assert report["final_mode"] == "abort"


def test_cli_errors(tmp_path, capsys):
    assert cli.main(["simulate", "--policy", "nope"]) == 2
    assert cli.main(["plan", str(tmp_path / "missing.json")]) == 2
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"bogus": 1}))
    assert cli.main(["show-config", "--config", str(bad)]) == 2
    assert "error" in capsys.readouterr().err


def test_example_missions_load():
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent / "examples"
    survey = Mission.load(root / "lawnmower_survey.json")
    assert len(survey.expand()) == 13
    assert Mission.load(root / "square_mission.json").name == "square"


def test_default_config_file_matches_defaults():
    from pathlib import Path

    from pi_auv.config import load

    path = Path(__file__).resolve().parent.parent / "config" / "default_vehicle.json"
    assert load(path) == VehicleConfig()
