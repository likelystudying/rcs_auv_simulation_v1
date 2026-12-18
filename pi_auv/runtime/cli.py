"""Command line entry point: ``pi-auv simulate --mission mission.json``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from pi_auv.autonomy import plugins
from pi_auv.autonomy.mission import Mission, square_mission
from pi_auv.config import ConfigError, VehicleConfig, load
from pi_auv.runtime.simulation import Simulation


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pi-auv", description="Simulated Raspberry Pi AUV")
    sub = parser.add_subparsers(dest="command", required=True)

    sim = sub.add_parser("simulate", help="run a mission in simulation")
    sim.add_argument("--config", type=Path, help="vehicle config JSON")
    sim.add_argument("--mission", type=Path, help="mission JSON (default: built-in square)")
    sim.add_argument("--policy", default="executive", help="autonomy policy plugin name")
    sim.add_argument("--timeout", type=float, default=600.0)
    sim.add_argument("--truth-nav", action="store_true", help="use ground-truth navigation")
    sim.add_argument("--csv", type=Path, help="write telemetry CSV")
    sim.add_argument("--jsonl", type=Path, help="write telemetry JSON Lines")
    sim.add_argument("--flood-at", type=float, help="inject a hull leak at this time (s)")

    show = sub.add_parser("show-config", help="print the effective config")
    show.add_argument("--config", type=Path)

    plan = sub.add_parser("plan", help="print mission statistics")
    plan.add_argument("mission", type=Path)

    sub.add_parser("plugins", help="list available autonomy plugins")
    return parser


def _load_config(path: Path | None) -> VehicleConfig:
    return load(path) if path else VehicleConfig()


def cmd_simulate(args: argparse.Namespace) -> int:
    config = _load_config(args.config)
    mission = Mission.load(args.mission) if args.mission else square_mission()
    policy = plugins.create_policy(args.policy, mission)
    if args.truth_nav:
        sim = Simulation.with_truth_navigation(config=config, policy=policy)
    else:
        sim = Simulation(config=config, policy=policy)
    if args.flood_at is not None:
        sim.world.schedule_flood(args.flood_at)
    result = sim.run_mission(args.timeout)
    if args.csv:
        sim.vehicle.telemetry.write_csv(args.csv)
    if args.jsonl:
        sim.vehicle.telemetry.write_jsonl(args.jsonl)
    report = {
        "final_mode": result.final_mode.value,
        "duration_s": round(result.duration, 2),
        "mission_complete": result.mission_complete,
        "mission_failed": result.mission_failed,
        "summary": {k: round(v, 3) for k, v in result.summary.items()},
        "events": [f"{e.timestamp:7.2f} [{e.source}] {e.message}" for e in sim.vehicle.events.events],
    }
    print(json.dumps(report, indent=2))
    return 0 if result.mission_complete else 1


def cmd_show_config(args: argparse.Namespace) -> int:
    print(_load_config(args.config).to_json())
    return 0


def cmd_plan(args: argparse.Namespace) -> int:
    mission = Mission.load(args.mission)
    expanded = mission.expand()
    print(json.dumps({
        "name": mission.name,
        "tasks": len(mission),
        "expanded_tasks": len(expanded),
        "waypoints": len(mission.waypoints()),
        "distance_m": round(mission.estimated_distance(), 1),
        "duration_s": round(mission.estimated_duration(), 1),
    }, indent=2))
    return 0


def cmd_plugins(args: argparse.Namespace) -> int:
    print(json.dumps({"policies": plugins.available_policies(), "perception": plugins.available_perception()}, indent=2))
    return 0


COMMANDS = {
    "simulate": cmd_simulate,
    "show-config": cmd_show_config,
    "plan": cmd_plan,
    "plugins": cmd_plugins,
}


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return COMMANDS[args.command](args)
    except (ConfigError, plugins.PluginError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
