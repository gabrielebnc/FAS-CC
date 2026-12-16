"""Paired evaluation: run strategies ("arms") on the same scenario and seeds and record both CC3 metrics.

Arms:
    baseline               the course CC3 baseline file, unmodified (--baseline-file)
    sac:LABEL@MODEL.json   the deployed CC3Strategy (UPISAS/strategies/cc3_strategy.py) with that model
    static:re=90,fresh=1000,sigma=0.0
                           one fixed configuration, sent at the first monitored step

    python evaluate.py --arm baseline --arm sac:shipped@../models/cc3_sac.json --scenario cc3-test \\
        --seeds 2007-2011 --parallel 6 --output experiments/eval --crowdnav-dir $CROWDNAV_DIR \\
        --baseline-file cc3_baseline.py --upisas-repo /path/to/UPISAS

Each run goes to <output>/<scenario>/<arm>/seed-<seed>/ and its metrics are appended to <output>/results.jsonl.
Runs that already have a summary are skipped, so an interrupted evaluation resumes (delete partial run folders).
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
import os
from pathlib import Path
import re
import statistics
import sys
import threading
import time
import subprocess

import requests

from environment import DEFAULTS, DockerRun, summarize

FINAL_STEP = 10_000
SHORT_NAMES = dict(re="re_route_every_ticks", fresh="freshness_cut_off_value", expl="exploration_percentage",
                   sigma="route_random_sigma", speed="max_speed_and_length_factor",
                   edgedur="average_edge_duration_factor", fupdate="freshness_update_factor",
                   influence="edge_average_influence")
REPOSITORY = Path(__file__).resolve().parent.parent
results_lock = threading.Lock()


class Reset(Exception):
    """CrowdNav restarted during a run: the run is invalid."""


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class Static:
    """Fixed configuration applied at simulator startup."""

    def __init__(self, exemplar, arm):
        self.knobs = self.parse_knobs(arm)

    @staticmethod
    def parse_knobs(arm):
        return {
            SHORT_NAMES[key]: float(value) if "." in value else int(value)
            for key, value in (
                item.split("=")
                for item in arm.removeprefix("static:").split(",")
            )
        }

    def step(self, snapshot):
        pass


class Baseline:
    """The course baseline's own analysis and planning; only monitoring goes through our exemplar."""

    def __init__(self, exemplar, baseline_class):
        self.strategy = baseline_class(exemplar)

    def step(self, snapshot):
        for key in ("car_stats", "configs"):
            self.strategy.knowledge.monitored_data[key] = [snapshot[key]]
        if self.strategy.analyze() and self.strategy.plan():
            self.strategy.exemplar.apply(self.strategy.knowledge.plan_data)


class Deployed:
    """The deployed CC3 strategy, unmodified, with the given model."""

    def __init__(self, exemplar, strategy_class, model):
        self.strategy = strategy_class(exemplar, model=model)

        if self.strategy.actor is None:
            raise RuntimeError(
                f"Evaluation requires a compatible SAC model: {model}"
            )

    def step(self, snapshot):
        if not self.strategy.monitor(snapshot=snapshot):
            return

        if self.strategy.analyze():
            self.strategy.plan()

        self.strategy.execute()


def label(arm):
    """Folder and results name: `sac:LABEL@MODEL.json` becomes sac-LABEL."""
    return "sac-" + arm[4:].partition("@")[0] if arm.startswith("sac:") else arm


def drive(arm, exemplar, options):
    """The challenge loop: act on every new simulation step until step 10,000."""
    if arm == "baseline":
        policy = Baseline(exemplar, options["baseline_class"])
    elif arm.startswith("sac:"):
        model_path = arm.partition("@")[2]
        model_data = json.loads(Path(model_path).read_text())

        strategy_class = (
            options["strategy_class_v1"]
            if len(model_data["features"]) == 7
            else options["strategy_class"]
        )

        policy = Deployed(exemplar, strategy_class, model_path)
    elif arm.startswith("static:"):
        policy = Static(exemplar, arm)
    else:
        raise ValueError(f"Unknown arm {arm}")
    first_step = exemplar.start_run()["car_stats"]["step"]
    last_step, last_progress = None, time.monotonic()
    last_reported = -1
    while True:
        try:
            snapshot = exemplar.snapshot()
            step = snapshot["car_stats"]["step"]
            if step < first_step or (last_step is not None and step < last_step):
                raise Reset("CrowdNav reset during the run")
            if step >= FINAL_STEP:
                return
            if step != last_step:
                last_step, last_progress = step, time.monotonic()

                if step // 1000 > last_reported:
                    last_reported = step // 1000
                    print(
                        f"[{arm}] Progress: {step}/{FINAL_STEP} "
                        f"({100 * step / FINAL_STEP:.1f}%)",
                        flush=True
                    )

                policy.step(snapshot)
        except (requests.RequestException, RuntimeError, ValueError, KeyError) as exc:
            print(f"[{arm}] retrying after: {exc}", flush=True)
        if time.monotonic() - last_progress > 180:
            raise TimeoutError("No simulation progress for 180 seconds")
        time.sleep(0.03)


def run_one(arm, seed, options):
    directory = options["output"] / options["scenario_name"] / re.sub(r"[^\w=.,-]+", "_", label(arm)) / f"seed-{seed}"
    if (directory / "summary.json").exists():
        return
    
    initial = dict(DEFAULTS)

    if arm.startswith("static:"):
        initial.update(Static.parse_knobs(arm))

    run = DockerRun(directory, seed, FINAL_STEP, options["crowdnav_dir"], options["crowdnav_image"],
                    options["api_image"], initial=initial, scenario=options["scenario"], protect_population=(options["release_checkout"] is None))

    try:
        run.start().close()

        release_checkout = options["release_checkout"]

        if release_checkout is not None:
            env = dict(os.environ)
            env["CROWDNAV_ENDPOINT"] = run.endpoint

            strategy = "baseline" if arm == "baseline" else "cc3"

            with (directory / "strategy.log").open("w") as log:
                subprocess.run(
                    [
                        sys.executable,
                        "-u",
                        str(release_checkout / "run_challenge.py"),
                        "--strategy",
                        strategy
                    ],
                    cwd=release_checkout,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=1200,
                    check=True
                )
        else:
            exemplar = options["exemplar_class"](run.endpoint)
            drive(arm, exemplar, options)

        result = run.wait_finished()

        if arm.startswith("static:"):
            expected = Static.parse_knobs(arm)

            if not result["configs"]:
                raise RuntimeError("Missing configuration history")

            for entry in result["configs"]:
                actual = entry["configuration"]

                for key, value in expected.items():
                    if actual[key] != value:
                        raise RuntimeError(
                            f"Static configuration mismatch at "
                            f"tick {entry['step']}: "
                            f"{key}={actual[key]}, expected {value}"
                        )

        summary = summarize(directory, strict=options["release_checkout"] is not None)

    finally:
        run.close()

    row = dict(
        arm=label(arm),
        seed=seed,
        scenario=options["scenario_name"],
        median=summary["median_overhead"],
        mean=summary["mean_overhead"],
        routes=summary["routes"],
        trips=summary["trip_count"],
        p95=summary["p95_overhead"],
        teleports=summary["teleports"],
        routing_duration=summary.get("median_routing_duration"),
        routing_duration_full=summary.get("median_routing_duration_full"),
        mean_routing_duration=summary.get("mean_routing_duration"),
        population_violations=summary.get("population_violations", 0)
    )

    with results_lock, (options["output"] / "results.jsonl").open("a") as results:
        results.write(json.dumps(row) + "\n")

    print(f"[{arm} seed {seed}] median {row['median']:.3f} routes {row['routes']}", flush=True)

def seed_range(text):
    low, _, high = text.partition("-")
    return list(range(int(low), int(high or low) + 1))


def report(output):
    rows = [
        json.loads(line)
        for line in
        (output / "results.jsonl").read_text().splitlines()
    ]

    print(
        f"{'Scenario':32s} {'Arm':12s} {'Seed':>5s} "
        f"{'Overhead':>9s} {'Routing':>8s} "
        f"{'Routes':>8s} {'Trips':>6s}"
    )

    for row in sorted(
        rows,
        key=lambda r: (r["scenario"], r["seed"], r["arm"])
    ):
        routing = row.get("routing_duration")
        routing = (
            f"{routing:.2f}"
            if routing is not None else "N/A"
        )

        print(
            f"{row['scenario']:32s} "
            f"{row['arm']:12s} "
            f"{row['seed']:5d} "
            f"{row['median']:9.4f} "
            f"{routing:>8s} "
            f"{row['routes']:8d} "
            f"{row['trips']:6d}"
        )

    print("\nCC3 SCENARIO EVALUATION")
    print("=" * 90)

    for scenario in sorted({r["scenario"] for r in rows}):
        scenario_rows = [
            r for r in rows if r["scenario"] == scenario
        ]

        baseline = {
            r["seed"]: r
            for r in scenario_rows
            if r["arm"] == "baseline"
        }

        arms = sorted({
            r["arm"] for r in scenario_rows
            if r["arm"] != "baseline"
        })

        print(f"\nScenario: {scenario}")

        for arm in arms:
            candidate = {
                r["seed"]: r
                for r in scenario_rows
                if r["arm"] == arm
            }

            seeds = sorted(baseline.keys() & candidate.keys())

            if not seeds:
                print(f"{arm}: No paired baseline results")
                continue

            base_overhead = statistics.mean(
                baseline[s]["median"] for s in seeds
            )
            base_routes = statistics.mean(
                baseline[s]["routes"] for s in seeds
            )

            overhead = statistics.mean(
                candidate[s]["median"] for s in seeds
            )
            routes = statistics.mean(
                candidate[s]["routes"] for s in seeds
            )

            overhead_gain = 100 * (
                1 - overhead / base_overhead
            )
            route_gain = 100 * (
                1 - routes / base_routes
            )

            beats_baseline = (
                overhead < base_overhead
                and routes < base_routes
            )

            if len(seeds) < 5:
                status = (
                    "PRELIMINARY PASS" if beats_baseline
                    else "PRELIMINARY FAIL"
                )
            else:
                status = (
                    "PASS" if beats_baseline else "FAIL"
                )

            print(
                f"{arm:20s} "
                f"Runs={len(seeds):2d} | "
                f"Overhead={overhead:.4f} "
                f"({overhead_gain:+.2f}% improvement) | "
                f"Routes={routes:.0f} "
                f"({route_gain:+.2f}% improvement) | "
                f"{status}"
            )

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arm", action="append", required=True)
    parser.add_argument("--scenario", default="cc3-test", help="a name in scenarios.py or a JSON file of events")
    parser.add_argument("--seeds", type=seed_range, default=seed_range("2001-2005"))
    parser.add_argument("--parallel", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--crowdnav-dir", type=Path, default=os.environ.get("CROWDNAV_DIR"))
    parser.add_argument("--crowdnav-image", default="crowdnav-sac/simulation:local")
    parser.add_argument("--api-image", default="crowdnav-sac/api:local")
    parser.add_argument("--baseline-file", type=Path, help="the course cc3_baseline.py (for the baseline arm)")
    parser.add_argument("--upisas-repo", type=Path, help="the course UPISAS checkout (provides UPISAS.strategy)")
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--release-checkout", type=Path, help="Run the actual submission entry point")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.report_only:
        return report(args.output)
    if args.crowdnav_dir is None or args.upisas_repo is None:
        parser.error("--crowdnav-dir (or $CROWDNAV_DIR) and --upisas-repo are required")
    if args.release_checkout is not None:
        args.release_checkout = args.release_checkout.resolve()

        if not (args.release_checkout / "run_challenge.py").is_file():
            parser.error("Invalid release checkout")

        if any(a not in ("baseline", "release") for a in args.arm):
            parser.error(
                "Release evaluation supports baseline and release arms"
            )

    elif "release" in args.arm:
        parser.error("Release arm requires --release-checkout")

    sys.path.insert(0, str(args.upisas_repo))
    scenario = json.loads(Path(args.scenario).read_text()) if args.scenario.endswith(".json") else args.scenario
    options = dict(output=args.output.resolve(), scenario=scenario, scenario_name=Path(args.scenario).stem,
                   crowdnav_dir=args.crowdnav_dir, crowdnav_image=args.crowdnav_image, api_image=args.api_image,
                   exemplar_class=load_module("release_exemplar", REPOSITORY / "UPISAS/exemplars/crowdnav.py").CrowdNav)
    options["release_checkout"] = args.release_checkout
    if "baseline" in args.arm and args.release_checkout is None:
        if args.baseline_file is None:
            parser.error("the baseline arm needs --baseline-file")
        options["baseline_class"] = load_module("course_baseline", args.baseline_file).CC3Baseline
    if any(arm.startswith("sac:") for arm in args.arm):
        options["strategy_class"] = load_module(
            "release_strategy",
            REPOSITORY / "UPISAS/strategies/cc3_strategy.py"
        ).CC3Strategy

        options["strategy_class_v1"] = load_module(
            "release_strategy_v1",
            REPOSITORY / "UPISAS/strategies/cc3_strategy_v1.py"
        ).CC3Strategy
    
    jobs = [(arm, seed) for seed in args.seeds for arm in args.arm]
    with ThreadPoolExecutor(args.parallel) as pool:
        futures = [pool.submit(run_one, arm, seed, options) for arm, seed in jobs]
    failures = [future.exception() for future in futures if future.exception()]

    for failure in failures:
        print("FAILED:", repr(failure), flush=True)

    if (args.output / "results.jsonl").exists():
        report(args.output)
    else:
        print("No successful evaluation runs.", flush=True)

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
