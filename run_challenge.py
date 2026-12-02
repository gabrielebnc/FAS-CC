"""Run CC2 against externally managed CrowdNav, with optional local testing."""

import argparse
import csv
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import statistics
import subprocess
import time

import requests

from UPISAS.exemplars.crowdnav import CrowdNav


ENDPOINT = os.environ.get("CROWDNAV_ENDPOINT", "http://localhost:8080")
RUN_STEPS = 10_000
POLL_INTERVAL = 0.25
STALL_TIMEOUT = 120
LOG_EVERY_TICKS = 200
STRATEGIES = ("cc2", "baseline")
CSV_FIELDS = (
    "timestamp_utc", "strategy", "checkpoint", "run", "start_step",
    "final_step", "completed_trips", "published_mean_overhead", "wall_seconds",
)


def restart_crowdnav():
    """Restart only the local simulation; leave Kafka and the API running."""
    print("Restarting CrowdNav...", flush=True)
    subprocess.run(["docker", "restart", "crowdnav"], check=True, timeout=120)


def make_strategy(args, exemplar):
    if args.strategy == "cc2":
        # Lazy import lets us test the baseline before CC2Strategy is ready.
        from UPISAS.strategies.cc2_strategy import CC2Strategy

        if args.checkpoint is not None:
            return CC2Strategy(exemplar, checkpoint=args.checkpoint)
        return CC2Strategy(exemplar)

    from UPISAS.strategies.cc2_baseline import CC2Baseline

    class BaselineAdapter(CC2Baseline):
        """Keep the course policy intact; add bounded HTTP and command retries."""

        def __init__(self, exemplar):
            super().__init__(exemplar)
            self.command_pending = False

        def monitor(self, **kwargs):
            snapshot = self.exemplar.snapshot()
            for key in ("car_stats", "configs"):
                self.knowledge.monitored_data[key] = [snapshot[key]]
            return True

        def analyze(self):
            return not self.command_pending and super().analyze()

        def plan(self):
            self.command_pending = super().plan()
            return self.command_pending

        def execute(self):
            if not self.command_pending:
                return False

            # Refresh the other knobs, especially the scenario's population.
            payload = dict(self.knowledge.monitored_data["configs"][-1])
            for key in ("re_route_every_ticks", "freshness_cut_off_value"):
                payload[key] = self.knowledge.plan_data[key]

            response = requests.put(
                f"{self.exemplar.base_endpoint}/execute/",
                json=payload, timeout=5,
            )
            response.raise_for_status()
            result = response.json()
            if not isinstance(result, dict) or result.get("status") != "success":
                raise RuntimeError(f"CrowdNav rejected baseline command: {result}")

            self.command_pending = False
            return True

    return BaselineAdapter(exemplar)


def run_experiment(args, run_number):
    """Execute a fresh strategy instance until the absolute simulation horizon."""
    exemplar = CrowdNav(args.endpoint)
    # Check imports/model loading before restarting or starting the clock.
    strategy = make_strategy(args, exemplar)

    if args.restart:
        restart_crowdnav()

    started = time.monotonic()
    initial = exemplar.start_run(max_start_step=min(1000, args.steps - 1))
    start_step = initial["car_stats"]["step"]
    print(f"\nRun {run_number}/{args.runs}: {args.strategy} "
          f"(from step {start_step} to {args.steps})", flush=True)
    print(f"Initial configuration: {initial['configs']}", flush=True)

    last_step = None
    last_trips = None
    last_progress = time.monotonic()
    last_log_step = -LOG_EVERY_TICKS

    while True:
        try:
            if strategy.monitor(with_validation=False):
                stats = strategy.knowledge.monitored_data["car_stats"][-1]
                config = strategy.knowledge.monitored_data["configs"][-1]
                step = stats["step"]
                trips = stats["total_trips"]
                overhead = stats["total_trip_overhead_average"]

                if (type(step) is not int or step < 0 or type(trips) is not int
                        or trips < 0 or not isinstance(overhead, (int, float))
                        or not math.isfinite(overhead) or overhead < 0):
                    raise RuntimeError("Invalid monitoring statistics")

                if (step < start_step or (last_step is not None and step < last_step)
                        or (last_trips is not None and trips < last_trips)):
                    raise SimulationReset("Simulation reset during the run")

                # Never send an adaptation at or beyond the final tick.
                if step >= args.steps:
                    result = {
                        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                        "strategy": args.strategy,
                        "checkpoint": str(args.checkpoint or "default")
                        if args.strategy == "cc2" else "",
                        "run": run_number,
                        "start_step": start_step,
                        "final_step": step,
                        "completed_trips": trips,
                        "published_mean_overhead": overhead if trips else None,
                        "wall_seconds": round(time.monotonic() - started, 3),
                    }
                    print(f"Finished at step {step}: {trips} completed trips, "
                          f"published mean overhead = {result['published_mean_overhead']}",
                          flush=True)
                    return result

                if step != last_step:
                    last_step, last_trips = step, trips
                    last_progress = time.monotonic()

                    if step - last_log_step >= LOG_EVERY_TICKS:
                        print(f"Step {step}: cars={stats.get('driving_car_counter', '?')}, "
                              f"target={config.get('total_car_counter', '?')}, "
                              f"exploration={config.get('exploration_percentage', '?')}, "
                              f"rerouting={config.get('re_route_every_ticks', '?')}, "
                              f"freshness={config.get('freshness_cut_off_value', '?')}, "
                              f"mean overhead={overhead:.4f}", flush=True)
                        last_log_step = step

                    if strategy.analyze():
                        strategy.plan()

                    # Both strategies must make execute() a no-op when no command
                    # is pending. This also supports SAC confirmation/retry phases.
                    strategy.execute()

        except (requests.RequestException, RuntimeError, ValueError, KeyError) as exc:
            print(f"Monitoring/adaptation failed; retrying: {exc}", flush=True)

        if time.monotonic() - last_progress > STALL_TIMEOUT:
            raise TimeoutError("CrowdNav monitoring made no progress for 120 seconds")
        time.sleep(args.poll_interval)


class SimulationReset(Exception):
    """A reset invalidates the current measurement; do not report it as a result."""


def save_result(path, result):
    """Append one completed run, creating a header for a new CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    needs_header = not path.exists() or path.stat().st_size == 0
    if not needs_header:
        with path.open(newline="", encoding="utf-8") as stream:
            if next(csv.reader(stream), []) != list(CSV_FIELDS):
                raise ValueError(f"Existing CSV has a different header: {path}")
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        if needs_header:
            writer.writeheader()
        writer.writerow(result)


def summarize_results(results):
    print("\nExperiment summary (published mean, not grading median)")
    for result in results:
        print(f"Run {result['run']}: step {result['final_step']}, "
              f"overhead={result['published_mean_overhead']}, "
              f"trips={result['completed_trips']}")

    values = [r["published_mean_overhead"] for r in results
              if r["published_mean_overhead"] is not None]
    if values:
        print(f"Mean overhead across {len(values)} valid runs: {statistics.mean(values):.6f}")
        if len(values) > 1:
            print(f"Sample standard deviation: {statistics.stdev(values):.6f}")
    print(f"Mean completed trips: {statistics.mean(r['completed_trips'] for r in results):.2f}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strategy", choices=STRATEGIES, default="cc2")
    parser.add_argument("--restart", action="store_true", help="Restart local CrowdNav before every run.")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--steps", type=int, default=RUN_STEPS)
    parser.add_argument("--endpoint", default=ENDPOINT)
    parser.add_argument("--poll-interval", type=float, default=POLL_INTERVAL)
    parser.add_argument("--checkpoint", type=Path, help="Optional compatible SAC model for CC2.")
    parser.add_argument("--csv", type=Path, help="Append completed run results to this CSV file.")
    args = parser.parse_args(argv)

    if args.steps < 2 or args.runs < 1:
        parser.error("--steps must be at least 2 and --runs must be positive")
    if not math.isfinite(args.poll_interval) or args.poll_interval <= 0:
        parser.error("--poll-interval must be positive and finite")
    if args.runs > 1 and not args.restart:
        parser.error("Multiple runs require --restart")
    if args.checkpoint is not None and args.strategy != "cc2":
        parser.error("--checkpoint is only available for the cc2 strategy")
    if args.checkpoint is not None and not args.checkpoint.is_file():
        parser.error(f"Checkpoint not found: {args.checkpoint}")

    results = []
    try:
        for number in range(1, args.runs + 1):
            result = run_experiment(args, number)
            results.append(result)
            if args.csv is not None:
                save_result(args.csv, result)
    except (OSError, ValueError, RuntimeError, ImportError, SimulationReset,
            subprocess.SubprocessError) as exc:
        print(f"Run stopped: {exc}", flush=True)
        if results:
            summarize_results(results)
        return 1

    summarize_results(results)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Interrupted.", flush=True)
        raise SystemExit(130)
