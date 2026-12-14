"""Run one CC3 strategy against a fresh CrowdNav simulation."""

import argparse
import math
import os
import time

import requests

from UPISAS.exemplars.crowdnav import CrowdNav
from UPISAS.strategies.cc3_strategy import CC3Strategy


FINAL_STEP = 10_000
POLL_INTERVAL = 0.03
STALL_TIMEOUT = 120


def baseline_adapter():
    """The course baseline, imported only on request: the course checkout need not contain it."""
    from UPISAS.strategies.cc3_baseline import CC3Baseline

    class BaselineAdapter(CC3Baseline):
        """Run the course baseline with the same HTTP timeouts as the SAC strategy."""

        def __init__(self, exemplar):
            super().__init__(exemplar)
            self.command_pending = False

        def monitor(self, **kwargs):
            snapshot = self.exemplar.snapshot()
            for key in ("car_stats", "configs"):
                self.knowledge.monitored_data[key] = [snapshot[key]]

        def analyze(self):
            return not self.command_pending and super().analyze()

        def plan(self):
            self.command_pending = super().plan()
            return self.command_pending

        def execute(self):
            if self.command_pending:
                # Retry with the latest settings, including the scenario's car target.
                payload = dict(self.knowledge.monitored_data["configs"][-1])
                for key in ("re_route_every_ticks", "freshness_cut_off_value"):
                    payload[key] = self.knowledge.plan_data[key]
                self.exemplar.apply(payload)
                self.command_pending = False

    return BaselineAdapter


def run(strategy):
    first_step = strategy.exemplar.start_run()["car_stats"]["step"]
    last_step = None
    last_trips = 0
    last_progress = time.monotonic()

    while True:
        try:
            if strategy.monitor() is False:
                raise RuntimeError("Monitoring snapshot unavailable")
            stats = strategy.knowledge.monitored_data["car_stats"][-1]
            step = stats["step"]
            trips = stats["total_trips"]
            overhead = stats["total_trip_overhead_average"]
            if (type(trips) is not int or trips < 0 or type(overhead) not in (int, float)
                    or not math.isfinite(overhead) or overhead < 0):
                raise ValueError("Invalid trip statistics")

            if step < first_step or (last_step is not None and step < last_step) or trips < last_trips:
                print("Run stopped: CrowdNav reset during the run.", flush=True)
                return 1
            if step >= FINAL_STEP:
                print(f"Finished at step {step}: {trips} completed trips, "
                      f"published mean overhead = {overhead if trips else None}", flush=True)
                return 0
            if step != last_step:
                last_step, last_trips = step, trips
                last_progress = time.monotonic()
                if strategy.analyze():
                    strategy.plan()
                strategy.execute()
        except (requests.RequestException, RuntimeError, ValueError, KeyError) as exc:
            print(f"Monitoring/adaptation failed; retrying: {exc}", flush=True)

        if time.monotonic() - last_progress > STALL_TIMEOUT:
            raise TimeoutError(
                f"CrowdNav monitoring made no progress for {STALL_TIMEOUT} seconds"
            )
        time.sleep(POLL_INTERVAL)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strategy", choices=("cc3", "baseline"), default="cc3",
                        help="Strategy to run (default: cc3).")
    args = parser.parse_args(argv)

    try:
        exemplar = CrowdNav(os.environ.get("CROWDNAV_ENDPOINT", "http://localhost:8080"))
        strategy_class = CC3Strategy if args.strategy == "cc3" else baseline_adapter()
        return run(strategy_class(exemplar))
    except (OSError, ImportError, RuntimeError, ValueError, KeyError) as exc:
        print(f"Run stopped: {exc}", flush=True)
        return 1
    except KeyboardInterrupt:
        print("Interrupted.", flush=True)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
