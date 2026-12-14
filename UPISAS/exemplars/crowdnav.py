"""Connect to the externally managed CrowdNav simulation."""

import time

import requests


class CrowdNav:
    def __init__(self, base_endpoint="http://localhost:8080"):
        self.base_endpoint = base_endpoint.rstrip("/")
        self.session = requests.Session()

    def snapshot(self):
        """Retrieve and validate the latest monitoring snapshot."""
        response = self.session.get(
            f"{self.base_endpoint}/monitor/",
            timeout=5,
        )
        response.raise_for_status()
        data = response.json()

        if not isinstance(data, dict):
            raise RuntimeError("No monitoring snapshot available")

        stats = data.get("car_stats")
        configs = data.get("configs")

        if not isinstance(stats, dict) or not isinstance(configs, dict):
            raise RuntimeError("Invalid monitoring snapshot")

        step = stats.get("step")

        if type(step) is not int or step < 0:
            raise RuntimeError("Invalid simulation step")

        return data

    def apply(self, configuration):
        """Submit a complete plan through CrowdNav's standard command endpoint."""
        response = self.session.put(f"{self.base_endpoint}/execute/", json=configuration, timeout=5)
        response.raise_for_status()
        result = response.json()
        if not isinstance(result, dict) or result.get("status") != "success":
            raise RuntimeError(f"CrowdNav rejected the command: {result}")

    def start_run(self, timeout=120, max_start_step=1000):
        """Wait for a fresh and progressing simulation."""
        deadline = time.monotonic() + timeout
        previous_step = None
        reason = "No monitoring snapshot yet"

        while time.monotonic() < deadline:
            try:
                data = self.snapshot()
                step = data["car_stats"]["step"]

                if step > max_start_step:
                    previous_step = None
                    reason = f"Waiting for a fresh run (current step: {step})"

                elif previous_step is not None and step > previous_step:
                    print(
                        f"CrowdNav ready at step {step}.",
                        flush=True,
                    )
                    return data

                else:
                    previous_step = step
                    reason = f"Waiting for simulation progress (step: {step})"

            except (requests.RequestException, ValueError, RuntimeError) as exc:
                previous_step = None
                reason = str(exc)

            print(f"Waiting for CrowdNav: {reason}", flush=True)
            time.sleep(0.03)

        raise TimeoutError(
            f"CrowdNav did not become ready at "
            f"{self.base_endpoint}: {reason}"
        )
