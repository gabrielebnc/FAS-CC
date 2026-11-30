"""HTTP access to CrowdNav. The caller owns the simulator's lifecycle."""

import requests


class CrowdNav:
    def __init__(self, base_endpoint="http://localhost:8080"):
        self.base_endpoint = base_endpoint.rstrip("/")
        self.session = requests.Session()

    def snapshot(self):
        response = self.session.get(f"{self.base_endpoint}/monitor/", timeout=5)
        response.raise_for_status()
        data = response.json()
        if data is None:
            return None  # The API can be ready before the first Kafka snapshot.
        if not isinstance(data, dict) or not all(
            isinstance(data.get(key), dict) for key in ("car_stats", "configs")
        ):
            raise ValueError("Malformed CrowdNav monitoring snapshot")
        return data

    def apply(self, configuration):
        # The upstream schema incorrectly limits edge_average_influence to 1.
        # The strategy validates its routing knobs before submitting them.
        response = self.session.put(
            f"{self.base_endpoint}/execute/", json=configuration, timeout=5,
        )
        response.raise_for_status()
        result = response.json()
        if not isinstance(result, dict) or result.get("status") != "success":
            raise RuntimeError(f"CrowdNav did not accept the command: {result}")

    def trip_overheads(self, run_id, start_count, end_count):
        if start_count == end_count:
            return []
        response = self.session.get(
            f"{self.base_endpoint}/monitor/trips",
            params=dict(run_id=run_id, start_count=start_count, end_count=end_count), timeout=5)
        if response.status_code in (404, 410):
            raise RuntimeError("Exact trip window unavailable; use the trip-enabled CrowdNav API")
        response.raise_for_status()
        data = response.json()
        if (not isinstance(data, dict) or data.get("run_id") != run_id
                or data.get("start_count") != start_count or data.get("end_count") != end_count
                or not isinstance(data.get("overheads"), list)
                or len(data["overheads"]) != end_count - start_count):
            raise RuntimeError("Trip API returned an incomplete or mismatched measurement window")
        return data["overheads"]

    def close(self):
        self.session.close()
