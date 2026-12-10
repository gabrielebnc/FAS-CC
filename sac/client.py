"""Access to a running CrowdNav stack. The caller owns the simulator's lifecycle."""

import json

import requests


class CrowdNavClient:
    """Monitoring and commands go through the standard HTTP API. The individual trip overheads, which
    the API does not expose, come from the trip log that simulation_worker.py writes."""

    def __init__(self, base_endpoint, trip_log):
        self.base_endpoint = base_endpoint.rstrip("/")
        self.trip_log = trip_log
        self.session = requests.Session()
        self._overheads, self._offset = [], 0

    def snapshot(self):
        response = self.session.get(f"{self.base_endpoint}/monitor/", timeout=5)
        response.raise_for_status()
        data = response.json()
        if data is None:
            return None  # The API can be ready before the first Kafka snapshot.
        if not isinstance(data, dict) or not all(
                isinstance(data.get(key), dict) for key in ("car_stats", "configs")):
            raise ValueError("Malformed CrowdNav monitoring snapshot")
        return data

    def apply(self, configuration):
        # The upstream execute schema incorrectly limits edge_average_influence to 1, so the
        # schema is not used; the controller sends only validated routing knobs.
        response = self.session.put(f"{self.base_endpoint}/execute/", json=configuration, timeout=5)
        response.raise_for_status()
        result = response.json()
        if not isinstance(result, dict) or result.get("status") != "success":
            raise RuntimeError(f"CrowdNav did not accept the command: {result}")

    def trip_overheads(self, start_count, end_count):
        """Individual overheads of trips start_count+1 .. end_count, in completion order."""
        if start_count == end_count:
            return []
        try:
            with open(self.trip_log, "rb") as stream:
                stream.seek(self._offset)
                data = stream.read()
        except FileNotFoundError:
            data = b""
        complete = data[:data.rfind(b"\n") + 1]  # a line still being written is read next time
        for line in complete.splitlines():
            self._overheads.append(json.loads(line)["overhead"])
        self._offset += len(complete)
        # The worker logs a trip before the monitor can report it, so the log is never behind.
        if len(self._overheads) < end_count:
            raise RuntimeError(f"Trip log holds {len(self._overheads)} trips; monitoring reports {end_count}")
        return self._overheads[start_count:end_count]

    def close(self):
        self.session.close()
