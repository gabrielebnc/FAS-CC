"""Training-only wrapper around an unmodified CrowdNav: seed it, record trips, apply the scenario, stop at a tick.

Run inside the simulator container. No routing or metric formulas are replaced. The controller still
receives exactly the deployment HTTP features; the trip log (trips.jsonl) additionally gives it the
individual overheads, and the audit the raw events.
"""

import json
import os
from pathlib import Path
import random
import sys
import time


class Finished(Exception):
    pass


# Code Challenge 2 scenario, copied literally from the assignment: the car-counter call keeps its
# default tick, and the speed limits are set per edge.
CC2_EDGES = ("2788#0", "-2788#0", "gneE35", "-gneE35")


def main():
    output = Path("/results")
    seed, horizon = int(os.environ["SIMULATION_SEED"]), int(os.environ["SIMULATION_TICKS"])
    initial = json.loads((output / "initial.json").read_text())
    random.seed(seed)
    sys.path.insert(0, "/app")
    from app import Boot, Config
    from app.entity import KafkaProducerMonitor
    from app.entity.Car import Car
    from app.entity.CarRegistry import CarRegistry
    from app.routing.CustomRouter import CustomRouter
    from app.routing.RoutingEdge import RoutingEdge
    from app.simulation.Simulation import Simulation
    from app.streaming import RTXForward
    from kafka import KafkaProducer
    import traci

    producer = KafkaProducer(bootstrap_servers=Config.kafkaHost, api_version=(0, 10, 1))
    try:
        for topic in (Config.kafkaCommandsTopic, Config.kafkaTopicMonitoring,
                      Config.kafkaTopicTrips, Config.kafkaTopicPerformance, Config.kafkaTopicRouting):
            if not producer.partitions_for(topic):
                raise RuntimeError(f"Kafka topic not ready: {topic}")
    finally:
        producer.close()
    # Let the API consumer subscribe before simulation time starts.
    time.sleep(3)
    original_start = traci.start
    traci.start = lambda command, *args, **kwargs: original_start(
        [*command, "--seed", str(seed)], *args, **kwargs)
    CustomRouter.routeRandomSigma = initial["route_random_sigma"]
    RoutingEdge.edgeAverageInfluence = initial["edge_average_influence"]
    Config.totalCarCounter = CarRegistry.totalCarCounter = initial["total_car_counter"]
    configs, trip_count = [], 0
    teleports = 0
    scenario = os.environ.get("CROWDNAV_TEST_SCENARIO") == "cc2"
    scenario_cars = 900
    scenario_events = []
    current_trip = {}
    original_arrival = Car.setArrived
    original_publish = RTXForward.publish
    original_monitor_publish = KafkaProducerMonitor.publish
    original_monitor = Simulation.sendMonitorInfo
    original_step = traci.simulationStep

    def step(*args, **kwargs):
        """Apply the scenario events before simulating the tick named by Simulation.tick."""
        tick = Simulation.tick
        if scenario and tick == 2000:
            CarRegistry.totalCarCounter = 900
            CarRegistry.applyCarCounter()
            event = dict(tick=tick, event="population_set", target_cars=900)
        elif scenario and tick in (3000, 7000):
            speed = 1.0 if tick == 3000 else 25.0
            for edge in CC2_EDGES:
                traci.edge.setMaxSpeed(edge, speed)
            event = dict(tick=tick, event="edges_max_speed", edges=CC2_EDGES, speed=speed,
                         lane_speeds={lane: traci.lane.getMaxSpeed(lane) for edge in CC2_EDGES
                                      for lane in (edge + "_0", edge + "_1")})
        else:
            return original_step(*args, **kwargs)
        scenario_events.append(event)
        print("Local test scenario " + json.dumps(event), flush=True)
        return original_step(*args, **kwargs)

    def arrival(car, tick):
        current_trip.update(car_id=car.id, departure_tick=car.currentRouteBeginTick,
                            duration=tick - car.currentRouteBeginTick)
        return original_arrival(car, tick)

    with (output / "trips.jsonl").open("w", buffering=1) as trips, \
            (output / "telemetry.jsonl").open("w", buffering=1) as telemetry:
        def publish(message, topic):
            nonlocal trip_count
            if topic == Config.kafkaTopicTrips:
                trips.write(json.dumps({**message, **current_trip}, allow_nan=False) + "\n")
                trip_count += 1
            return original_publish(message, topic)

        def monitor_publish(topic, message):
            nonlocal teleports
            config, step = message["configs"], message["car_stats"]["step"]
            teleports += traci.simulation.getStartingTeleportNumber()
            if not configs and config != initial:
                raise RuntimeError(f"Wrong initial configuration: {config}")
            expected_cars = scenario_cars if scenario and step >= 2000 else initial["total_car_counter"]
            if config["total_car_counter"] != expected_cars:
                raise RuntimeError("Controller changed the workload")
            if not configs or configs[-1]["configuration"] != config:
                configs.append(dict(step=step, configuration=dict(config)))
            if step % 100 == 0:
                message = {**message, "teleports": teleports}
                telemetry.write(json.dumps(message, allow_nan=False) + "\n")
                temporary = output / "progress.tmp"
                temporary.write_text(json.dumps(message))
                temporary.replace(output / "progress.json")
            if step >= horizon:
                original_monitor_publish(topic, message)
                KafkaProducerMonitor.producer.flush(timeout=10)
                raise Finished()
            return original_monitor_publish(topic, message)

        def monitor(cls, duration, routing_duration):
            return original_monitor(duration, routing_duration)

        Car.setArrived = arrival
        RTXForward.publish = publish
        KafkaProducerMonitor.publish = monitor_publish
        Simulation.sendMonitorInfo = classmethod(monitor)
        traci.simulationStep = step
        try:
            Boot.start(0, False, False)
        except Finished:
            if CarRegistry.totalTrips != trip_count:
                raise RuntimeError("Trip recording disagrees with simulator count")
            result = dict(seed=seed, final_step=Simulation.tick, trip_count=trip_count,
                          configs=configs, warmup_ticks=Config.initialWaitTicks,
                          smart_car_percentage=Config.smartCarPercentage, map=Config.sumoNet,
                          sumo_version=traci.getVersion(),
                          published_overhead=CarRegistry.totalTripOverheadAverage,
                          published_duration=CarRegistry.totalTripAverage,
                          scenario_events=scenario_events, teleports=teleports)
            temporary = output / "result.tmp"
            temporary.write_text(json.dumps(result, indent=2, allow_nan=False))
            temporary.replace(output / "result.json")
            unfinished = [dict(car_id=car.id, departure_tick=car.currentRouteBeginTick,
                               age=Simulation.tick - car.currentRouteBeginTick, smart=car.smartCar)
                          for car in CarRegistry.cars.values()]
            (output / "unfinished_trips.json").write_text(json.dumps(unfinished))
        finally:
            traci.close()


if __name__ == "__main__":
    main()
