"""Training-only wrapper around an unmodified CrowdNav: seed it, record trips, count routes, apply a scenario.

Runs inside the simulator container. No routing or metric formulas are replaced. Strategies still see only
the standard HTTP API; the logs written here (trips.jsonl, routes.jsonl) give training the exact trip
overheads and route counts, which the API does not expose.
"""

import json
import os
from pathlib import Path
import random
import sys
import time


class Finished(Exception):
    pass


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
    from app.streaming import RTXConnector, RTXForward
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
    time.sleep(3)  # let the API consumer subscribe before simulation time starts

    original_start = traci.start
    traci.start = lambda cmd, *args, **kwargs: original_start([*cmd, "--seed", str(seed)], *args, **kwargs)
    # knobs.json covers the other startup knobs; these two and the car count are set here.
    CustomRouter.routeRandomSigma = initial["route_random_sigma"]
    RoutingEdge.edgeAverageInfluence = initial["edge_average_influence"]
    Config.totalCarCounter = CarRegistry.totalCarCounter = initial["total_car_counter"]

    events_by_tick = {}
    for event in json.loads((output / "scenario.json").read_text()):
        events_by_tick.setdefault(event["tick"], []).append(event)
    scenario_cars = initial["total_car_counter"]
    protect_population = (
        os.environ.get("PROTECT_POPULATION", "1") == "1"
    )
    population_violations = 0
    configs, trip_count, routes, teleports = [], 0, 0, 0
    current_trip = {}
    original_step = traci.simulationStep
    original_route = CustomRouter.__dict__["route"].__func__
    original_commands = RTXConnector.checkForNewConfiguration
    original_arrival = Car.setArrived
    original_publish = RTXForward.publish
    original_monitor_publish = KafkaProducerMonitor.publish

    def step(*args, **kwargs):
        """Apply the scenario events of the tick about to be simulated."""
        nonlocal scenario_cars
        for event in events_by_tick.get(Simulation.tick, ()):
            if "cars" in event:
                scenario_cars = CarRegistry.totalCarCounter = event["cars"]
                CarRegistry.applyCarCounter()
            if "speed" in event:
                for edge in event["edges"]:
                    traci.edge.setMaxSpeed(edge, event["speed"])
            print(f"Scenario event at tick {Simulation.tick}: {json.dumps(event)}", flush=True)
        return original_step(*args, **kwargs)

    def counted_route(cls, *args, **kwargs):
        """Count every route the router computes (trip starts, retries and reroutes)."""
        nonlocal routes
        routes += 1
        return original_route(cls, *args, **kwargs)

    def commands():
        command = original_commands()

        if command is not None and protect_population:
            command.pop("total_car_counter", None)

        return command

    def arrival(car, tick):
        current_trip.update(car_id=car.id, departure_tick=car.currentRouteBeginTick,
                            duration=tick - car.currentRouteBeginTick)
        return original_arrival(car, tick)

    with (output / "trips.jsonl").open("w", buffering=1) as trip_log, \
            (output / "routes.jsonl").open("w", buffering=1) as route_log:
        def publish(message, topic):
            nonlocal trip_count
            if topic == Config.kafkaTopicTrips:
                trip_log.write(json.dumps({**message, **current_trip}, allow_nan=False) + "\n")
                trip_count += 1
            return original_publish(message, topic)

        def monitor_publish(topic, message):
            nonlocal teleports, population_violations
            config, step_number = message["configs"], message["car_stats"]["step"]
            teleports += traci.simulation.getStartingTeleportNumber()
            if not configs and config != initial:
                raise RuntimeError(f"Wrong initial configuration: {config}")
            if config["total_car_counter"] != scenario_cars:
                population_violations += 1

                if population_violations == 1:
                    print(
                        f"Population mismatch at tick {step_number}: "
                        f"expected {scenario_cars}, "
                        f"actual {config['total_car_counter']}",
                        flush=True
                    )

                if protect_population:
                    raise RuntimeError(
                        "The car count differs from the scenario"
                    )
            cars = message["car_stats"]["driving_car_counter"]
            route_log.write(json.dumps(dict(
                step=step_number,
                routes=routes,
                cars=cars,
                routing_duration=message["car_stats"]["routing_duration"]
            )) + "\n")
            if not configs or configs[-1]["configuration"] != config:
                configs.append(dict(step=step_number, configuration=dict(config)))
            original_monitor_publish(topic, message)
            if step_number >= horizon:
                KafkaProducerMonitor.producer.flush(timeout=10)
                raise Finished()

        traci.simulationStep = step
        CustomRouter.route = classmethod(counted_route)
        RTXConnector.checkForNewConfiguration = commands
        Car.setArrived = arrival
        RTXForward.publish = publish
        KafkaProducerMonitor.publish = monitor_publish
        try:
            Boot.start(0, False, False)
        except Finished:
            if CarRegistry.totalTrips != trip_count:
                raise RuntimeError("Trip recording disagrees with the simulator's count")
            result = dict(seed=seed, final_step=Simulation.tick, trip_count=trip_count, routes=routes,
                          teleports=teleports, published_overhead=CarRegistry.totalTripOverheadAverage,
                          configs=configs)
            result["population_violations"] = population_violations
            temporary = output / "result.tmp"
            temporary.write_text(json.dumps(result, indent=2, allow_nan=False))
            temporary.replace(output / "result.json")

        finally:
            traci.close()


if __name__ == "__main__":
    main()
