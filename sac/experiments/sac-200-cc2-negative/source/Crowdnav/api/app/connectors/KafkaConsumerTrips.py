"""Read completed trips independently from the latest monitoring snapshot."""

import asyncio
import json
import logging

from aiokafka import AIOKafkaConsumer

from .TripStore import TripStore

store = TripStore()


async def connect():
    while True:
        consumer = AIOKafkaConsumer(
            "crowd-nav-trips", bootstrap_servers="kafka:9092", group_id=None,
            auto_offset_reset="earliest", value_deserializer=lambda value: json.loads(value.decode("utf-8")))
        try:
            await consumer.start()
            async for message in consumer:
                store.add(message.value)
        except asyncio.CancelledError:
            raise
        except Exception:
            logging.exception("Trip consumer disconnected; retrying in 5 seconds")
        finally:
            await consumer.stop()
        await asyncio.sleep(5)
