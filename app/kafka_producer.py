"""
Kafka producer for streaming interaction events (view/click/rating/purchase)
in real time. Entirely optional: if Kafka isn't running or KAFKA_ENABLED is
false, events are simply not streamed - interactions are still recorded
directly to the database by interaction_service.py regardless, so no
functionality is lost, only the streaming/event-bus aspect.
"""
import json
import logging

from app.config import settings

logger = logging.getLogger("recommendai.kafka")

_producer = None
_kafka_available = False

if settings.KAFKA_ENABLED:
    try:
        from kafka import KafkaProducer

        _producer = KafkaProducer(
            bootstrap_servers=settings.KAFKA_BOOTSTRAP_SERVERS,
            value_serializer=lambda v: json.dumps(v).encode("utf-8"),
            request_timeout_ms=2000,
            api_version_auto_timeout_ms=2000,
        )
        _kafka_available = True
        logger.info(f"Connected to Kafka at {settings.KAFKA_BOOTSTRAP_SERVERS}")
    except Exception as e:
        logger.warning(f"Kafka unavailable ({e}) - interaction events will not be streamed, "
                        f"but will still be recorded directly to the database.")
else:
    logger.info("KAFKA_ENABLED=false - skipping Kafka connection, interactions go straight to DB.")


def publish_interaction_event(event: dict) -> bool:
    if not _kafka_available:
        return False
    try:
        _producer.send("recommendai.interactions", value=event)
        return True
    except Exception as e:
        logger.warning(f"Kafka publish failed: {e}")
        return False


def is_available() -> bool:
    return _kafka_available
