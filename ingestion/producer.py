"""Kafka producer: replays Riiid interactions as a stream of JSON events.

Each row becomes one message on topic `student_interactions`, keyed by user_id.
Keying by student sends all of a student's events to the same partition, so their
order is preserved while different students are spread over all partitions.

Examples:
    # bulk load (as fast as possible), all students
    python -m ingestion.producer
    # 25% of students, for the ingestion scalability test
    python -m ingestion.producer --user-pct 25
    # live demo: 200 events per second
    python -m ingestion.producer --rate 200 --limit 20000
"""
import argparse
import time

import pandas as pd
from confluent_kafka import Producer
from confluent_kafka.admin import AdminClient, NewTopic

from common import config
from common.records import HASH_MULT

DTYPES = {
    "row_id": "int64", "timestamp": "int64", "user_id": "int64", "content_id": "int32",
    "content_type_id": "int8", "task_container_id": "int32", "user_answer": "int8",
    "answered_correctly": "int8", "prior_question_elapsed_time": "float64",
    "prior_question_had_explanation": "object",
}


def ensure_topic(bootstrap, topic, partitions):
    admin = AdminClient({"bootstrap.servers": bootstrap})
    if topic in admin.list_topics(timeout=10).topics:
        return
    fut = admin.create_topics([NewTopic(topic, num_partitions=partitions, replication_factor=1)])
    for f in fut.values():
        try:
            f.result()
            print(f"created topic {topic} with {partitions} partitions")
        except Exception as e:  # already exists (race) is fine
            print(f"topic: {e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default=str(config.TRAIN_CSV))
    ap.add_argument("--topic", default=config.KAFKA_TOPIC)
    ap.add_argument("--user-pct", type=float, default=100.0, help="percent of students to send")
    ap.add_argument("--limit", type=int, default=0, help="stop after N messages (0 = no limit)")
    ap.add_argument("--rate", type=float, default=0, help="messages/second (0 = full speed)")
    ap.add_argument("--chunksize", type=int, default=200_000)
    a = ap.parse_args()

    ensure_topic(config.KAFKA_BOOTSTRAP, a.topic, config.KAFKA_PARTITIONS)
    producer = Producer({
        "bootstrap.servers": config.KAFKA_BOOTSTRAP,
        "linger.ms": 50,                 # wait up to 50 ms to fill a batch
        "batch.size": 1_000_000,         # ~1 MB batches
        "compression.type": "lz4",       # JSON compresses ~4x
        "queue.buffering.max.messages": 1_000_000,
        "acks": "1",
    })
    errors = {"n": 0}

    def on_delivery(err, _msg):
        if err is not None:
            errors["n"] += 1

    sent, t0, last_report = 0, time.time(), time.time()
    for chunk in pd.read_csv(a.file, dtype=DTYPES, chunksize=a.chunksize):
        if a.user_pct < 100:
            chunk = chunk[(chunk["user_id"] * HASH_MULT) % 10_000 < a.user_pct * 100]
        if a.limit:
            chunk = chunk.iloc[: max(0, a.limit - sent)]
        chunk = chunk.copy()
        if chunk.empty:
            if a.limit and sent >= a.limit:
                break
            continue
        # True/False/empty strings -> real booleans / null in the JSON
        ex = chunk["prior_question_had_explanation"]
        chunk["prior_question_had_explanation"] = ex.map(
            lambda v: v if isinstance(v, bool) else {"True": True, "False": False}.get(v))
        lines = chunk.to_json(orient="records", lines=True).splitlines()  # vectorised, fast
        keys = chunk["user_id"].astype(str).tolist()
        for key, line in zip(keys, lines):
            while True:
                try:
                    producer.produce(a.topic, value=line, key=key, on_delivery=on_delivery)
                    break
                except BufferError:          # local queue full: let it drain
                    producer.poll(0.5)
            sent += 1
            if a.rate:
                target = t0 + sent / a.rate
                delay = target - time.time()
                if delay > 0:
                    time.sleep(delay)
            if sent % 10_000 == 0:
                producer.poll(0)
        now = time.time()
        if now - last_report > 5:
            print(f"sent {sent:,} msgs  {sent / (now - t0):,.0f} msg/s", flush=True)
            last_report = now
        if a.limit and sent >= a.limit:
            break

    producer.flush()
    dt = time.time() - t0
    print(f"DONE: sent {sent:,} messages in {dt:,.1f}s = {sent / max(dt, 1e-9):,.0f} msg/s, "
          f"delivery errors: {errors['n']}")


if __name__ == "__main__":
    main()
