"""Kafka consumer -> MongoDB loader.

Reads batches of messages, validates each record, writes the good ones to
`riiid.interactions` with one insert_many per batch, and sends bad ones to
`riiid.rejected`. Offsets are committed only AFTER the batch is safely in MongoDB:
if the consumer crashes, Kafka re-delivers the batch, and because _id = row_id the
duplicates are rejected by MongoDB. Result: every record stored exactly once.

Run several worker processes to use more of Kafka's partitions in parallel:
    python -m ingestion.consumer --workers 3 --label full_100pct
"""
import argparse
import csv
import json
import multiprocessing as mp
import os
import time
from datetime import datetime, timezone

from common import config
from common.records import validate


RETRYABLE_WAIT = [2, 4, 8, 15, 30, 30, 60, 60, 60, 60]   # ~5.5 minutes in total


def with_retry(fn, wid, what):
    """Run a MongoDB call; if MongoDB is briefly unreachable (restart, overload), wait and
    try again instead of crashing. Safe because offsets are committed only afterwards and
    _id = row_id makes a repeated insert harmless."""
    from pymongo.errors import AutoReconnect, NetworkTimeout, ServerSelectionTimeoutError
    for wait in RETRYABLE_WAIT + [None]:
        try:
            return fn()
        except (AutoReconnect, NetworkTimeout, ServerSelectionTimeoutError) as e:
            if wait is None:
                raise
            print(f"[worker {wid}] MongoDB unavailable during {what} ({type(e).__name__}); "
                  f"retrying in {wait}s", flush=True)
            time.sleep(wait)


def worker(wid, a, results):
    out = {"stored": 0, "dupes": 0, "bad": 0, "first": None, "last": None, "error": None}
    try:
        _worker(wid, a, out)
    except BaseException as e:            # always report back, so the parent never hangs
        out["error"] = f"{type(e).__name__}: {e}"
        print(f"[worker {wid}] STOPPED: {out['error']}", flush=True)
    finally:
        results.put(out)


def _worker(wid, a, out):
    from confluent_kafka import Consumer
    from pymongo import MongoClient
    from pymongo.errors import BulkWriteError

    consumer = Consumer({
        "bootstrap.servers": config.KAFKA_BOOTSTRAP,
        "group.id": a.group,
        "auto.offset.reset": "earliest",
        "enable.auto.commit": False,
        "fetch.min.bytes": 100_000,
        "max.partition.fetch.bytes": 10_000_000,
        "max.poll.interval.ms": 900_000,   # allow long MongoDB retries without losing partitions
    })
    consumer.subscribe([a.topic])
    db = MongoClient(config.MONGO_URI, serverSelectionTimeoutMS=30_000)[config.MONGO_DB]
    coll, rejected, stats = db[config.MONGO_COLLECTION], db["rejected"], db["pipeline_stats"]

    def insert(docs):
        try:
            res = coll.insert_many(docs, ordered=False)
            return len(res.inserted_ids), 0
        except BulkWriteError as e:
            errs = e.details.get("writeErrors", [])
            if any(err.get("code") != 11000 for err in errs):
                raise                          # a real error: stop without committing
            return e.details.get("nInserted", 0), len(errs)   # 11000 = already stored

    idle_since = time.time()
    last_stat = 0.0
    try:
        while True:
            msgs = consumer.consume(num_messages=a.batch_size, timeout=1.0)
            msgs = [m for m in msgs if m.error() is None]
            if not msgs:
                if time.time() - idle_since > a.idle_timeout:
                    break
                continue
            idle_since = time.time()
            out["first"] = out["first"] or time.time()
            docs, bad_docs = [], []
            for m in msgs:
                try:
                    rec = json.loads(m.value())
                except ValueError:
                    bad_docs.append({"raw": m.value().decode("utf-8", "replace"), "reason": "bad json"})
                    continue
                doc, reason = validate(rec)
                if doc is None:
                    bad_docs.append({"record": rec, "reason": reason})
                else:
                    docs.append(doc)
            if docs:
                n, d = with_retry(lambda: insert(docs), wid, "insert")
                out["stored"] += n
                out["dupes"] += d
            if bad_docs:
                with_retry(lambda: rejected.insert_many(bad_docs, ordered=False), wid, "reject")
                out["bad"] += len(bad_docs)
            consumer.commit(asynchronous=False)    # only after the batch is safely stored
            out["last"] = time.time()
            rate = out["stored"] / max(out["last"] - out["first"], 1e-9)
            if out["last"] - last_stat > 2:        # live progress for the dashboard
                try:
                    stats.update_one({"_id": f"worker-{wid}"}, {"$set": {
                        "stored": out["stored"], "rejected": out["bad"], "duplicates": out["dupes"],
                        "rate": rate, "updated_at": datetime.now(timezone.utc)}}, upsert=True)
                except Exception:
                    pass                           # progress display only; never stop for it
                print(f"[worker {wid}] stored {out['stored']:,}  {rate:,.0f} rec/s", flush=True)
                last_stat = out["last"]
    finally:
        consumer.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--topic", default=config.KAFKA_TOPIC)
    ap.add_argument("--group", default=config.KAFKA_GROUP)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=5000)
    ap.add_argument("--idle-timeout", type=float, default=30, help="stop after N s with no messages")
    ap.add_argument("--label", default="run", help="name for this run in ingestion_metrics.csv")
    a = ap.parse_args()

    results = mp.Queue()
    procs = [mp.Process(target=worker, args=(i, a, results)) for i in range(a.workers)]
    for p in procs:
        p.start()
    outs = [results.get() for _ in procs]
    for p in procs:
        p.join()
    errors = [o["error"] for o in outs if o["error"]]

    stored = sum(o["stored"] for o in outs)
    firsts = [o["first"] for o in outs if o["first"]]
    lasts = [o["last"] for o in outs if o["last"]]
    secs = (max(lasts) - min(firsts)) if firsts else 0.0
    rate = stored / secs if secs else 0.0
    row = {
        "label": a.label, "records_stored": stored,
        "duplicates_skipped": sum(o["dupes"] for o in outs),
        "rejected": sum(o["bad"] for o in outs), "workers": a.workers,
        "batch_size": a.batch_size, "seconds": round(secs, 2),
        "records_per_sec": round(rate, 1),
        "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    path = config.OUTPUT_DIR / "ingestion_metrics.csv"
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)
    print("DONE:", row)
    if errors:
        print("FAILED: some workers stopped:", *errors, sep="\n  ")
        raise SystemExit(1)


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    main()
