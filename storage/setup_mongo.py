"""Prepare and inspect MongoDB storage.

    python -m storage.setup_mongo --reset      # empty the collections before a fresh load
    python -m storage.setup_mongo --indexes    # build indexes (do this AFTER the bulk load:
                                               # inserting into indexed collections is slower)
    python -m storage.setup_mongo --stats      # sizes, compression, query timings -> outputs/
"""
import argparse
import json
import time

from pymongo import ASCENDING, MongoClient

from common import config


def query_timings(coll, user_id, content_id):
    """Time a few typical queries. Shows what the indexes buy us."""
    out = {}
    t = time.perf_counter(); list(coll.find({"user_id": user_id}).sort("timestamp", 1))
    out["history_of_one_student_ms"] = round((time.perf_counter() - t) * 1000, 2)
    t = time.perf_counter(); coll.count_documents({"content_id": content_id, "content_type_id": 0})
    out["attempts_on_one_question_ms"] = round((time.perf_counter() - t) * 1000, 2)
    t = time.perf_counter()
    list(coll.aggregate([
        {"$match": {"user_id": user_id, "content_type_id": 0}},
        {"$group": {"_id": "$user_id", "acc": {"$avg": "$answered_correctly"}, "n": {"$sum": 1}}}]))
    out["accuracy_of_one_student_ms"] = round((time.perf_counter() - t) * 1000, 2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reset", action="store_true")
    ap.add_argument("--indexes", action="store_true")
    ap.add_argument("--stats", action="store_true")
    a = ap.parse_args()
    db = MongoClient(config.MONGO_URI)[config.MONGO_DB]
    coll = db[config.MONGO_COLLECTION]

    if a.reset:
        for name in (config.MONGO_COLLECTION, "rejected", "pipeline_stats"):
            db[name].drop()
        print("collections dropped")
    if a.indexes:
        t = time.time()
        # Compound index: "all events of student X in time order" is the main access pattern.
        coll.create_index([("user_id", ASCENDING), ("timestamp", ASCENDING)], name="user_time")
        coll.create_index([("content_id", ASCENDING)], name="content")
        print(f"indexes built in {time.time() - t:,.0f}s")
    if a.stats:
        s = db.command("collStats", config.MONGO_COLLECTION)
        one = coll.find_one({}, {"user_id": 1, "content_id": 1})
        stats = {
            "documents": s["count"],
            "data_size_gb": round(s["size"] / 1e9, 3),
            "storage_size_gb_on_disk": round(s["storageSize"] / 1e9, 3),
            "compression_ratio": round(s["size"] / max(s["storageSize"], 1), 2),
            "index_size_gb": round(s["totalIndexSize"] / 1e9, 3),
            "indexes": list(s.get("indexSizes", {}).keys()),
            "rejected_records": db.rejected.count_documents({}),
        }
        if one:
            stats["query_timings"] = query_timings(coll, one["user_id"], one["content_id"])
        (config.OUTPUT_DIR / "storage_stats.json").write_text(json.dumps(stats, indent=2))
        print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
