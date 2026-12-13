"""Helpers shared by the Kafka producer and consumer: student sampling and record
validation. Kept free of Kafka/Mongo imports so they can be unit-tested alone."""
import math

# Multiplicative hash: picks the same students in pandas, Python and Spark.
HASH_MULT = 2654435761


def user_bucket(user_id: int) -> int:
    """0-9999 bucket for a student. Keep a student if bucket < pct * 100."""
    return (int(user_id) * HASH_MULT) % 10_000


REQUIRED_INT = ("row_id", "timestamp", "user_id", "content_id", "content_type_id",
                "task_container_id", "user_answer", "answered_correctly")


def validate(rec: dict):
    """Return (clean_doc, None) for a good record or (None, reason) for a bad one.
    The doc uses row_id as MongoDB _id, so a message delivered twice by Kafka
    is stored only once (idempotent writes)."""
    try:
        for k in REQUIRED_INT:
            v = rec.get(k)
            if v is None or (isinstance(v, float) and math.isnan(v)):
                return None, f"missing {k}"
            rec[k] = int(v)
    except (TypeError, ValueError):
        return None, "non-numeric field"
    if rec["timestamp"] < 0:
        return None, "negative timestamp"
    if rec["content_type_id"] not in (0, 1):
        return None, "bad content_type_id"
    is_lecture = rec["content_type_id"] == 1
    if is_lecture and rec["answered_correctly"] != -1:
        return None, "lecture with an answer"
    if not is_lecture and rec["answered_correctly"] not in (0, 1):
        return None, "bad answered_correctly"
    el = rec.get("prior_question_elapsed_time")
    if el is not None:
        try:
            el = float(el)
            rec["prior_question_elapsed_time"] = None if math.isnan(el) or el < 0 else el
        except (TypeError, ValueError):
            rec["prior_question_elapsed_time"] = None
    ex = rec.get("prior_question_had_explanation")
    if isinstance(ex, str):
        ex = {"true": True, "false": False}.get(ex.strip().lower())
    rec["prior_question_had_explanation"] = ex if isinstance(ex, bool) else None
    rec["_id"] = rec["row_id"]
    return rec, None
