"""Spark job 1: clean the raw interactions.

Reads from MongoDB (normal pipeline) or a CSV (development), then:
  1. removes duplicate events (same row_id; possible with at-least-once delivery)
  2. removes invalid rows (nulls in key fields, negative time, impossible labels)
  3. separates lecture views (content_type_id = 1) from question answers
  4. caps outliers in prior_question_elapsed_time at 300 s and fills missing values
  5. joins question metadata (part, tags, bundle) with a broadcast join
and writes two Parquet datasets plus outputs/cleaning_report.json.

    python -m processing.clean --source mongo
    python -m processing.clean --source csv --path data/sample/train_1pct.csv
"""
import argparse
import json
import time

from pyspark.sql import functions as F

from common import config
from common.records import HASH_MULT
from common.spark import get_spark, read_questions, read_raw

ELAPSED_CAP_MS = 300_000  # the Riiid app limits a question to 300 s


def prepare_questions(q):
    if dict(q.dtypes).get("tags", "").startswith("array"):
        tags = F.col("tags").cast("array<int>")
    else:
        tags = F.split(F.coalesce(F.col("tags").cast("string"), F.lit("")), " ").cast("array<int>")
    return q.select(
        F.col("question_id").cast("int").alias("content_id"),
        F.col("bundle_id").cast("int"),
        F.col("part").cast("int"),
        tags.alias("tags"),
    ).withColumn("n_tags", F.size(F.filter("tags", lambda t: t.isNotNull())))


def run(spark, source, path, questions_source="csv", with_report=True,
        out_clean=None, out_lectures=None, user_pct=100.0, dedupe=None, reuse_snapshot=False):
    """user_pct < 100 keeps only that share of students (used by the scalability test).

    dedupe: remove repeated row_ids. Needed for raw CSV input. Data that came through
    MongoDB (directly or via its Parquet snapshot) cannot contain duplicates, because
    _id = row_id is a unique key, so the expensive full shuffle is skipped there."""
    out_clean = str(out_clean or config.CLEAN_PATH)
    out_lectures = str(out_lectures or config.LECTURES_CLEAN_PATH)
    if dedupe is None:
        dedupe = source == "csv"
    t0 = time.time()
    report = {"source": source}
    if source == "mongo":
        # Read MongoDB ONCE into a Parquet snapshot, then work from the snapshot. Every later
        # pass re-reads fast columnar files instead of 100M documents over the network.
        snap = config.PROCESSED_DIR / "raw_from_mongo"
        if reuse_snapshot and (snap / "_SUCCESS").exists():
            report["mongo_snapshot"] = "reused existing snapshot"
        else:
            t = time.time()
            read_raw(spark, "mongo").write.mode("overwrite").parquet(str(snap))
            report["mongo_snapshot_seconds"] = round(time.time() - t, 1)
        raw = spark.read.parquet(str(snap))
    else:
        raw = read_raw(spark, source, path)
    if user_pct < 100:
        raw = raw.filter((F.col("user_id") * F.lit(HASH_MULT)) % 10_000 < user_pct * 100)
    raw = raw.drop("user_answer")          # not used anywhere downstream

    df = raw.dropDuplicates(["row_id"]) if dedupe else raw
    valid = (
        F.col("user_id").isNotNull() & F.col("row_id").isNotNull()
        & F.col("timestamp").isNotNull() & (F.col("timestamp") >= 0)
        & F.col("content_id").isNotNull()
        & F.col("content_type_id").isin(0, 1)
        & (((F.col("content_type_id") == 0) & F.col("answered_correctly").isin(0, 1))
           | ((F.col("content_type_id") == 1) & (F.col("answered_correctly") == -1)))
    )
    df = df.withColumn("_valid", F.coalesce(valid, F.lit(False)))

    if with_report:
        # one pass over the input for all the quality counts
        agg = raw.agg(F.count("*").alias("rows_in")).first().asDict()
        report["rows_in"] = agg["rows_in"]
        agg = df.agg(
            F.count("*").alias("after_dedup"),
            F.sum(F.when(~F.col("_valid"), 1).otherwise(0)).alias("invalid"),
            F.sum(F.when(F.col("_valid") & (F.col("content_type_id") == 1), 1).otherwise(0)).alias("lectures"),
            F.sum(F.when(F.col("_valid") & (F.col("content_type_id") == 0)
                         & F.col("prior_question_elapsed_time").isNull(), 1).otherwise(0)).alias("elapsed_missing"),
            F.sum(F.when(F.col("_valid") & (F.col("prior_question_elapsed_time") > ELAPSED_CAP_MS), 1)
                  .otherwise(0)).alias("elapsed_over_cap"),
            F.sum(F.when(F.col("_valid") & (F.col("content_type_id") == 0)
                         & F.col("prior_question_had_explanation").isNull(), 1).otherwise(0)).alias("explanation_missing"),
        ).first().asDict()
        report["duplicates_removed"] = report["rows_in"] - agg.pop("after_dedup")
        if not dedupe:
            report["duplicates_note"] = "none possible: MongoDB _id = row_id is unique"
        report["invalid_removed"] = agg.pop("invalid")
        report["lecture_rows"] = agg.pop("lectures")
        report.update(agg)

    df = df.filter("_valid").drop("_valid")

    lectures = df.filter("content_type_id = 1").select(
        "user_id", "timestamp", F.col("content_id").alias("lecture_id"), "task_container_id")
    lectures.write.mode("overwrite").parquet(out_lectures)

    ans = df.filter("content_type_id = 0")
    median = ans.approxQuantile("prior_question_elapsed_time", [0.5], 0.01)[0] or 20_000.0
    report["elapsed_median_ms_used_for_fill"] = median
    ans = (
        ans.withColumn("elapsed_missing", F.col("prior_question_elapsed_time").isNull().cast("int"))
        .withColumn("prior_elapsed_ms", F.least(
            F.coalesce("prior_question_elapsed_time", F.lit(median)), F.lit(float(ELAPSED_CAP_MS))))
        .withColumn("prior_had_explanation",
                    F.coalesce(F.col("prior_question_had_explanation"), F.lit(False)).cast("int"))
        .drop("prior_question_elapsed_time", "prior_question_had_explanation", "content_type_id")
    )
    q = prepare_questions(read_questions(spark, questions_source))
    ans = ans.join(F.broadcast(q), "content_id", "left")
    ans.write.mode("overwrite").parquet(out_clean)

    report["seconds"] = round(time.time() - t0, 1)
    if with_report:
        cleaned = spark.read.parquet(out_clean)
        report["answer_rows_out"] = cleaned.count()
        report["unknown_question_ids"] = cleaned.filter("part IS NULL").count()
        (config.OUTPUT_DIR / "cleaning_report.json").write_text(json.dumps(report, indent=2))
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["mongo", "csv", "parquet"], default="mongo")
    ap.add_argument("--path", help="CSV/Parquet path when --source is csv/parquet")
    ap.add_argument("--reuse-snapshot", action="store_true",
                    help="with --source mongo: reuse data/processed/raw_from_mongo if complete")
    ap.add_argument("--questions-source", choices=["mongo", "csv"], default=None,
                    help="defaults to the same as --source (csv for parquet)")
    a = ap.parse_args()
    qsrc = a.questions_source or ("mongo" if a.source == "mongo" else "csv")
    spark = get_spark("riiid-clean", with_mongo=(a.source == "mongo" or qsrc == "mongo"))
    print(json.dumps(run(spark, a.source, a.path, qsrc, reuse_snapshot=a.reuse_snapshot), indent=2))
    spark.stop()


if __name__ == "__main__":
    main()
