"""Spark job 2: feature engineering.

Produces
  interaction_features : one row per answer, with features that use ONLY information
                         available before the student answered (no future leakage)
  user_features        : one row per student, for segmentation, risk and the dashboard

How leakage is avoided
  * Riiid shows questions in bundles that share one timestamp; the student sees the
    answers only after the whole bundle. So "history" features are computed at bundle
    level and use only EARLIER bundles (window frame ending at -1).
  * Students are split 80/20 into train/test by a hash of user_id. Question difficulty
    is measured on TRAIN students only, then joined to everyone.

    python -m processing.features
"""
import argparse
import json
import time

from pyspark.sql import Window
from pyspark.sql import functions as F

from common import config
from common.records import HASH_MULT
from common.spark import get_spark

SESSION_GAP_MS = 30 * 60 * 1000   # a gap over 30 minutes starts a new study session
RECENT_BUNDLES = 10               # "recent form" = the last 10 bundles
SMOOTHING = 20                    # pseudo-attempts used to smooth question difficulty


def add_split(df):
    bucket = (F.col("user_id") * F.lit(HASH_MULT)) % 10_000
    return df.withColumn("split", F.when(bucket < config.TEST_USER_PCT * 100, "test").otherwise("train"))


def build(spark, clean_path=None, lectures_path=None, out_inter=None, out_user=None, write=True,
          save_info=True):
    """Disk-light design: the data is hash-partitioned by user_id ONCE, and every window
    (per student, per student+part, per student+question) runs inside those partitions,
    so 100M rows are shuffled one time instead of once per window/join."""
    t0 = time.time()
    ans = add_split(spark.read.parquet(str(clean_path or config.CLEAN_PATH))).select(
        "row_id", "user_id", "timestamp", "content_id", "part", "n_tags", "split",
        "answered_correctly", "prior_elapsed_ms", "elapsed_missing", "prior_had_explanation")
    lectures = spark.read.parquet(str(lectures_path or config.LECTURES_CLEAN_PATH))

    # ---------- question difficulty from TRAIN students only (small aggregate) ----------
    train = ans.filter("split = 'train'")
    global_acc = train.agg(F.avg("answered_correctly")).first()[0] or 0.65
    qstats = (
        train.groupBy("content_id")
        .agg(F.count("*").alias("q_n"), F.sum("answered_correctly").alias("q_correct"))
        .withColumn("q_acc", (F.col("q_correct") + SMOOTHING * global_acc) / (F.col("q_n") + SMOOTHING))
        .select("content_id", "q_n", "q_acc")
    )

    # ---------- the one shuffle ----------
    ans = ans.repartition("user_id")
    UP = Window.unboundedPreceding
    w = Window.partitionBy("user_id").orderBy("timestamp")
    before = w.rangeBetween(UP, -1)             # strictly earlier timestamps = earlier bundles
    w_user = Window.partitionBy("user_id")
    one = F.lit(1)
    ans = (
        ans.withColumn("u_prior_n", F.count(one).over(before))
        .withColumn("u_prior_correct", F.coalesce(F.sum("answered_correctly").over(before), F.lit(0)))
        .withColumn("lag_ms", F.col("timestamp") - F.max("timestamp").over(before))
        .withColumn("b_n", F.count(one).over(w.rangeBetween(0, 0)))          # bundle size
        .withColumn("bundle_no", F.dense_rank().over(w))
        .withColumn("u_total_n", F.count(one).over(w_user))
        .withColumn("new_session", F.when(F.col("lag_ms").isNull() | (F.col("lag_ms") > SESSION_GAP_MS), 1)
                    .otherwise(0))
    )
    wb = Window.partitionBy("user_id").orderBy("bundle_no")
    recent = wb.rangeBetween(-RECENT_BUNDLES, -1)                           # previous 10 bundles
    wp = Window.partitionBy("user_id", "part").orderBy("timestamp").rangeBetween(UP, -1)
    wq = Window.partitionBy("user_id", "content_id").orderBy("timestamp").rangeBetween(UP, -1)
    ans = (
        ans.withColumn("u_recent_n", F.count(one).over(recent))
        .withColumn("u_recent_correct", F.coalesce(F.sum("answered_correctly").over(recent), F.lit(0)))
        # each row of a bundle adds new_session / bundle size, so every bundle counts once
        .withColumn("session_no", F.round(F.sum(F.col("new_session") / F.col("b_n"))
                                          .over(w.rangeBetween(UP, 0))).cast("int"))
        .withColumn("u_part_prior_n", F.count(one).over(wp))
        .withColumn("u_part_prior_correct", F.coalesce(F.sum("answered_correctly").over(wp), F.lit(0)))
        .withColumn("q_seen_before", F.count(one).over(wq))
    )

    gacc = F.lit(float(global_acc))
    feats = (
        ans.join(F.broadcast(qstats), "content_id", "left")
        .withColumn("q_acc", F.coalesce("q_acc", gacc))
        .withColumn("q_n_log", F.log1p(F.coalesce("q_n", F.lit(0))))
        .withColumn("u_prior_acc", F.when(F.col("u_prior_n") > 0, F.col("u_prior_correct") / F.col("u_prior_n"))
                    .otherwise(gacc))
        .withColumn("u_recent_acc", F.when(F.col("u_recent_n") > 0, F.col("u_recent_correct") / F.col("u_recent_n"))
                    .otherwise(F.col("u_prior_acc")))
        .withColumn("u_part_prior_acc", F.when(F.col("u_part_prior_n") > 0,
                                               F.col("u_part_prior_correct") / F.col("u_part_prior_n"))
                    .otherwise(F.col("u_prior_acc")))
        .withColumn("u_prior_n_log", F.log1p("u_prior_n"))
        .withColumn("u_part_prior_n_log", F.log1p("u_part_prior_n"))
        .withColumn("lag_min_log", F.log1p(F.coalesce(F.col("lag_ms"), F.lit(0)) / 60000.0))
        .withColumn("is_first_bundle", F.col("lag_ms").isNull().cast("int"))
        .withColumn("prior_elapsed_sec", F.col("prior_elapsed_ms") / 1000.0)
        .withColumn("session_no_log", F.log1p("session_no"))
        .withColumn("part", F.coalesce("part", F.lit(0)))
        .withColumn("n_tags", F.coalesce("n_tags", F.lit(1)))
        .select(
            "row_id", "user_id", "timestamp", "content_id", "part", "split",
            F.col("answered_correctly").alias("label"),
            "q_acc", "q_n_log", "n_tags", "u_prior_n_log", "u_prior_acc", "u_recent_acc",
            "u_part_prior_acc", "u_part_prior_n_log", "q_seen_before", "lag_min_log",
            "is_first_bundle", "prior_elapsed_sec", "elapsed_missing", "prior_had_explanation",
            F.col("b_n").alias("bundle_size"), "session_no_log",
            # kept for user-level summaries and risk scoring (no extra shuffles needed later)
            "u_prior_n", "u_total_n", "lag_ms", "new_session", "session_no", "bundle_no",
        )
    )
    if not write:
        return feats, user_level(feats, lectures)

    out_inter = str(out_inter or config.INTERACTION_FEATURES_PATH)
    feats.write.mode("overwrite").parquet(out_inter)
    # user-level summaries from the written features: a small aggregate, no big shuffle
    user_level(spark.read.parquet(out_inter), lectures) \
        .write.mode("overwrite").parquet(str(out_user or config.USER_FEATURES_PATH))
    info = {"global_train_accuracy": global_acc, "seconds": round(time.time() - t0, 1)}
    if save_info:
        (config.OUTPUT_DIR / "features_info.json").write_text(json.dumps(info, indent=2))
    return info


def user_level(feats, lectures):
    remaining = F.col("u_total_n") - F.col("u_prior_n")      # answers from this one to the end
    users = feats.groupBy("user_id", "split").agg(
        F.count("*").alias("n_answers"),
        F.avg("label").alias("accuracy"),
        F.avg(F.when(F.col("u_prior_n") < 50, F.col("label"))).alias("acc_first_50"),
        F.avg(F.when(remaining <= 50, F.col("label"))).alias("acc_last_50"),
        F.min("timestamp").alias("first_ts"), F.max("timestamp").alias("last_ts"),
        F.avg(F.when(F.col("elapsed_missing") == 0, F.col("prior_elapsed_sec"))).alias("mean_elapsed_sec"),
        F.avg("prior_had_explanation").alias("explanation_rate"),
        F.max("session_no").alias("n_sessions"),
        F.max("bundle_no").alias("n_bundles"),
        F.avg(F.when((F.col("new_session") == 0) & F.col("lag_ms").isNotNull(), F.col("lag_ms")))
        .alias("mean_gap_in_session_ms"),
        F.collect_set("part").alias("_parts"),
    ).withColumn("parts_attempted", F.size("_parts")).drop("_parts")
    lec = lectures.groupBy("user_id").agg(F.count("*").alias("n_lectures"))
    return (
        users.join(lec, "user_id", "left")
        .withColumn("n_lectures", F.coalesce("n_lectures", F.lit(0)))
        .withColumn("days_span", (F.col("last_ts") - F.col("first_ts")) / 86_400_000.0)
        .withColumn("answers_per_session", F.col("n_answers") / F.col("n_sessions"))
        .withColumn("improvement", F.when(F.col("n_answers") >= 100, F.col("acc_last_50") - F.col("acc_first_50")))
    )


def main():
    argparse.ArgumentParser().parse_args()
    spark = get_spark("riiid-features")
    print(build(spark))
    spark.stop()


if __name__ == "__main__":
    main()
