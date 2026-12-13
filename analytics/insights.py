"""Spark job: descriptive analytics for the report and dashboard.

Writes small CSV/JSON summaries to outputs/insights/:
  overview.json            dataset size, students, questions, class balance
  part_difficulty.csv      accuracy and answer time per TOEIC part (1-4 listening, 5-7 reading)
  hardest_tags.csv         tags (skills) with the lowest accuracy
  hardest_questions.csv    individual questions with the lowest accuracy
  learning_curve.csv       accuracy by how many questions the student had answered before
  explanation_effect.csv   accuracy when the previous answer's explanation was / wasn't viewed
  elapsed_vs_accuracy.csv  accuracy by time spent on the previous question
  activity_by_day.csv      answers by day since each student started (timestamps are relative)
  session_lengths.csv      distribution of answers per study session
  user_accuracy_hist.csv   distribution of student accuracy

    python -m analytics.insights
"""
import json

from pyspark.sql import functions as F

from common import config
from common.spark import get_spark

OUT = config.OUTPUT_DIR / "insights"


def save(df, name):
    df.toPandas().to_csv(OUT / f"{name}.csv", index=False)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    spark = get_spark("riiid-insights")
    clean = spark.read.parquet(str(config.CLEAN_PATH))
    feats = spark.read.parquet(str(config.INTERACTION_FEATURES_PATH))
    users = spark.read.parquet(str(config.USER_FEATURES_PATH))
    lectures = spark.read.parquet(str(config.LECTURES_CLEAN_PATH))

    o = clean.agg(F.count("*").alias("answers"), F.countDistinct("user_id").alias("students"),
                  F.countDistinct("content_id").alias("questions_seen"),
                  F.avg("answered_correctly").alias("overall_accuracy")).first().asDict()
    o["lecture_views"] = lectures.count()
    o["students_with_lectures"] = lectures.select("user_id").distinct().count()
    report = config.OUTPUT_DIR / "cleaning_report.json"
    if report.exists():
        o["raw_rows"] = json.loads(report.read_text()).get("rows_in")
    (OUT / "overview.json").write_text(json.dumps(o, indent=2))

    save(clean.groupBy("part").agg(
        F.count("*").alias("answers"), F.avg("answered_correctly").alias("accuracy"),
        (F.avg("prior_elapsed_ms") / 1000).alias("mean_elapsed_sec")).orderBy("part"), "part_difficulty")

    # minimum attempts before a tag/question is ranked, scaled to the data size
    tag_min = max(50, int(o["answers"] / 20_000))
    q_min = max(20, int(o["answers"] / 200_000))
    o["min_answers_to_rank_tag"], o["min_answers_to_rank_question"] = tag_min, q_min
    tags = clean.select(F.explode("tags").alias("tag"), "answered_correctly", "part")
    save(tags.groupBy("tag").agg(F.count("*").alias("answers"), F.avg("answered_correctly").alias("accuracy"),
                                 F.first("part").alias("part"))
         .filter(F.col("answers") >= tag_min).orderBy("accuracy").limit(25), "hardest_tags")

    save(clean.groupBy("content_id", "part").agg(F.count("*").alias("answers"),
                                                  F.avg("answered_correctly").alias("accuracy"))
         .filter(F.col("answers") >= q_min).orderBy("accuracy").limit(25), "hardest_questions")

    prior_n = F.expm1("u_prior_n_log")
    bucket = (F.when(prior_n < 10, "0-9").when(prior_n < 50, "10-49").when(prior_n < 100, "50-99")
              .when(prior_n < 250, "100-249").when(prior_n < 500, "250-499").when(prior_n < 1000, "500-999")
              .when(prior_n < 2500, "1000-2499").otherwise("2500+"))
    order = F.when(prior_n < 10, 0).when(prior_n < 50, 1).when(prior_n < 100, 2).when(prior_n < 250, 3) \
        .when(prior_n < 500, 4).when(prior_n < 1000, 5).when(prior_n < 2500, 6).otherwise(7)
    save(feats.groupBy(bucket.alias("questions_answered_before"), order.alias("order"))
         .agg(F.count("*").alias("answers"), F.avg("label").alias("accuracy")).orderBy("order"), "learning_curve")

    save(feats.filter("is_first_bundle = 0").groupBy("prior_had_explanation")
         .agg(F.count("*").alias("answers"), F.avg("label").alias("accuracy")), "explanation_effect")

    eb = F.least(F.floor(F.col("prior_elapsed_sec") / 5) * 5, F.lit(120))
    save(feats.filter("elapsed_missing = 0").groupBy(eb.alias("elapsed_sec_bin"))
         .agg(F.count("*").alias("answers"), F.avg("label").alias("accuracy")).orderBy("elapsed_sec_bin"),
         "elapsed_vs_accuracy")

    day = F.floor(F.col("timestamp") / 86_400_000).cast("int")
    save(clean.withColumn("day", day).filter("day <= 90").groupBy("day")
         .agg(F.count("*").alias("answers"), F.countDistinct("user_id").alias("active_students"),
              F.avg("answered_correctly").alias("accuracy")).orderBy("day"), "activity_by_day")

    aps = F.least(F.round("answers_per_session"), F.lit(100)).cast("int")
    save(users.groupBy(aps.alias("answers_per_session")).count().orderBy("answers_per_session"), "session_lengths")

    ab = (F.floor(F.col("accuracy") * 20) / 20).alias("accuracy_bin")
    save(users.filter("n_answers >= 10").groupBy(ab).count().orderBy("accuracy_bin"), "user_accuracy_hist")
    print(json.dumps(o, indent=2))
    spark.stop()


if __name__ == "__main__":
    main()
