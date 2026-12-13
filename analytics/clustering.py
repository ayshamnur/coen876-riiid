"""Spark MLlib job: segment students with K-Means.

k is NOT fixed in advance: we fit k = 2..8, record the within-cluster cost (elbow)
and the silhouette score, and keep the k with the best silhouette among k >= 3
(override with --k). Each cluster then gets a descriptive label generated from how
its averages differ from the overall average, which the group should review.

    python -m analytics.clustering
    python -m analytics.clustering --k 4
"""
import argparse
import json

import pandas as pd
from pyspark.ml import Pipeline
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.ml.feature import StandardScaler, VectorAssembler
from pyspark.sql import functions as F

from common import config
from common.spark import get_spark

# log-transform heavy-tailed counts so a few super-users don't dominate the distances
def cluster_features():
    return {
        "log_answers": F.log1p("n_answers"),
        "accuracy": F.col("accuracy"),
        "log_sessions": F.log1p("n_sessions"),
        "log_days_span": F.log1p("days_span"),
        "log_answers_per_session": F.log1p("answers_per_session"),
        "mean_elapsed_sec": F.col("mean_elapsed_sec"),
        "explanation_rate": F.col("explanation_rate"),
        "log_lectures": F.log1p("n_lectures"),
    }
PROFILE_COLS = ["n_answers", "accuracy", "n_sessions", "days_span", "answers_per_session",
                "mean_elapsed_sec", "explanation_rate", "n_lectures", "improvement"]


TRAITS = {  # feature -> (phrase when above average, phrase when below)
    "mean_elapsed_sec": ("slow answers", "fast answers"),
    "explanation_rate": ("reviews explanations", "rarely reviews explanations"),
    "log_lectures": ("watches lectures", None),
    "log_days_span": ("studies over many days", "short-lived"),
    "log_answers_per_session": ("long sessions", "short sessions"),
}


def describe(row, mean, std):
    """Plain-language label from z-scores: activity, accuracy, plus the most distinctive
    other trait. A starting point; the group should check it against the profile table."""
    z = {c: (row[f"z_{c}"] - mean[c]) / std[c] if std[c] else 0.0 for c in mean.index}
    act, acc = z["log_answers"], z["accuracy"]
    a = "Highly active" if act > 0.5 else ("Low activity" if act < -0.5 else "Moderately active")
    b = "high accuracy" if acc > 0.5 else ("low accuracy" if acc < -0.5 else "average accuracy")
    label = f"{a}, {b}"
    trait, tz = max(((t, z[t]) for t in TRAITS), key=lambda kv: abs(kv[1]))
    phrase = TRAITS[trait][0] if tz > 0 else TRAITS[trait][1]
    if abs(tz) > 0.75 and phrase:
        label += f", {phrase}"
    return label


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=0, help="force k (0 = choose by silhouette)")
    ap.add_argument("--min-answers", type=int, default=10)
    ap.add_argument("--kmin", type=int, default=2)
    ap.add_argument("--kmax", type=int, default=8)
    ap.add_argument("--seed", type=int, default=876)
    a = ap.parse_args()

    spark = get_spark("riiid-clustering")
    users = spark.read.parquet(str(config.USER_FEATURES_PATH)).filter(F.col("n_answers") >= a.min_answers)
    users = users.fillna({"mean_elapsed_sec": 25.0, "explanation_rate": 0.0})
    CLUSTER_FEATURES = cluster_features()
    for name, expr in CLUSTER_FEATURES.items():
        users = users.withColumn(name, expr)
    users = users.cache()
    prep = Pipeline(stages=[
        VectorAssembler(inputCols=list(CLUSTER_FEATURES), outputCol="raw"),
        StandardScaler(inputCol="raw", outputCol="features", withMean=True, withStd=True),
    ]).fit(users)
    data = prep.transform(users).cache()
    ev = ClusteringEvaluator(featuresCol="features", metricName="silhouette")

    rows, fitted = [], {}
    for k in range(a.kmin, a.kmax + 1):
        m = KMeans(k=k, seed=a.seed, maxIter=40).fit(data)
        sil = ev.evaluate(m.transform(data))
        rows.append({"k": k, "silhouette": round(sil, 4), "within_cluster_cost": m.summary.trainingCost})
        fitted[k] = m
        print(rows[-1])
    ksel = pd.DataFrame(rows)
    ksel.to_csv(config.OUTPUT_DIR / "k_selection.csv", index=False)
    k = a.k or int(ksel[ksel.k >= 3].sort_values("silhouette", ascending=False).iloc[0]["k"])
    model = fitted.get(k) or KMeans(k=k, seed=a.seed, maxIter=40).fit(data)

    assigned = model.transform(data).withColumnRenamed("prediction", "cluster")
    assigned.select("user_id", "cluster", *PROFILE_COLS).coalesce(1).write.mode("overwrite") \
        .parquet(str(config.OUTPUT_DIR / "clusters.parquet"))

    feat_names = list(CLUSTER_FEATURES)
    prof = assigned.groupBy("cluster").agg(
        F.count("*").alias("students"),
        *[F.avg(c).alias(c) for c in PROFILE_COLS],
        *[F.avg(c).alias(f"z_{c}") for c in feat_names],
    ).toPandas().sort_values("cluster")
    stats = users.select(feat_names).toPandas() if users.count() < 200_000 else \
        users.select(feat_names).sample(200_000 / users.count(), seed=a.seed).toPandas()
    mean, std = stats.mean(), stats.std()
    zcols = {f"z_{c}": c for c in feat_names}
    prof["label"] = prof.apply(lambda r: describe(r, mean, std), axis=1)
    prof["share_pct"] = (100 * prof["students"] / prof["students"].sum()).round(1)
    prof.drop(columns=list(zcols)).to_csv(config.OUTPUT_DIR / "cluster_profiles.csv", index=False)
    (config.OUTPUT_DIR / "clustering_info.json").write_text(json.dumps(
        {"k": k, "chosen_by": "forced" if a.k else "best silhouette for k>=3",
         "students_clustered": int(prof["students"].sum()), "min_answers": a.min_answers,
         "features": list(CLUSTER_FEATURES)}, indent=2))
    print(prof.drop(columns=list(zcols)).round(3).to_string())
    spark.stop()


if __name__ == "__main__":
    main()
