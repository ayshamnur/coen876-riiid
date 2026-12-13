"""Spark MLlib job: predict whether a student answers the next question correctly,
then turn the predictions into an at-risk score for every student.

Models: Logistic Regression, Random Forest, Gradient-Boosted Trees, compared with two
baselines (always predict "correct"; question difficulty alone). Train and test sets
hold DIFFERENT students. Main metric: ROC-AUC, because ~65% of answers are correct
and accuracy alone rewards always guessing "correct".

At-risk score: mean predicted probability of a correct answer over each student's
last N answers. Tiers: High risk < 0.55 <= Medium < 0.65 <= Low (change with flags).

    python -m analytics.train_models --train-frac 0.1      # 10% of training rows (full data)
"""
import argparse
import json
import time

import numpy as np
from pyspark.ml import Pipeline
from pyspark.ml.classification import GBTClassifier, LogisticRegression, RandomForestClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import StandardScaler, VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F

from common import config
from common.spark import get_spark

FEATURES = [
    "q_acc", "q_n_log", "part", "n_tags", "u_prior_n_log", "u_prior_acc", "u_recent_acc",
    "u_part_prior_acc", "u_part_prior_n_log", "q_seen_before", "lag_min_log", "is_first_bundle",
    "prior_elapsed_sec", "elapsed_missing", "prior_had_explanation", "bundle_size", "session_no_log",
]


def models(seed):
    assembler = VectorAssembler(inputCols=FEATURES, outputCol="raw_features")
    scaler = StandardScaler(inputCol="raw_features", outputCol="features", withMean=True)
    tree_assembler = VectorAssembler(inputCols=FEATURES, outputCol="features")
    return {
        "logistic_regression": Pipeline(stages=[assembler, scaler, LogisticRegression(
            labelCol="label", maxIter=50, regParam=0.0)]),
        "random_forest": Pipeline(stages=[tree_assembler, RandomForestClassifier(
            labelCol="label", numTrees=60, maxDepth=10, subsamplingRate=0.7, seed=seed)]),
        "gradient_boosted_trees": Pipeline(stages=[tree_assembler, GBTClassifier(
            labelCol="label", maxIter=60, maxDepth=6, stepSize=0.1, seed=seed)]),
    }


def evaluate(pred, name, seconds=None):
    auc = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="score",
                                        metricName="areaUnderROC").evaluate(pred)
    c = pred.agg(
        F.sum(F.when((F.col("prediction") == 1) & (F.col("label") == 1), 1).otherwise(0)).alias("tp"),
        F.sum(F.when((F.col("prediction") == 1) & (F.col("label") == 0), 1).otherwise(0)).alias("fp"),
        F.sum(F.when((F.col("prediction") == 0) & (F.col("label") == 0), 1).otherwise(0)).alias("tn"),
        F.sum(F.when((F.col("prediction") == 0) & (F.col("label") == 1), 1).otherwise(0)).alias("fn"),
    ).first()
    tp, fp, tn, fn = (int(c[k] or 0) for k in ("tp", "fp", "tn", "fn"))
    n = tp + fp + tn + fn

    def prf(tp_, fp_, fn_):
        p = tp_ / (tp_ + fp_) if tp_ + fp_ else 0.0
        r = tp_ / (tp_ + fn_) if tp_ + fn_ else 0.0
        return p, r, (2 * p * r / (p + r) if p + r else 0.0)

    p1, r1, f1 = prf(tp, fp, fn)        # class "correct"
    p0, r0, f0 = prf(tn, fn, fp)        # class "incorrect" (what a teacher cares about)
    out = {"model": name, "roc_auc": round(auc, 4), "accuracy": round((tp + tn) / n, 4),
           "precision_correct": round(p1, 4), "recall_correct": round(r1, 4), "f1_correct": round(f1, 4),
           "precision_incorrect": round(p0, 4), "recall_incorrect": round(r0, 4), "f1_incorrect": round(f0, 4),
           "confusion": {"tp": tp, "fp": fp, "tn": tn, "fn": fn}, "test_rows": n}
    if seconds is not None:
        out["train_seconds"] = round(seconds, 1)
    print(json.dumps({k: v for k, v in out.items() if k != "confusion"}))
    return out


def roc_points(pred, name, max_rows=200_000, seed=7):
    from sklearn.metrics import roc_curve
    n = pred.count()
    pdf = pred.sample(min(1.0, max_rows / max(n, 1)), seed=seed).select("label", "score").toPandas()
    fpr, tpr, _ = roc_curve(pdf["label"], pdf["score"])
    idx = np.linspace(0, len(fpr) - 1, min(200, len(fpr))).astype(int)
    return [{"model": name, "fpr": float(fpr[i]), "tpr": float(tpr[i])} for i in idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-frac", type=float, default=1.0, help="fraction of training rows to use")
    ap.add_argument("--test-frac", type=float, default=1.0, help="fraction of test rows to score")
    ap.add_argument("--models", default="logistic_regression,random_forest,gradient_boosted_trees")
    ap.add_argument("--risk-last-n", type=int, default=50)
    ap.add_argument("--high-pct", type=float, default=20.0, help="lowest X%% of students = High risk")
    ap.add_argument("--medium-pct", type=float, default=50.0, help="up to this percentile = Medium risk")
    ap.add_argument("--min-answers", type=int, default=10)
    ap.add_argument("--seed", type=int, default=876)
    a = ap.parse_args()

    spark = get_spark("riiid-models")
    feats = spark.read.parquet(str(config.INTERACTION_FEATURES_PATH))
    train = feats.filter("split = 'train'")
    test = feats.filter("split = 'test'")
    if a.train_frac < 1:
        train = train.sample(a.train_frac, seed=a.seed)
    if a.test_frac < 1:
        test = test.sample(a.test_frac, seed=a.seed)
    train = train.cache()
    test = test.cache()
    n_train, n_test = train.count(), test.count()
    print(f"train rows {n_train:,}  test rows {n_test:,}")

    results, roc, importances = [], [], []

    # ---- baselines ----
    base = test.withColumn("score", F.lit(1.0)).withColumn("prediction", F.lit(1.0))
    results.append(evaluate(base, "baseline_always_correct"))
    base = test.withColumn("score", F.col("q_acc")).withColumn("prediction", (F.col("q_acc") >= 0.5).cast("double"))
    results.append(evaluate(base, "baseline_question_difficulty"))
    roc += roc_points(base, "baseline_question_difficulty")

    best, best_auc, best_name = None, -1, None
    for name, pipe in models(a.seed).items():
        if name not in a.models.split(","):
            continue
        t = time.time()
        fitted = pipe.fit(train)
        secs = time.time() - t
        pred = fitted.transform(test).withColumn("score", vector_to_array("probability")[1])
        r = evaluate(pred, name, secs)
        results.append(r)
        roc += roc_points(pred, name)
        m = fitted.stages[-1]
        if hasattr(m, "featureImportances"):
            imp = m.featureImportances.toArray()
        else:
            imp = np.abs(m.coefficients.toArray())
            imp = imp / imp.sum() if imp.sum() else imp
        importances += [{"model": name, "feature": f, "importance": float(v)} for f, v in zip(FEATURES, imp)]
        if r["roc_auc"] > best_auc:
            best, best_auc, best_name = fitted, r["roc_auc"], name

    best.write().overwrite().save(str(config.MODEL_DIR / "best_model"))
    meta = {"best_model": best_name, "best_auc": best_auc, "features": FEATURES,
            "train_rows": n_train, "test_rows": n_test, "train_frac": a.train_frac,
            "results": results}
    (config.OUTPUT_DIR / "metrics.json").write_text(json.dumps(meta, indent=2))
    import pandas as pd
    pd.DataFrame(roc).to_csv(config.OUTPUT_DIR / "roc_curves.csv", index=False)
    pd.DataFrame(importances).to_csv(config.OUTPUT_DIR / "feature_importance.csv", index=False)

    # ---- at-risk scoring with the best model, on every student's last N answers ----
    # each student's last N answers, using the precomputed position (no extra shuffle)
    last = feats.filter(F.col("u_total_n") - F.col("u_prior_n") <= a.risk_last_n)
    scored = best.transform(last).withColumn("p", vector_to_array("probability")[1])
    users = spark.read.parquet(str(config.USER_FEATURES_PATH)).select(
        "user_id", "split", "n_answers", "accuracy", "acc_last_50", "n_sessions", "days_span")
    risk = (
        scored.groupBy("user_id").agg(F.avg("p").alias("predicted_success"),
                                      F.avg("label").alias("recent_accuracy"))
        .join(users, "user_id")
    )
    # one row per student (~400k): small enough to rank in pandas
    from analytics import risk_tiers
    tiers, rule = risk_tiers.assign(risk.toPandas(), a.high_pct, a.medium_pct, a.min_answers)
    print(risk_tiers.save(tiers, rule, last_n=a.risk_last_n).to_string(index=False))
    spark.stop()


if __name__ == "__main__":
    main()
