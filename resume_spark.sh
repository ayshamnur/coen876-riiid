#!/usr/bin/env bash
# Continue the pipeline from the Spark stage, keeping the data already loaded in MongoDB.
# Each stage is skipped if its output already exists, so you can simply run this again
# after a failure and it picks up where it stopped. Run from the project root.
set -euo pipefail
export SPARK_DRIVER_MEMORY="${SPARK_DRIVER_MEMORY_RESUME:-7g}"   # 16 GB Mac: 7g Spark, 4g Docker
done_() { [ -f "$1/_SUCCESS" ] || [ -f "$1" ]; }

echo "== Stop Kafka (ingestion is finished) so Docker's memory goes to MongoDB"
docker compose stop kafka >/dev/null 2>&1 || true
rm -rf "${TMPDIR:-/tmp}"/blockmgr-* "${TMPDIR:-/tmp}"/spark-* 2>/dev/null || true
df -h ~ | tail -1

if done_ data/processed/interactions_clean && done_ outputs/cleaning_report.json; then
  echo "== 4a. Clean: already done, skipping"
else
  echo "== 4a. Spark: snapshot MongoDB (reused if complete) and clean"
  python -m processing.clean --source mongo --reuse-snapshot
  df -h ~ | tail -1
fi

if done_ data/processed/user_features; then
  echo "== 4b. Features: already done, skipping"
else
  echo "== 4b. Spark: build features"
  rm -rf data/processed/interaction_features data/processed/user_features
  python -m processing.features
  df -h ~ | tail -1
fi

echo "== 5. Analytics"
done_ outputs/risk_scores.parquet || python -m analytics.train_models --train-frac 0.1 --test-frac 0.25
done_ outputs/cluster_profiles.csv || python -m analytics.clustering
done_ outputs/insights/user_accuracy_hist.csv || python -m analytics.insights

echo "== 6. Scalability experiment (reads the Parquet snapshot of the MongoDB data)"
if ! done_ outputs/scalability.csv; then
  python -m benchmarks.run_scalability --sizes 25,50,100 --source parquet \
    --path data/processed/raw_from_mongo --label data_size
fi
python -m benchmarks.plot_scalability

echo "== Done. Start the dashboard with:  streamlit run dashboard/app.py"
