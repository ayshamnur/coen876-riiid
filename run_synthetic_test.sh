#!/usr/bin/env bash
# Smoke test with NO Docker and NO Kaggle download: generates a small synthetic dataset
# shaped like Riiid and runs every Spark stage, the benchmark and the dashboard outputs.
# Results from synthetic data are for testing only; never put them in the report.
set -euo pipefail
export TRAIN_CSV=data/synthetic/train.csv
export QUESTIONS_CSV=data/synthetic/questions.csv
export LECTURES_CSV=data/synthetic/lectures.csv
export SPARK_SHUFFLE_PARTITIONS=8

python -m scripts.generate_synthetic --users 3000 --out data/synthetic
python -m processing.clean --source csv --path data/synthetic/train.csv
python -m processing.features
python -m analytics.train_models
python -m analytics.clustering
python -m analytics.insights
python -m benchmarks.run_scalability --sizes 25,50,100 --path data/synthetic/train.csv --label synthetic_test
python -m benchmarks.plot_scalability
echo "OK. Now: streamlit run dashboard/app.py   (delete outputs/ before the real run)"
