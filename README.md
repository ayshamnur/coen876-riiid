# Scalable Big Data Analytics Platform for Student Performance Prediction and Learning Behaviour Analysis

COEN876 Big Data Analytics, Ahmadu Bello University, 2025/2026 · Group 6

An end-to-end Big Data pipeline on the **Riiid Answer Correctness** dataset (≈101 million student–question
interactions, ≈394,000 students, ≈5 GB uncompressed). It ingests the data as a stream with **Apache Kafka**,
stores it in **MongoDB**, processes and models it with **Apache Spark / Spark MLlib**, and presents the
results in an interactive **Streamlit + Plotly** dashboard.

![Architecture](docs/architecture.png)

## What each layer does and why we chose it

| Layer | Technology | Why this technology |
| --- | --- | --- |
| Source | Riiid CSVs (Kaggle) | Real educational log data, large enough (≈5 GB, 101M rows) that a single Pandas process struggles |
| Ingestion | Apache Kafka (KRaft, Docker) | Replays the log as a real event stream. Messages are keyed by `user_id`, so each student's events stay in order on one partition while 6 partitions let several consumers load in parallel. Kafka keeps messages until they are committed, so a crashed consumer resumes where it stopped |
| Storage | MongoDB 7 (Docker) | Document model fits semi-structured records (question `tags` are arrays, lecture and question events share one collection). Fast bulk inserts, compound index on (`user_id`, `timestamp`) for the main access pattern, and horizontal scaling by sharding on `user_id` |
| Processing | Apache Spark 3.5 (PySpark) | Runs window functions, joins and aggregations over 100M rows in parallel across all cores, spilling to disk instead of running out of memory. The same code runs on a cluster by changing `SPARK_MASTER` |
| Analytics | Spark MLlib | Logistic Regression, Random Forest, Gradient-Boosted Trees and K-Means trained inside Spark on the distributed data |
| Visualisation | Streamlit + Plotly | Interactive web dashboard written in Python, reading the Spark outputs and querying MongoDB live |

## Analytics

1. **Answer-correctness prediction** (`analytics/train_models.py`). Predicts whether a student answers the next question correctly. The Riiid data has no pass/fail label per student, so this per-answer prediction is the target. Evaluated with ROC-AUC, accuracy, precision, recall and F1 for both classes, on **students the model never saw** (80/20 split by student), against two baselines.
2. **At-risk students**. Each student's risk = the best model's mean predicted probability of answering correctly over their last 50 answers. High < 0.55 ≤ Medium < 0.65 ≤ Low. Thresholds are flags.
3. **Student segmentation** (`analytics/clustering.py`). K-Means on activity, accuracy, sessions, study span, answer speed, explanation use and lectures. k is chosen by silhouette score (elbow also recorded), and clusters are labelled after looking at their profiles.
4. **Learning behaviour and topic difficulty** (`analytics/insights.py`). Learning curve, effect of reviewing explanations, answer time vs accuracy, activity over days since start, session lengths, accuracy by TOEIC part, hardest tags and questions.

### Design decisions worth knowing for the oral exam

- **No future leakage.** Questions in a bundle share one timestamp, and the student sees the answers only after the bundle. History features are therefore computed per bundle using only earlier bundles (`rowsBetween(unboundedPreceding, -1)`). Question difficulty is measured on training students only.
- **Timestamps are relative.** `timestamp` counts milliseconds since each student's first event, not clock time. So there is no "hour of day" analysis; time is shown as days since the student started.
- **Lectures are separated.** Rows with `content_type_id = 1` are lecture views with `answered_correctly = -1`. They are removed before any accuracy is computed and used only as a "lectures watched" feature.
- **Exactly-once storage.** The consumer commits Kafka offsets only after MongoDB confirms the batch. If it crashes, Kafka re-delivers the batch, and because `_id = row_id`, MongoDB rejects the duplicates.
- **Why ROC-AUC.** About 65% of answers are correct, so always predicting "correct" already scores about 65% accuracy. ROC-AUC measures how well the model ranks right vs wrong answers.

## Repository layout

```
common/        config.py (all settings, overridable by env vars / .env), spark.py, records.py
scripts/       make_sample.py (1% student sample), generate_synthetic.py (test data)
ingestion/     producer.py (CSV -> Kafka), consumer.py (Kafka -> MongoDB), load_reference.py
storage/       setup_mongo.py (reset, indexes, storage statistics, query timings)
processing/    clean.py (Spark job 1), features.py (Spark job 2)
analytics/     train_models.py, clustering.py, insights.py
benchmarks/    run_scalability.py, bench_job.py, plot_scalability.py
dashboard/     app.py (Streamlit)
docs/          architecture.svg / .png
outputs/       results written by the jobs (read by the dashboard)
```

## Requirements

- Docker Desktop (for Kafka and MongoDB)
- Python 3.10 or 3.11 and Java 17 (or 11) for Spark
- For the full dataset: 16 GB RAM recommended (8 GB works with `SPARK_DRIVER_MEMORY=4g` and more patience), about 40 GB free disk (raw CSV, MongoDB, Parquet, Spark temp files)
- **Windows:** use WSL2 (Ubuntu). Spark on native Windows needs extra Hadoop binaries (`winutils.exe`) to write Parquet.

```bash
python -m venv .venv && source .venv/bin/activate      # Windows/WSL2 the same
pip install -r requirements.txt
cp .env.example .env                                   # edit memory if needed
```

## Step 0: test everything on synthetic data (no Docker, no download)

```bash
bash run_synthetic_test.sh
streamlit run dashboard/app.py
```
This generates a small dataset shaped like Riiid and runs every Spark stage, the models, the benchmark and the
dashboard. Use it to check your setup. **Delete `outputs/` afterwards; never report synthetic results.**

## Step 1: get the real data

Accept the competition rules at kaggle.com/c/riiid-test-answer-prediction, then:
```bash
pip install kaggle      # needs ~/.kaggle/kaggle.json (Kaggle > Settings > API > Create token)
kaggle competitions download -c riiid-test-answer-prediction -p data/raw
cd data/raw && unzip riiid-test-answer-prediction.zip && cd ../..
# a 1% student sample for fast development
python -m scripts.make_sample --pct 1 --out data/sample/train_1pct.csv
```

## Step 2: run the full pipeline

```bash
docker compose up -d                      # Kafka + MongoDB   (add --profile ui for Kafka UI :8080, Mongo Express :8081)
bash run_all.sh                           # or run the commands inside it one by one
streamlit run dashboard/app.py            # http://localhost:8501
```

`run_all.sh` does, in order:

| Step | Command | Output |
| --- | --- | --- |
| Reset storage, load reference tables | `python -m storage.setup_mongo --reset`, `python -m ingestion.load_reference` | `questions`, `lectures` collections |
| Stream data | `python -m ingestion.consumer --workers 3 --label full_100pct` and `python -m ingestion.producer` | `interactions` collection, `outputs/ingestion_metrics.csv` |
| Indexes and storage stats | `python -m storage.setup_mongo --indexes --stats` | `outputs/storage_stats.json` |
| Clean | `python -m processing.clean --source mongo` | `data/processed/interactions_clean`, `outputs/cleaning_report.json` |
| Features | `python -m processing.features` | `data/processed/interaction_features`, `user_features` |
| Models and risk | `python -m analytics.train_models --train-frac 0.1 --test-frac 0.25` | `outputs/metrics.json`, `roc_curves.csv`, `feature_importance.csv`, `risk_scores.parquet` |
| Clusters | `python -m analytics.clustering` | `outputs/cluster_profiles.csv`, `k_selection.csv`, `clusters.parquet` |
| Insights | `python -m analytics.insights` | `outputs/insights/*.csv` |
| Scalability | `python -m benchmarks.run_scalability --sizes 25,50,100` then `python -m benchmarks.plot_scalability` | `outputs/scalability.csv`, `outputs/figures/*.png` |

`--train-frac 0.1` trains on 10% of the ≈80M training rows (≈8M rows) so Random Forest and GBT finish on a
laptop. Raise it if you have the time and memory; report the fraction you used.

## Mandatory scalability experiment

**Spark pipeline** (time, throughput, peak memory at 25/50/100% of students):
```bash
python -m benchmarks.run_scalability --sizes 25,50,100 --label data_size
# optional, where resources permit: effect of CPU cores on the full data
python -m benchmarks.run_scalability --sizes 100 --cores 1,2,4,8 --label cores
python -m benchmarks.plot_scalability
```
Each run starts a fresh Spark process; memory is the peak resident memory of the Python driver plus the Spark
JVM. Sampling is by student, so every kept student's full history is processed.

**Ingestion** (Kafka → MongoDB throughput at 25/50/100%): use a separate topic and consumer group per size so
each run starts empty:
```bash
for p in 25 50 100; do
  python -m storage.setup_mongo --reset
  python -m ingestion.consumer --topic ingest_$p --group loader_$p --label ingest_${p}pct &
  python -m ingestion.producer --topic ingest_$p --user-pct $p
  wait
done
```
(Then reload the full data with `run_all.sh` step 2 so MongoDB holds 100% again.)

## Live demo (5 minutes)

1. `docker compose --profile ui up -d`; open Kafka UI (http://localhost:8080) and the dashboard.
2. Start a consumer: `python -m ingestion.consumer --workers 1 --topic demo --group demo --label demo`.
3. Stream slowly so the audience sees it: `python -m ingestion.producer --topic demo --rate 200 --limit 20000`.
4. In the dashboard's **Live pipeline** tab press **Refresh** to watch the document count and rate climb.
5. Walk through **Prediction → At-risk students** (look up one student) **→ Segments → Scalability**.

Back-up: all dashboard tabs except Live pipeline read pre-computed files, so they work even if Kafka or
MongoDB fails during the demo.

## Troubleshooting

- **`java` not found / Spark fails to start:** install Java 17 and set `JAVA_HOME`.
- **Out of memory in Spark:** raise `SPARK_DRIVER_MEMORY` if RAM allows (leave ~2 GB for the OS and MongoDB), close other programs, or reduce `--train-frac`.
- **Mongo Spark connector download fails:** the first `--source mongo` run downloads the connector from Maven; it needs internet once.
- **Consumer exits immediately:** it stops after `--idle-timeout` seconds with no messages; start it right before the producer or raise the timeout.
- **Kafka connection refused:** wait ~20 s after `docker compose up -d` for the broker to start.
