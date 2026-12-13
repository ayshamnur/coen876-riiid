#!/usr/bin/env bash
# Full pipeline on the real data: Kafka -> MongoDB -> Spark -> MLlib -> dashboard outputs.
# Run from the project root after `docker compose up -d` and with data in data/raw/.
# On Windows, run the same python commands one by one in WSL2 (recommended) or PowerShell.
set -euo pipefail

echo "== 1. Reset MongoDB and load reference tables"
python -m storage.setup_mongo --reset
python -m ingestion.load_reference

echo "== 2. Stream all interactions through Kafka into MongoDB"
python -m ingestion.consumer --workers 3 --label full_100pct --idle-timeout 60 &
CONSUMER=$!
python -m ingestion.producer
wait $CONSUMER

echo "== 2b. Free disk: delete the Kafka topic now that every record is safely in MongoDB"
docker exec kafka /opt/kafka/bin/kafka-topics.sh --bootstrap-server localhost:9092 \
  --delete --topic student_interactions || true
df -h ~ | tail -1

echo "== 3. Build indexes and record storage statistics"
python -m storage.setup_mongo --indexes --stats

echo "== 4. Spark: clean (reads from MongoDB) and build features"
df -h ~ | tail -1
python -m processing.clean --source mongo
python -m processing.features

echo "== 5. Analytics"
python -m analytics.train_models --train-frac 0.1 --test-frac 0.25
python -m analytics.clustering
python -m analytics.insights

echo "== 6. Scalability experiment and report charts"
python -m benchmarks.run_scalability --sizes 25,50,100 --label data_size
python -m benchmarks.plot_scalability

echo "== Done. Start the dashboard with:  streamlit run dashboard/app.py"
