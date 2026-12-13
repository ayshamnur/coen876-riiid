"""Central configuration. Every value can be overridden with an environment variable
(or a .env file in the project root), so the same code runs on a laptop, in Docker,
or on a cluster without edits."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv():
    env_file = ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


_load_dotenv()

# ---- paths -------------------------------------------------------------
DATA_DIR = Path(os.getenv("DATA_DIR", ROOT / "data"))
RAW_DIR = DATA_DIR / "raw"
SAMPLE_DIR = DATA_DIR / "sample"
PROCESSED_DIR = DATA_DIR / "processed"
OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", ROOT / "outputs"))
MODEL_DIR = Path(os.getenv("MODEL_DIR", ROOT / "models"))

TRAIN_CSV = Path(os.getenv("TRAIN_CSV", RAW_DIR / "train.csv"))
QUESTIONS_CSV = Path(os.getenv("QUESTIONS_CSV", RAW_DIR / "questions.csv"))
LECTURES_CSV = Path(os.getenv("LECTURES_CSV", RAW_DIR / "lectures.csv"))

CLEAN_PATH = PROCESSED_DIR / "interactions_clean"
LECTURES_CLEAN_PATH = PROCESSED_DIR / "lectures_clean"
INTERACTION_FEATURES_PATH = PROCESSED_DIR / "interaction_features"
USER_FEATURES_PATH = PROCESSED_DIR / "user_features"

# ---- Kafka -------------------------------------------------------------
KAFKA_BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP", "localhost:9092")
KAFKA_TOPIC = os.getenv("KAFKA_TOPIC", "student_interactions")
KAFKA_PARTITIONS = int(os.getenv("KAFKA_PARTITIONS", "6"))
KAFKA_GROUP = os.getenv("KAFKA_GROUP", "riiid-mongo-loader")

# ---- MongoDB -----------------------------------------------------------
MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")
MONGO_DB = os.getenv("MONGO_DB", "riiid")
MONGO_COLLECTION = os.getenv("MONGO_COLLECTION", "interactions")
MONGO_SPARK_PACKAGE = os.getenv(
    "MONGO_SPARK_PACKAGE", "org.mongodb.spark:mongo-spark-connector_2.12:10.4.1"
)

# ---- Spark -------------------------------------------------------------
SPARK_MASTER = os.getenv("SPARK_MASTER", "local[*]")
SPARK_DRIVER_MEMORY = os.getenv("SPARK_DRIVER_MEMORY", "6g")
SPARK_SHUFFLE_PARTITIONS = os.getenv("SPARK_SHUFFLE_PARTITIONS", "")  # empty = Spark default + AQE

# ---- Train/test split --------------------------------------------------
# Students (not rows) are split, so no student appears in both sets.
TEST_USER_PCT = int(os.getenv("TEST_USER_PCT", "20"))

# The 10 columns of Riiid train.csv, in file order.
TRAIN_COLUMNS = [
    "row_id", "timestamp", "user_id", "content_id", "content_type_id",
    "task_container_id", "user_answer", "answered_correctly",
    "prior_question_elapsed_time", "prior_question_had_explanation",
]

for d in (RAW_DIR, SAMPLE_DIR, PROCESSED_DIR, OUTPUT_DIR, MODEL_DIR):
    d.mkdir(parents=True, exist_ok=True)
