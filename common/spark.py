"""One place that builds the SparkSession, so every job uses the same settings."""
import os
import sys

from pyspark.sql import SparkSession
from pyspark.sql import types as T

from common import config


def get_spark(app_name: str, with_mongo: bool = False, master: str | None = None,
              driver_memory: str | None = None, shuffle_partitions: str | None = None):
    # Make Spark's Python workers use the same interpreter as the driver.
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)

    master = master or config.SPARK_MASTER
    # local[N] gives up on the first task failure; local[N,4] retries a failed task up to
    # 4 times (e.g. a dropped MongoDB connection), as a real cluster would.
    if master.startswith("local[") and "," not in master:
        master = master[:-1] + ",4]"
    b = (
        SparkSession.builder.appName(app_name)
        .master(master)
        .config("spark.driver.memory", driver_memory or config.SPARK_DRIVER_MEMORY)
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.adaptive.coalescePartitions.enabled", "true")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.ui.showConsoleProgress", "false")
        # smaller temporary shuffle/spill files on disk
        .config("spark.io.compression.codec", "zstd")
        # delete shuffle files of finished jobs promptly
        .config("spark.cleaner.periodicGC.interval", "2min")
        # Window functions hold one student's whole history at a time. Riiid's heaviest
        # student has ~18k answers (a few MB); the default 4,096-row limit forces a
        # spill-sorter per window that runs out of memory with many parallel tasks.
        .config("spark.sql.windowExec.buffer.in.memory.threshold", "100000")
        .config("spark.sql.windowExec.buffer.spill.threshold", "100000")
    )
    if os.getenv("SPARK_LOCAL_DIR"):
        b = b.config("spark.local.dir", os.getenv("SPARK_LOCAL_DIR"))
    sp = shuffle_partitions or config.SPARK_SHUFFLE_PARTITIONS
    if sp:
        b = b.config("spark.sql.shuffle.partitions", sp)
    if with_mongo:
        b = (
            b.config("spark.jars.packages", config.MONGO_SPARK_PACKAGE)
            .config("spark.mongodb.read.connection.uri", config.MONGO_URI)
            .config("spark.mongodb.write.connection.uri", config.MONGO_URI)
        )
    spark = b.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    return spark


# Explicit schema: avoids a full pass over 100M rows to infer types.
RAW_SCHEMA = T.StructType([
    T.StructField("row_id", T.LongType()),
    T.StructField("timestamp", T.LongType()),
    T.StructField("user_id", T.LongType()),
    T.StructField("content_id", T.IntegerType()),
    T.StructField("content_type_id", T.IntegerType()),
    T.StructField("task_container_id", T.IntegerType()),
    T.StructField("user_answer", T.IntegerType()),
    T.StructField("answered_correctly", T.IntegerType()),
    T.StructField("prior_question_elapsed_time", T.DoubleType()),
    T.StructField("prior_question_had_explanation", T.BooleanType()),
])


def read_raw(spark, source: str, path: str | None = None):
    """Read raw interactions either from MongoDB (the normal pipeline) or straight
    from a CSV (used for development on the sample and as a comparison)."""
    if source == "mongo":
        df = (
            spark.read.format("mongodb")
            .option("database", config.MONGO_DB)
            .option("collection", config.MONGO_COLLECTION)
            .schema(RAW_SCHEMA)
            .load()
        )
    elif source == "csv":
        df = spark.read.csv(str(path or config.TRAIN_CSV), header=True, schema=RAW_SCHEMA)
    elif source == "parquet":
        df = spark.read.parquet(str(path))
    else:
        raise ValueError(f"unknown source {source}")
    return df


def read_questions(spark, source: str = "csv"):
    if source == "mongo":
        return (
            spark.read.format("mongodb").option("database", config.MONGO_DB)
            .option("collection", "questions").load().drop("_id")
        )
    return spark.read.csv(str(config.QUESTIONS_CSV), header=True, inferSchema=True)
