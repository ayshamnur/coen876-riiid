"""One benchmark run, started in its own process by run_scalability.py so that each
run gets a fresh Spark JVM and its memory can be measured cleanly.

Times three stages on a given share of students and core count:
  clean     read raw data, deduplicate, validate, join questions, write Parquet
  features  window features + joins, write Parquet
  query     a typical analytical query (accuracy per student and per part)
Prints one JSON line starting with RESULT.
"""
import argparse
import json
import shutil
import tempfile
import time

from pyspark.sql import functions as F

from common.spark import get_spark
from processing import clean as clean_job
from processing import features as feat_job


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="csv")
    ap.add_argument("--path")
    ap.add_argument("--user-pct", type=float, required=True)
    ap.add_argument("--cores", type=int, required=True)
    ap.add_argument("--driver-memory", default=None)
    ap.add_argument("--questions-source", default="csv")
    a = ap.parse_args()

    tmp = tempfile.mkdtemp(prefix="riiid_bench_")
    spark = get_spark(f"bench-{a.user_pct}-{a.cores}", with_mongo=(a.source == "mongo"),
                      master=f"local[{a.cores}]", driver_memory=a.driver_memory,
                      shuffle_partitions=str(max(8, a.cores * 4)))
    res = {"user_pct": a.user_pct, "cores": a.cores, "source": a.source, "stages": {}}
    try:
        t = time.time()
        clean_job.run(spark, a.source, a.path, a.questions_source, with_report=False,
                      out_clean=f"{tmp}/clean", out_lectures=f"{tmp}/lectures", user_pct=a.user_pct)
        res["stages"]["clean"] = time.time() - t
        rows = spark.read.parquet(f"{tmp}/clean").count()
        res["rows"] = rows

        t = time.time()
        # compute every feature but discard the output ("noop" sink): measures the processing
        # cost without needing several GB of free disk for each benchmark run
        inter, _ = feat_job.build(spark, f"{tmp}/clean", f"{tmp}/lectures", write=False)
        inter.write.format("noop").mode("overwrite").save()
        res["stages"]["features"] = time.time() - t

        t = time.time()
        df = spark.read.parquet(f"{tmp}/clean")
        df.groupBy("user_id").agg(F.avg("answered_correctly"), F.count("*")).write.format("noop").mode("overwrite").save()
        df.groupBy("part").agg(F.avg("answered_correctly"), F.avg("prior_elapsed_ms")).collect()
        res["stages"]["query"] = time.time() - t
    finally:
        spark.stop()
        shutil.rmtree(tmp, ignore_errors=True)
    print("RESULT " + json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
