"""Make a development sample of the real train.csv by keeping a random X% of STUDENTS
(not rows), so every kept student's full history stays intact for the time-window
features. Reads the 5 GB file in chunks, so it works on an 8 GB laptop.

Example:
    python -m scripts.make_sample --pct 1 --out data/sample/train_1pct.csv
"""
import argparse
import time

import pandas as pd

from common import config

DTYPES = {
    "row_id": "int64", "timestamp": "int64", "user_id": "int32", "content_id": "int16",
    "content_type_id": "int8", "task_container_id": "int16", "user_answer": "int8",
    "answered_correctly": "int8", "prior_question_elapsed_time": "float32",
    "prior_question_had_explanation": "object",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(config.TRAIN_CSV))
    ap.add_argument("--pct", type=float, default=1.0, help="percent of students to keep")
    ap.add_argument("--out", default=str(config.SAMPLE_DIR / "train_1pct.csv"))
    ap.add_argument("--chunksize", type=int, default=2_000_000)
    a = ap.parse_args()

    t0, kept, seen, first = time.time(), 0, 0, True
    for chunk in pd.read_csv(a.src, dtype=DTYPES, chunksize=a.chunksize):
        # deterministic per-student hash: the same students are picked every run
        h = (chunk["user_id"].astype("int64") * 2654435761) % 10_000
        part = chunk[h < a.pct * 100]
        part.to_csv(a.out, mode="w" if first else "a", header=first, index=False)
        first = False
        kept += len(part)
        seen += len(chunk)
        print(f"read {seen:,} rows, kept {kept:,}  ({time.time() - t0:.0f}s)", flush=True)
    print(f"done: {kept:,} rows -> {a.out}")


if __name__ == "__main__":
    main()
