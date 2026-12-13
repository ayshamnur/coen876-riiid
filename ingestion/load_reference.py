"""Load the two small reference tables (questions, lectures) into MongoDB through the
Python API. Tags are stored as real arrays, e.g. {"question_id": 5, "tags": [151, 26]},
which MongoDB's document model handles natively.

    python -m ingestion.load_reference
"""
import argparse

import pandas as pd
from pymongo import MongoClient

from common import config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default=str(config.QUESTIONS_CSV))
    ap.add_argument("--lectures", default=str(config.LECTURES_CSV))
    a = ap.parse_args()
    db = MongoClient(config.MONGO_URI)[config.MONGO_DB]

    q = pd.read_csv(a.questions)
    q["tags"] = q["tags"].fillna("").map(lambda s: [int(t) for t in str(s).split()])
    docs = q.to_dict("records")
    for d in docs:
        d["_id"] = int(d["question_id"])
    db.questions.drop()
    db.questions.insert_many(docs)
    db.questions.create_index("part")

    lec = pd.read_csv(a.lectures)
    docs = lec.to_dict("records")
    for d in docs:
        d["_id"] = int(d["lecture_id"])
    db.lectures.drop()
    db.lectures.insert_many(docs)
    print(f"loaded {db.questions.count_documents({}):,} questions, "
          f"{db.lectures.count_documents({}):,} lectures")


if __name__ == "__main__":
    main()
