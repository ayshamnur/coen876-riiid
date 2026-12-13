"""Generate a SYNTHETIC dataset with exactly the same files and columns as Riiid
(train.csv, questions.csv, lectures.csv). Use it to test the pipeline before the real
data is downloaded. Never report results from this data as findings.

Example:
    python -m scripts.generate_synthetic --users 3000 --out data/synthetic
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

N_QUESTIONS = 13523
N_LECTURES = 418
N_TAGS = 188


def make_questions(rng):
    part = rng.choice(np.arange(1, 8), N_QUESTIONS, p=[.07, .12, .11, .09, .4, .09, .12])
    n_tags = rng.integers(1, 5, N_QUESTIONS)
    tags = [" ".join(map(str, sorted(rng.choice(N_TAGS, k, replace=False)))) for k in n_tags]
    # parts 3/4 (long listening) and 7 (long reading) come in bundles of 3-5
    bundle_id, b, i = np.zeros(N_QUESTIONS, int), 0, 0
    while i < N_QUESTIONS:
        size = rng.integers(3, 6) if part[i] in (3, 4, 6, 7) else 1
        bundle_id[i:i + size] = i
        i += size
    return pd.DataFrame({
        "question_id": np.arange(N_QUESTIONS), "bundle_id": bundle_id,
        "correct_answer": rng.integers(0, 4, N_QUESTIONS), "part": part, "tags": tags,
    })


def make_lectures(rng):
    return pd.DataFrame({
        "lecture_id": np.sort(rng.choice(32000, N_LECTURES, replace=False)),
        "tag": rng.integers(0, N_TAGS, N_LECTURES),
        "part": rng.integers(1, 8, N_LECTURES),
        "type_of": rng.choice(["concept", "solving question", "intention", "starter"], N_LECTURES),
    })


def make_train(rng, n_users, questions, lectures):
    q_diff = rng.normal(0, 1, N_QUESTIONS) + (questions["part"].isin([5, 6, 7]).values * 0.3)
    bundles = questions.groupby("bundle_id")["question_id"].apply(list).to_dict()
    bundle_keys = np.array(list(bundles.keys()))
    lecture_ids = lectures["lecture_id"].values
    frames, row_offset = [], 0
    user_ids = rng.choice(2_147_000_000, n_users, replace=False)
    for uid in user_ids:
        ability = rng.normal(0.6, 1.0)
        learn = abs(rng.normal(0.15, 0.1))
        n_bundles = int(min(rng.pareto(1.1) * 15 + 1, 2500))
        rows, ts, prev_elapsed, prev_expl, attempts = [], 0, np.nan, None, 0
        for tc in range(n_bundles):
            if tc and rng.random() < 0.08:                      # new session: hours/days later
                ts += int(rng.exponential(36) * 3_600_000)
            else:
                ts += int(rng.exponential(25_000)) + 5_000
            if rng.random() < 0.02:                             # a lecture view
                rows.append((ts, uid, int(rng.choice(lecture_ids)), 1, tc, -1, -1, np.nan, None))
                continue
            qids = bundles[int(rng.choice(bundle_keys))]
            for q in qids:
                p = 1 / (1 + np.exp(-(ability - q_diff[q] + learn * np.log1p(attempts))))
                corr = int(rng.random() < p)
                ans = int(questions.at[q, "correct_answer"]) if corr else int(rng.integers(0, 4))
                rows.append((ts, uid, q, 0, tc, ans, corr, prev_elapsed, prev_expl))
                attempts += 1
            prev_elapsed = float(min(rng.gamma(2, 11_000) * len(qids) ** 0.3, 300_000))
            prev_expl = bool(rng.random() < 0.85)
        df = pd.DataFrame(rows, columns=[
            "timestamp", "user_id", "content_id", "content_type_id", "task_container_id",
            "user_answer", "answered_correctly", "prior_question_elapsed_time",
            "prior_question_had_explanation"])
        df.insert(0, "row_id", np.arange(row_offset, row_offset + len(df)))
        row_offset += len(df)
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    # Riiid stores the explanation flag as True/False/empty
    out["prior_question_had_explanation"] = out["prior_question_had_explanation"].map(
        {True: "True", False: "False"})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--users", type=int, default=3000)
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--seed", type=int, default=876)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    q = make_questions(rng)
    lec = make_lectures(rng)
    tr = make_train(rng, a.users, q, lec)
    q.to_csv(out / "questions.csv", index=False)
    lec.to_csv(out / "lectures.csv", index=False)
    tr.to_csv(out / "train.csv", index=False)
    print(f"SYNTHETIC data written to {out}: {len(tr):,} rows, {a.users:,} users")


if __name__ == "__main__":
    main()
