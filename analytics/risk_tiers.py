"""Assign at-risk tiers by RANK instead of fixed probability cut-offs.

A fixed cut-off (e.g. "below 55% predicted success") depends on how hard the questions
are and flagged almost half of all Riiid students. Ranking is what a school can act on:
  High risk   = the 20% of students with the lowest predicted success
  Medium risk = the next 30%
  Low risk    = the top 50%
Students with too few answers are not scored. The cut-offs actually used are saved in
outputs/metrics.json and shown on the dashboard.

Re-tier existing results without retraining (about a minute):
    python -m analytics.risk_tiers
    python -m analytics.risk_tiers --high-pct 10 --medium-pct 40
"""
import argparse
import json

import pandas as pd

from common import config

RISK_PATH = config.OUTPUT_DIR / "risk_scores.parquet"


def assign(df, high_pct=20.0, medium_pct=50.0, min_answers=10):
    scored = df["n_answers"] >= min_answers
    high_cut = float(df.loc[scored, "predicted_success"].quantile(high_pct / 100))
    med_cut = float(df.loc[scored, "predicted_success"].quantile(medium_pct / 100))
    tier = pd.Series("Low", index=df.index)
    tier[df["predicted_success"] < med_cut] = "Medium"
    tier[df["predicted_success"] < high_cut] = "High"
    tier[~scored] = "Not enough data"
    out = df.assign(risk_tier=tier)
    rule = {"method": "rank", "high_pct": high_pct, "medium_pct": medium_pct,
            "high_below": round(high_cut, 4), "medium_below": round(med_cut, 4),
            "min_answers": min_answers}
    return out, rule


def save(df, rule, last_n=None):
    import shutil
    if RISK_PATH.is_dir():                       # an older run wrote it as a Spark folder
        shutil.rmtree(RISK_PATH)
    df.to_parquet(RISK_PATH, index=False)
    summary = df.groupby("risk_tier").agg(students=("user_id", "size"),
                                          mean_accuracy=("accuracy", "mean"),
                                          mean_predicted_success=("predicted_success", "mean")).reset_index()
    summary.to_csv(config.OUTPUT_DIR / "risk_summary.csv", index=False)
    mpath = config.OUTPUT_DIR / "metrics.json"
    if mpath.exists():
        meta = json.loads(mpath.read_text())
        rule["last_n_answers"] = last_n or meta.get("risk_rule", {}).get("last_n_answers", 50)
        meta["risk_rule"] = rule
        mpath.write_text(json.dumps(meta, indent=2))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--high-pct", type=float, default=20.0)
    ap.add_argument("--medium-pct", type=float, default=50.0)
    ap.add_argument("--min-answers", type=int, default=10)
    a = ap.parse_args()
    df = pd.read_parquet(RISK_PATH)
    df, rule = assign(df, a.high_pct, a.medium_pct, a.min_answers)
    print(save(df, rule).to_string(index=False))
    print("cut-offs:", rule)


if __name__ == "__main__":
    main()
