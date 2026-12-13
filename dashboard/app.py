"""Streamlit dashboard for the Riiid Big Data platform.

    streamlit run dashboard/app.py

Reads the results written by the Spark jobs (outputs/) and, on the Live pipeline tab,
queries MongoDB directly to show ingestion progress.
"""
import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import config  # noqa: E402

OUT = config.OUTPUT_DIR
INS = OUT / "insights"
TIER_COLORS = {"High": "#d64545", "Medium": "#e8a33d", "Low": "#3a9d5d", "Not enough data": "#9aa0a6"}
TIER_ORDER = ["High", "Medium", "Low", "Not enough data"]
SECTION_COLORS = {"Listening": "#2f6fd6", "Reading": "#e8a33d"}
PART_NAMES = {1: "1 Photographs", 2: "2 Question-Response", 3: "3 Conversations", 4: "4 Talks",
              5: "5 Incomplete sentences", 6: "6 Text completion", 7: "7 Reading passages"}

st.set_page_config(page_title="Riiid Education Analytics", layout="wide")


# ---------------------------------------------------------------- loaders
@st.cache_data
def csv(path):
    p = Path(path)
    return pd.read_csv(p) if p.exists() else None


@st.cache_data
def pq(path):
    p = Path(path)
    return pd.read_parquet(p) if p.exists() else None


@st.cache_data
def js(path):
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else None


def missing(what, cmd):
    st.info(f"No {what} yet. Run `{cmd}` first.")


def fmt(n):
    return f"{n:,.0f}" if isinstance(n, (int, float)) else str(n)


def nice(fig, h=360):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=40, b=10), legend_title_text="")
    return fig


# ---------------------------------------------------------------- header
st.title("Student performance and learning behaviour")
st.caption("COEN876 Big Data Analytics · Riiid dataset · Kafka → MongoDB → Spark/MLlib → Streamlit")

tabs = st.tabs(["Overview", "Prediction", "At-risk students", "Segments",
                "Learning behaviour", "Topics", "Scalability", "Live pipeline"])

# ---------------------------------------------------------------- overview
with tabs[0]:
    ov = js(INS / "overview.json")
    if ov is None:
        missing("overview", "python -m analytics.insights")
    else:
        c = st.columns(5)
        c[0].metric("Raw records", fmt(ov.get("raw_rows") or ov["answers"] + ov["lecture_views"]))
        c[1].metric("Students", fmt(ov["students"]))
        c[2].metric("Questions answered", fmt(ov["answers"]))
        c[3].metric("Lecture views", fmt(ov["lecture_views"]))
        c[4].metric("Overall accuracy", f"{ov['overall_accuracy']:.1%}")
        left, right = st.columns(2)
        h = csv(INS / "user_accuracy_hist.csv")
        if h is not None:
            fig = px.bar(h, x="accuracy_bin", y="count", title="Students by overall accuracy (≥10 answers)",
                         labels={"accuracy_bin": "accuracy", "count": "students"})
            fig.update_xaxes(tickformat=".0%")
            left.plotly_chart(nice(fig), width="stretch")
        cr = js(OUT / "cleaning_report.json")
        if cr:
            right.subheader("Data cleaning (Spark)")
            rows = [("Raw rows read", cr.get("rows_in")), ("Duplicates removed", cr.get("duplicates_removed")),
                    ("Invalid rows removed", cr.get("invalid_removed")), ("Lecture views separated", cr.get("lecture_rows")),
                    ("Missing elapsed time (filled with median)", cr.get("elapsed_missing")),
                    ("Elapsed time over 300 s (capped)", cr.get("elapsed_over_cap")),
                    ("Missing explanation flag (set to False)", cr.get("explanation_missing")),
                    ("Answer rows after cleaning", cr.get("answer_rows_out"))]
            right.dataframe(pd.DataFrame(rows, columns=["Step", "Rows"]).assign(Rows=lambda d: d.Rows.map(fmt)),
                            hide_index=True, width="stretch")
            right.caption(f"Cleaning took {cr.get('seconds', 0):,.0f} s on Spark.")

# ---------------------------------------------------------------- prediction
with tabs[1]:
    m = js(OUT / "metrics.json")
    if m is None:
        missing("model results", "python -m analytics.train_models")
    else:
        st.markdown(f"**Task:** predict whether a student answers the next question correctly. "
                    f"Train and test sets contain different students "
                    f"({m['train_rows']:,} training rows, {m['test_rows']:,} test rows). "
                    f"Best model: **{m['best_model'].replace('_', ' ')}**, ROC-AUC **{m['best_auc']:.3f}**.")
        res = pd.DataFrame([{k: v for k, v in r.items() if k != "confusion"} for r in m["results"]])
        res["model"] = res["model"].str.replace("_", " ")
        left, right = st.columns(2)
        fig = px.bar(res.sort_values("roc_auc"), x="roc_auc", y="model", orientation="h", text="roc_auc",
                     title="ROC-AUC on unseen students (0.5 = guessing)")
        fig.update_traces(texttemplate="%{text:.3f}")
        fig.update_xaxes(range=[0.45, 1])
        left.plotly_chart(nice(fig), width="stretch")
        roc = csv(OUT / "roc_curves.csv")
        if roc is not None:
            roc = roc.assign(model=roc["model"].str.replace("_", " "))
            fig = px.line(roc, x="fpr", y="tpr", color="model", title="ROC curves",
                          labels={"fpr": "false positive rate", "tpr": "true positive rate"})
            fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(dash="dash", color="grey"))
            right.plotly_chart(nice(fig), width="stretch")
        show = res[["model", "roc_auc", "accuracy", "precision_incorrect", "recall_incorrect", "f1_incorrect",
                    "precision_correct", "recall_correct", "f1_correct"] +
                   (["train_seconds"] if "train_seconds" in res else [])]
        st.dataframe(show, hide_index=True, width="stretch")
        st.caption("The 'incorrect' columns measure how well each model catches wrong answers, "
                   "which matters most for spotting students who struggle.")
        fi = csv(OUT / "feature_importance.csv")
        if fi is not None:
            left, right = st.columns(2)
            mod = left.selectbox("Feature importance for", sorted(fi["model"].unique()),
                                 index=sorted(fi["model"].unique()).index(m["best_model"])
                                 if m["best_model"] in fi["model"].unique() else 0)
            f = fi[fi.model == mod].sort_values("importance")
            fig = px.bar(f, x="importance", y="feature", orientation="h", title=f"What drives {mod.replace('_', ' ')}")
            left.plotly_chart(nice(fig, 480), width="stretch")
            best = next(r for r in m["results"] if r["model"] == m["best_model"])["confusion"]
            z = [[best["tn"], best["fp"]], [best["fn"], best["tp"]]]
            fig = go.Figure(go.Heatmap(z=z, x=["predicted wrong", "predicted right"], y=["actually wrong", "actually right"],
                                       text=[[fmt(v) for v in r] for r in z], texttemplate="%{text}",
                                       colorscale="Blues", showscale=False))
            fig.update_layout(title="Confusion matrix (best model)")
            right.plotly_chart(nice(fig, 480), width="stretch")

# ---------------------------------------------------------------- at risk
with tabs[2]:
    risk = pq(OUT / "risk_scores.parquet")
    m = js(OUT / "metrics.json")
    if risk is None:
        missing("risk scores", "python -m analytics.train_models")
    else:
        rule = (m or {}).get("risk_rule", {})
        if rule.get("method") == "rank":
            st.markdown(f"Risk = the best model's average predicted chance of answering correctly over each student's "
                        f"last {rule.get('last_n_answers', 50)} answers, ranked across all students. "
                        f"**High** = lowest {rule['high_pct']:.0f}% (predicted success below {rule['high_below']:.0%}), "
                        f"**Medium** = up to the {rule['medium_pct']:.0f}th percentile (below {rule['medium_below']:.0%}), "
                        f"**Low** = the rest. Students with fewer than {rule.get('min_answers', 10)} answers are not scored.")
        else:
            st.markdown(f"Risk = the best model's average predicted chance of answering correctly over each student's "
                        f"last {rule.get('last_n_answers', 50)} answers. **High** below {rule.get('high_below', 0.55):.0%}, "
                        f"**Medium** below {rule.get('medium_below', 0.65):.0%}, otherwise **Low**. "
                        f"Students with fewer than {rule.get('min_answers', 10)} answers are not scored.")
        counts = risk["risk_tier"].value_counts().reindex(TIER_ORDER).fillna(0).reset_index()
        counts.columns = ["risk_tier", "students"]
        c = st.columns(4)
        for i, t in enumerate(TIER_ORDER):
            n = int(counts.loc[counts.risk_tier == t, "students"].iloc[0])
            c[i].metric(f"{t} risk" if t != "Not enough data" else t, fmt(n), f"{n / len(risk):.1%} of students",
                        delta_color="off")
        left, right = st.columns([1, 1])
        fig = px.bar(counts, x="risk_tier", y="students", color="risk_tier", color_discrete_map=TIER_COLORS,
                     title="Students by risk tier")
        fig.update_layout(showlegend=False)
        left.plotly_chart(nice(fig), width="stretch")
        scored = risk[risk.risk_tier != "Not enough data"]
        samp = scored.sample(min(len(scored), 5000), random_state=1)
        fig = px.scatter(samp, x="n_answers", y="predicted_success", color="risk_tier", log_x=True, opacity=0.6,
                         color_discrete_map=TIER_COLORS, title="Predicted success vs activity (sample)",
                         labels={"n_answers": "questions answered (log)", "predicted_success": "predicted success"})
        right.plotly_chart(nice(fig), width="stretch")

        st.subheader("Students to follow up")
        f1, f2 = st.columns(2)
        tiers = f1.multiselect("Risk tier", TIER_ORDER[:3], default=["High"])
        min_ans = f2.slider("Minimum questions answered", 10, 1000, 50, step=10)
        view = risk[risk.risk_tier.isin(tiers) & (risk.n_answers >= min_ans)].sort_values("predicted_success")
        st.dataframe(view[["user_id", "risk_tier", "predicted_success", "recent_accuracy", "accuracy", "n_answers",
                           "n_sessions", "days_span"]].head(500), hide_index=True, width="stretch")
        st.caption(f"{len(view):,} students match; showing up to 500, lowest predicted success first.")

        st.subheader("Look up a student")
        uid = st.text_input("user_id")
        if uid.strip():
            try:
                r = risk[risk.user_id == int(uid)]
            except ValueError:
                r = risk.iloc[0:0]
            if r.empty:
                st.warning("Student not found.")
            else:
                r = r.iloc[0]
                c = st.columns(5)
                c[0].metric("Risk tier", r.risk_tier)
                c[1].metric("Predicted success", f"{r.predicted_success:.1%}")
                c[2].metric("Overall accuracy", f"{r.accuracy:.1%}")
                c[3].metric("Questions answered", fmt(r.n_answers))
                cl = pq(OUT / "clusters.parquet")
                prof = csv(OUT / "cluster_profiles.csv")
                if cl is not None and prof is not None and int(uid) in set(cl.user_id):
                    k = int(cl.loc[cl.user_id == int(uid), "cluster"].iloc[0])
                    c[4].metric("Segment", f"Cluster {k}")
                    st.caption(prof.loc[prof.cluster == k, "label"].iloc[0])

# ---------------------------------------------------------------- segments
with tabs[3]:
    prof = csv(OUT / "cluster_profiles.csv")
    ks = csv(OUT / "k_selection.csv")
    info = js(OUT / "clustering_info.json")
    if prof is None:
        missing("clusters", "python -m analytics.clustering")
    else:
        st.markdown(f"K-Means on {info['students_clustered']:,} students with ≥{info['min_answers']} answers. "
                    f"k = **{info['k']}** ({info['chosen_by']}).")
        left, right = st.columns(2)
        if ks is not None:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=ks.k, y=ks.silhouette, name="silhouette (higher = better)", mode="lines+markers",
                                     line=dict(color="#1f6feb")))
            fig.add_trace(go.Scatter(x=ks.k, y=ks.within_cluster_cost, name="within-cluster cost (elbow)",
                                     mode="lines+markers", yaxis="y2", line=dict(color="#e8a33d", dash="dot")))
            fig.update_layout(title="Choosing k", xaxis_title="k",
                              yaxis=dict(title="silhouette"), yaxis2=dict(title="cost", overlaying="y", side="right"),
                              legend=dict(orientation="h", y=-0.25))
            left.plotly_chart(nice(fig), width="stretch")
        prof["name"] = "C" + prof["cluster"].astype(str) + ": " + prof["label"]
        fig = px.bar(prof.sort_values("students"), x="students", y="name", orientation="h", text="share_pct",
                     title="Cluster sizes")
        fig.update_traces(texttemplate="%{text}%")
        fig.update_yaxes(title="")
        right.plotly_chart(nice(fig), width="stretch")
        st.dataframe(prof.drop(columns=["name"]).round(3), hide_index=True, width="stretch")
        cl = pq(OUT / "clusters.parquet")
        if cl is not None:
            s = cl.sample(min(len(cl), 6000), random_state=1).merge(prof[["cluster", "name"]], on="cluster")
            fig = px.scatter(s, x="n_answers", y="accuracy", color="name", log_x=True, opacity=0.55,
                             title="Students by activity and accuracy, coloured by cluster (sample)",
                             labels={"n_answers": "questions answered (log)"})
            st.plotly_chart(nice(fig, 460), width="stretch")

# ---------------------------------------------------------------- behaviour
with tabs[4]:
    lc = csv(INS / "learning_curve.csv")
    if lc is None:
        missing("behaviour results", "python -m analytics.insights")
    else:
        st.caption("Riiid timestamps count milliseconds since each student's first activity, so time is shown "
                   "as days since the student started, not as calendar dates or hours of the day.")
        left, right = st.columns(2)
        fig = px.line(lc, x="questions_answered_before", y="accuracy", markers=True,
                      title="Accuracy rises with practice", labels={"questions_answered_before": "questions answered before"})
        fig.update_yaxes(tickformat=".0%")
        left.plotly_chart(nice(fig), width="stretch")
        ad = csv(INS / "activity_by_day.csv")
        if ad is not None:
            fig = px.bar(ad, x="day", y="active_students", title="Active students by day since they started",
                         labels={"day": "days since first activity", "active_students": "active students"})
            right.plotly_chart(nice(fig), width="stretch")
        left, right = st.columns(2)
        ee = csv(INS / "explanation_effect.csv")
        if ee is not None:
            ee["previous explanation viewed"] = ee["prior_had_explanation"].map({1: "yes", 0: "no"})
            fig = px.bar(ee, x="previous explanation viewed", y="accuracy", text="accuracy",
                         title="Accuracy after viewing / skipping the explanation")
            fig.update_traces(texttemplate="%{text:.1%}")
            fig.update_yaxes(tickformat=".0%")
            left.plotly_chart(nice(fig), width="stretch")
        ev = csv(INS / "elapsed_vs_accuracy.csv")
        if ev is not None:
            fig = px.line(ev, x="elapsed_sec_bin", y="accuracy", markers=True,
                          title="Accuracy by time spent on the previous question",
                          labels={"elapsed_sec_bin": "seconds on previous question (5 s bins, 120 = 120+)"})
            fig.update_yaxes(tickformat=".0%")
            right.plotly_chart(nice(fig), width="stretch")
        sl = csv(INS / "session_lengths.csv")
        if sl is not None:
            fig = px.bar(sl, x="answers_per_session", y="count", title="Average questions per study session",
                         labels={"answers_per_session": "questions per session (100 = 100+)", "count": "students"})
            st.plotly_chart(nice(fig), width="stretch")

# ---------------------------------------------------------------- topics
with tabs[5]:
    pdiff = csv(INS / "part_difficulty.csv")
    if pdiff is None:
        missing("topic results", "python -m analytics.insights")
    else:
        pdiff["TOEIC part"] = pdiff["part"].map(PART_NAMES).fillna(pdiff["part"].astype(str))
        pdiff["section"] = pdiff["part"].map(lambda p: "Listening" if p <= 4 else "Reading")
        left, right = st.columns(2)
        fig = px.bar(pdiff.sort_values("accuracy"), x="accuracy", y="TOEIC part", color="section", orientation="h",
                     color_discrete_map=SECTION_COLORS,
                     text="accuracy", title="Accuracy by TOEIC part")
        fig.update_traces(texttemplate="%{text:.1%}")
        fig.update_xaxes(tickformat=".0%")
        left.plotly_chart(nice(fig), width="stretch")
        fig = px.bar(pdiff, x="TOEIC part", y="answers", color="section", title="Questions answered by part",
                     color_discrete_map=SECTION_COLORS)
        right.plotly_chart(nice(fig), width="stretch")
        left, right = st.columns(2)
        ht = csv(INS / "hardest_tags.csv")
        if ht is not None:
            ht["tag"] = "tag " + ht["tag"].astype(str)
            fig = px.bar(ht.head(15).iloc[::-1], x="accuracy", y="tag", orientation="h", hover_data=["answers", "part"],
                         title="Hardest skills (tags), lowest accuracy")
            fig.update_xaxes(tickformat=".0%")
            left.plotly_chart(nice(fig, 460), width="stretch")
        hq = csv(INS / "hardest_questions.csv")
        if hq is not None:
            right.markdown("**Hardest individual questions**")
            right.dataframe(hq.head(15).assign(accuracy=lambda d: d.accuracy.map("{:.1%}".format)),
                            hide_index=True, width="stretch")

# ---------------------------------------------------------------- scalability
with tabs[6]:
    sc = csv(OUT / "scalability.csv")
    if sc is None:
        missing("benchmark results", "python -m benchmarks.run_scalability")
    else:
        if sc["label"].fillna("").nunique() > 1:
            lab = st.selectbox("Benchmark run", sorted(sc["label"].fillna("").unique()), index=0)
            sc = sc[sc["label"].fillna("") == lab]
        agg = sc.groupby(["cores", "user_pct", "stage"], as_index=False).agg(
            rows=("rows", "mean"), seconds=("seconds", "mean"), rows_per_sec=("rows_per_sec", "mean"),
            peak_mem_mb=("peak_mem_mb", "mean"))
        cores = st.selectbox("CPU cores", sorted(agg.cores.unique(), reverse=True))
        a = agg[agg.cores == cores]
        tot = a[a.stage == "total"].sort_values("rows")
        c = st.columns(3)
        fig = px.line(a[a.stage != "total"].sort_values("rows"), x="rows", y="seconds", color="stage", markers=True,
                      title="Execution time vs records")
        fig.update_yaxes(rangemode="tozero")
        fig.add_trace(go.Scatter(x=tot.rows, y=tot.seconds, name="total", mode="lines+markers",
                                 line=dict(color="black", width=3)))
        if len(tot) >= 2:
            fig.add_trace(go.Scatter(x=tot.rows, y=tot.seconds.iloc[0] * tot.rows / tot.rows.iloc[0],
                                     name="linear (ideal)", line=dict(dash="dash", color="grey")))
        c[0].plotly_chart(nice(fig), width="stretch")
        fig = px.line(tot, x="rows", y="rows_per_sec", markers=True, title="Throughput (records/second)")
        fig.update_yaxes(rangemode="tozero")
        c[1].plotly_chart(nice(fig), width="stretch")
        fig = px.line(tot, x="rows", y="peak_mem_mb", markers=True, title="Peak memory (MB)")
        fig.update_yaxes(rangemode="tozero")
        c[2].plotly_chart(nice(fig), width="stretch")
        full = agg[(agg.stage == "total") & (agg.user_pct == agg.user_pct.max())].sort_values("cores")
        if full.cores.nunique() >= 2:
            full = full.assign(speedup=full.seconds.iloc[0] / full.seconds)
            fig = px.line(full, x="cores", y="speedup", markers=True, title="Speed-up from more CPU cores (full data)")
            fig.add_trace(go.Scatter(x=full.cores, y=full.cores / full.cores.iloc[0], name="ideal",
                                     line=dict(dash="dash", color="grey")))
            st.plotly_chart(nice(fig), width="stretch")
        st.dataframe(agg.sort_values(["cores", "user_pct", "stage"]), hide_index=True, width="stretch")
    im = csv(OUT / "ingestion_metrics.csv")
    if im is not None:
        st.subheader("Ingestion: Kafka → MongoDB")
        st.dataframe(im, hide_index=True, width="stretch")
        if len(im) >= 2:
            fig = px.line(im.sort_values("records_stored"), x="records_stored", y="records_per_sec", markers=True,
                          title="Ingestion throughput vs records loaded")
            fig.update_yaxes(rangemode="tozero")
            st.plotly_chart(nice(fig), width="stretch")
    ss = js(OUT / "storage_stats.json")
    if ss:
        st.subheader("Storage: MongoDB")
        c = st.columns(4)
        c[0].metric("Documents", fmt(ss["documents"]))
        c[1].metric("Data size", f"{ss['data_size_gb']:.2f} GB")
        c[2].metric("On disk (compressed)", f"{ss['storage_size_gb_on_disk']:.2f} GB")
        c[3].metric("Index size", f"{ss['index_size_gb']:.2f} GB")
        if ss.get("query_timings"):
            st.json(ss["query_timings"])

# ---------------------------------------------------------------- live
with tabs[7]:
    st.markdown("Live view of MongoDB while the Kafka consumer is loading data. Press **Refresh** to update.")
    st.button("Refresh")
    try:
        from pymongo import MongoClient
        client = MongoClient(config.MONGO_URI, serverSelectionTimeoutMS=1500)
        db = client[config.MONGO_DB]
        n = db[config.MONGO_COLLECTION].estimated_document_count()
        c = st.columns(3)
        c[0].metric("Interactions stored", fmt(n))
        c[1].metric("Rejected records", fmt(db.rejected.estimated_document_count()))
        workers = list(db.pipeline_stats.find())
        c[2].metric("Combined consumer rate", f"{sum(w.get('rate', 0) for w in workers):,.0f} rec/s")
        if workers:
            st.dataframe(pd.DataFrame(workers).rename(columns={"_id": "worker"}), hide_index=True,
                         width="stretch")
        latest = list(db[config.MONGO_COLLECTION].find({}, {"_id": 0}).sort("_id", -1).limit(10))
        if latest:
            st.markdown("**Latest stored events**")
            st.dataframe(pd.DataFrame(latest), hide_index=True, width="stretch")
    except Exception as e:  # MongoDB not running
        st.warning(f"MongoDB is not reachable at {config.MONGO_URI} ({type(e).__name__}). "
                   "Start it with `docker compose up -d`.")
