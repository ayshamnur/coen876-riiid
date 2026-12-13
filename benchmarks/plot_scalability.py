"""Draw the scalability charts for the written report (PNG, 150 dpi) from
outputs/scalability.csv and outputs/ingestion_metrics.csv. The dashboard draws the
same results interactively.

    python -m benchmarks.plot_scalability
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from common import config  # noqa: E402

FIG = config.OUTPUT_DIR / "figures"
STAGES = ["clean", "features", "query"]


def style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(config.OUTPUT_DIR / "scalability.csv")
    df = df.groupby(["cores", "user_pct", "stage"], as_index=False).agg(
        rows=("rows", "mean"), seconds=("seconds", "mean"), rows_per_sec=("rows_per_sec", "mean"),
        peak_mem_mb=("peak_mem_mb", "mean"))
    cores = df["cores"].max()
    size = df[(df.cores == cores)]
    tot = size[size.stage == "total"].sort_values("rows")

    if tot["user_pct"].nunique() >= 2:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
        for st in STAGES:
            s = size[size.stage == st].sort_values("rows")
            axes[0].plot(s["rows"] / 1e6, s["seconds"], marker="o", label=st)
        axes[0].plot(tot["rows"] / 1e6, tot["seconds"], marker="o", color="black", lw=2, label="total")
        # ideal linear scaling from the smallest run
        r0, s0 = tot.iloc[0]["rows"], tot.iloc[0]["seconds"]
        axes[0].plot(tot["rows"] / 1e6, s0 * tot["rows"] / r0, ls="--", color="grey", label="linear (ideal)")
        style(axes[0], "Execution time vs data size", "records (millions)", "seconds")
        axes[0].legend(frameon=False, fontsize=8)
        axes[1].plot(tot["rows"] / 1e6, tot["rows_per_sec"] / 1e3, marker="o", color="tab:green")
        style(axes[1], "Throughput vs data size", "records (millions)", "thousand records / second")
        axes[2].plot(tot["rows"] / 1e6, tot["peak_mem_mb"] / 1e3, marker="o", color="tab:purple")
        style(axes[2], "Peak memory vs data size", "records (millions)", "GB")
        for ax in axes:
            ax.set_ylim(bottom=0)
        fig.suptitle(f"Spark pipeline scalability ({cores} cores)", x=0.01, ha="left", fontsize=12)
        fig.tight_layout()
        fig.savefig(FIG / "scalability_data_size.png", dpi=150)
        print("wrote", FIG / "scalability_data_size.png")

    full = df[(df.stage == "total") & (df.user_pct == df.user_pct.max())].sort_values("cores")
    if full["cores"].nunique() >= 2:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
        axes[0].plot(full["cores"], full["seconds"], marker="o")
        style(axes[0], "Execution time vs CPU cores", "cores", "seconds")
        sp = full["seconds"].iloc[0] / full["seconds"]
        axes[1].plot(full["cores"], sp, marker="o", label="measured")
        axes[1].plot(full["cores"], full["cores"] / full["cores"].iloc[0], ls="--", color="grey", label="ideal")
        style(axes[1], "Speed-up vs CPU cores", "cores", "speed-up (x)")
        axes[1].legend(frameon=False)
        fig.tight_layout()
        fig.savefig(FIG / "scalability_cores.png", dpi=150)
        print("wrote", FIG / "scalability_cores.png")

    ing = config.OUTPUT_DIR / "ingestion_metrics.csv"
    if ing.exists():
        im = pd.read_csv(ing).sort_values("records_stored")
        if len(im) >= 2:
            fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
            axes[0].plot(im["records_stored"] / 1e6, im["seconds"] / 60, marker="o")
            style(axes[0], "Kafka -> MongoDB load time", "records (millions)", "minutes")
            axes[1].plot(im["records_stored"] / 1e6, im["records_per_sec"] / 1e3, marker="o", color="tab:green")
            style(axes[1], "Ingestion throughput", "records (millions)", "thousand records / second")
            for ax in axes:
                ax.set_ylim(bottom=0)
            fig.tight_layout()
            fig.savefig(FIG / "ingestion_scalability.png", dpi=150)
            print("wrote", FIG / "ingestion_scalability.png")


if __name__ == "__main__":
    main()
