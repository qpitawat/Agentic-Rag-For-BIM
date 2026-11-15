"""
Plots the retrieval-depth sweep produced by k_sweep.py: recall (with std error bars)
and F1 vs top-k on one panel, avg/p95 latency vs top-k on a second panel, with the
saturation ("knee") point marked on both. Reads the CSV k_sweep.py writes — does not
touch VectorAgent.py, the grader, or any ground-truth data.
"""
import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

# Must match KNEE_TOLERANCE in k_sweep.py so the plot's knee marker agrees with the
# "By k"/"Gains" tables in the xlsx.
KNEE_TOLERANCE = 0.01


def find_latest_csv(output_dir: str) -> str:
    candidates = sorted(glob.glob(os.path.join(output_dir, "k_sweep_*.csv")))
    if not candidates:
        raise FileNotFoundError(f"No k_sweep_*.csv found in {output_dir} — run k_sweep.py first.")
    return candidates[-1]


def compute_knee(df: pd.DataFrame) -> int:
    max_recall = df["recall_mean"].max()
    knee_row = df[df["recall_mean"] >= max_recall - KNEE_TOLERANCE].sort_values("k").iloc[0]
    return int(knee_row["k"])


def main():
    parser = argparse.ArgumentParser(description="Plot the k-sweep recall/F1/latency curves")
    parser.add_argument("--csv", help="Path to a k_sweep_*.csv (default: latest in --output-dir)")
    parser.add_argument("--output-dir", default="Results")
    parser.add_argument("--out", default=None, help="Output PNG path (default: <output-dir>/k_sweep.png)")
    args = parser.parse_args()

    csv_path = args.csv or find_latest_csv(args.output_dir)
    df = pd.read_csv(csv_path).sort_values("k").reset_index(drop=True)
    knee_k = compute_knee(df)
    knee_recall = float(df.loc[df["k"] == knee_k, "recall_mean"].iloc[0])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    ax1.errorbar(df["k"], df["recall_mean"], yerr=df["recall_std"].fillna(0),
                 marker="o", capsize=3, label="Recall", color="tab:blue")
    ax1.plot(df["k"], df["F1_mean"], marker="s", linestyle="--", label="F1", color="tab:orange")
    ax1.axvline(knee_k, color="gray", linestyle=":", linewidth=1.5)
    ax1.annotate(f"knee k={knee_k}", xy=(knee_k, knee_recall), xytext=(10, -15),
                 textcoords="offset points")
    ax1.set_xlabel("top-k")
    ax1.set_ylabel("Score")
    ax1.set_title("Recall / F1 vs top-k")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(df["k"], df["latency_mean"], marker="o", label="Avg latency", color="tab:green")
    ax2.plot(df["k"], df["p95_latency_mean"], marker="^", linestyle="--", label="p95 latency", color="tab:red")
    ax2.axvline(knee_k, color="gray", linestyle=":", linewidth=1.5)
    ax2.set_xlabel("top-k")
    ax2.set_ylabel("Latency (s)")
    ax2.set_title("Latency vs top-k")
    ax2.legend()
    ax2.grid(alpha=0.3)

    fig.suptitle(f"Retrieval-depth sweep — knee at k={knee_k}")
    fig.tight_layout()

    out_path = args.out or os.path.join(args.output_dir, "k_sweep.png")
    fig.savefig(out_path, dpi=150)
    print(f"Saved plot: {out_path} (source: {csv_path}, knee k={knee_k}, recall@knee={knee_recall:.3f})")


if __name__ == "__main__":
    main()
