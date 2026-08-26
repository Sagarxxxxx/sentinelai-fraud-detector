"""
dashboard.py
Generates a simple visual summary (matplotlib, static images) for the
pitch video: the cost-curve threshold selection, confusion matrix, and
action-breakdown from a live agent run. No web server needed — designed
to screen-record directly for the 5-min pitch.
"""

import json
import pandas as pd
import matplotlib.pyplot as plt

plt.style.use("seaborn-v0_8-whitegrid") if "seaborn-v0_8-whitegrid" in plt.style.available else None
plt.rcParams["font.family"] = "DejaVu Sans"  # has the ₹ glyph, unlike default Liberation Sans


def plot_cost_curve():
    df = pd.read_csv("data/threshold_cost_curve.csv")
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(df["threshold"], df["total_cost"], label="Total business cost (INR)", linewidth=2)
    best = df.loc[df["total_cost"].idxmin()]
    ax.axvline(best["threshold"], color="red", linestyle="--",
               label=f"Selected threshold = {best['threshold']:.2f}")
    ax.set_xlabel("Decision threshold")
    ax.set_ylabel("Total estimated business cost (INR)")
    ax.set_title("SentinelAI — Threshold Selection by Business Cost\n(not just accuracy)")
    ax.legend()
    fig.tight_layout()
    fig.savefig("docs/cost_curve.png", dpi=150)
    print("Saved docs/cost_curve.png")


def plot_metrics_summary():
    with open("data/metrics.json") as f:
        m = json.load(f)

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))

    # Confusion matrix style bar
    labels = ["True Positives", "False Positives", "False Negatives", "True Negatives"]
    values = [m["true_positives"], m["false_positives"], m["false_negatives"], m["true_negatives"]]
    colors = ["#2ecc71", "#e67e22", "#e74c3c", "#3498db"]
    axes[0].bar(labels, values, color=colors)
    axes[0].set_title("Confusion Matrix Breakdown")
    axes[0].tick_params(axis="x", rotation=30)
    for i, v in enumerate(values):
        axes[0].text(i, v, str(v), ha="center", va="bottom")

    # Cost breakdown
    cost_labels = ["False Positive Cost", "False Negative Cost"]
    cost_values = [m["estimated_fp_cost_inr"], m["estimated_fn_cost_inr"]]
    axes[1].bar(cost_labels, cost_values, color=["#e67e22", "#e74c3c"])
    axes[1].set_title(f"Business Cost Breakdown\n(Total: ₹{m['total_business_cost_inr']})")
    for i, v in enumerate(cost_values):
        axes[1].text(i, v, f"₹{v}", ha="center", va="bottom")

    fig.suptitle(f"Precision: {m['precision']:.2%} | Recall: {m['recall']:.2%} | ROC-AUC: {m['roc_auc']:.4f}")
    fig.tight_layout()
    fig.savefig("docs/metrics_summary.png", dpi=150)
    print("Saved docs/metrics_summary.png")


if __name__ == "__main__":
    plot_cost_curve()
    plot_metrics_summary()
