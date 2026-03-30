from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd


def generate_plots(df: pd.DataFrame, experiment_name: str, output_dir: Path) -> None:
    sns.set_theme(style="whitegrid")

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.boxplot(data=df, x="condition", y="task_score", hue="task_complexity", ax=ax)
    ax.set_title(f"{experiment_name}: Task Score by Condition and Complexity")
    ax.set_ylabel("Task Score")
    fig.tight_layout()
    fig.savefig(output_dir / f"{experiment_name}_scores.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.boxplot(data=df, x="condition", y="total_tokens", ax=ax)
    ax.set_title(f"{experiment_name}: Token Cost by Condition")
    ax.set_ylabel("Total Tokens")
    fig.tight_layout()
    fig.savefig(output_dir / f"{experiment_name}_tokens.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6))
    for cond, group in df.groupby("condition"):
        ax.scatter(group["total_tokens"], group["task_score"], label=cond, alpha=0.6)
    ax.set_xlabel("Total Tokens")
    ax.set_ylabel("Task Score")
    ax.set_title(f"{experiment_name}: Cost-Effectiveness")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / f"{experiment_name}_pareto.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6))
    means = df.groupby("condition")["task_score"].agg(["mean", "std"]).reset_index()
    ax.bar(means["condition"], means["mean"], yerr=means["std"], capsize=5, alpha=0.7)
    ax.set_ylabel("Mean Task Score")
    ax.set_title(f"{experiment_name}: Mean Performance by Condition")
    fig.tight_layout()
    fig.savefig(output_dir / f"{experiment_name}_means.png", dpi=150)
    plt.close(fig)
