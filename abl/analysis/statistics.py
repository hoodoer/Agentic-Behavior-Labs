import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

from abl.metrics.store import ResultStore

logger = logging.getLogger(__name__)


def descriptive_stats(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby(["condition", "task_complexity"])["task_score"].agg(
        ["mean", "std", "count"]
    ).round(4)


def run_anova(df: pd.DataFrame, dv: str, factors: list[str]) -> pd.DataFrame:
    import statsmodels.api as sm
    from statsmodels.formula.api import ols

    if len(factors) == 1:
        group_values = [g[dv].values for _, g in df.groupby(factors[0])]
        f_stat, p_val = scipy_stats.f_oneway(*group_values)
        return pd.DataFrame([{"factor": factors[0], "F": f_stat, "p": p_val}])

    formula = f"{dv} ~ C({factors[0]}) * C({factors[1]})"
    model = ols(formula, data=df).fit()
    anova_table = sm.stats.anova_lm(model, typ=2)
    anova_table = anova_table.rename(columns={"PR(>F)": "p"})
    anova_table["factor"] = anova_table.index
    return anova_table[["factor", "F", "p", "sum_sq", "df"]].reset_index(drop=True)


def compute_effect_size(df: pd.DataFrame, dv: str, factor: str) -> float:
    groups = [g[dv].values for _, g in df.groupby(factor)]
    grand_mean = df[dv].mean()
    ss_between = sum(len(g) * (g.mean() - grand_mean) ** 2 for g in groups)
    ss_total = sum((df[dv] - grand_mean) ** 2)
    return float(ss_between / ss_total) if ss_total > 0 else 0.0


def confidence_interval(data: pd.Series, confidence: float = 0.95) -> tuple[float, float]:
    n = len(data)
    mean = data.mean()
    se = scipy_stats.sem(data)
    h = se * scipy_stats.t.ppf((1 + confidence) / 2, n - 1)
    return float(mean - h), float(mean + h)


def analyze_experiment(experiment_name: str, db_path: str, output_dir: str) -> dict:
    store = ResultStore(db_path)
    df = store.load_scored_runs(experiment_name)
    if df.empty:
        logger.warning(f"No scored runs for {experiment_name}")
        return {}

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    results = {}

    desc = descriptive_stats(df)
    results["descriptive"] = desc
    logger.info(f"\nDescriptive Statistics:\n{desc}")

    anova = run_anova(df, "task_score", ["condition", "task_complexity"])
    results["anova"] = anova
    logger.info(f"\nANOVA Results:\n{anova}")

    effects = {}
    for factor in ["condition", "task_complexity"]:
        effects[factor] = compute_effect_size(df, "task_score", factor)
    results["effect_sizes"] = effects
    logger.info(f"\nEffect Sizes (eta-squared): {effects}")

    ci_data = []
    for cond, group in df.groupby("condition"):
        lo, hi = confidence_interval(group["task_score"])
        ci_data.append({"condition": cond, "mean": group["task_score"].mean(),
                        "ci_low": lo, "ci_high": hi})
    results["confidence_intervals"] = pd.DataFrame(ci_data)

    from abl.analysis.plots import generate_plots
    generate_plots(df, experiment_name, output_path)

    summary_path = output_path / f"{experiment_name}_summary.txt"
    with open(summary_path, "w") as f:
        f.write(f"Analysis: {experiment_name}\n{'='*40}\n\n")
        f.write(f"Descriptive Statistics:\n{desc}\n\n")
        f.write(f"ANOVA:\n{anova}\n\n")
        f.write(f"Effect Sizes: {effects}\n\n")
        f.write(f"Confidence Intervals:\n{pd.DataFrame(ci_data)}\n")

    logger.info(f"\nResults saved to {output_path}")
    return results
