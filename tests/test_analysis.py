import pandas as pd
import numpy as np
import pytest
from abl.analysis.statistics import descriptive_stats, run_anova, compute_effect_size


@pytest.fixture
def sample_df():
    np.random.seed(42)
    rows = []
    for condition in ["cond_a", "cond_b"]:
        for complexity in ["simple", "complex"]:
            for _ in range(15):
                base = 0.7 if condition == "cond_a" else 0.6
                noise = np.random.normal(0, 0.1)
                rows.append({
                    "condition": condition,
                    "task_complexity": complexity,
                    "task_score": max(0, min(1, base + noise)),
                    "total_tokens": np.random.randint(1000, 5000),
                    "task_id": "S1",
                })
    return pd.DataFrame(rows)


def test_descriptive_stats(sample_df):
    stats = descriptive_stats(sample_df)
    assert len(stats) > 0


def test_run_anova(sample_df):
    result = run_anova(sample_df, "task_score", ["condition", "task_complexity"])
    assert "F" in result.columns
    assert "p" in result.columns
    assert len(result) >= 3  # main effects + interaction + residual


def test_compute_effect_size(sample_df):
    eta_sq = compute_effect_size(sample_df, "task_score", "condition")
    assert 0.0 <= eta_sq <= 1.0
