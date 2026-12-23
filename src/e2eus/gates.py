"""Phase 2 Step 5: Research Gate metrics (Newey-West t, Top-500 IC, Cost Coverage, Block Bootstrap)."""

from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl


def newey_west_t_stat(values: np.ndarray, lags: int = 5) -> float:
    """Compute Newey-West (Bartlett kernel) t-statistic for mean == 0."""
    x = np.asarray(values, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 2:
        return 0.0
    mu = float(np.mean(x))
    e = x - mu
    gamma0 = float(np.dot(e, e)) / float(n)
    var_lr = gamma0
    max_lag = min(lags, n - 1)
    for lag in range(1, max_lag + 1):
        w = 1.0 - float(lag) / float(max_lag + 1)
        gamma_k = float(np.dot(e[lag:], e[:-lag])) / float(n)
        var_lr += 2.0 * w * gamma_k
    if var_lr <= 1e-18:
        return 0.0
    se = float(np.sqrt(var_lr / float(n)))
    return mu / se if se > 0.0 else 0.0


def _sharpe_ann(r: np.ndarray) -> float:
    if len(r) < 2:
        return 0.0
    sd = float(np.std(r, ddof=1))
    if sd <= 1e-12:
        return 0.0
    return float(np.mean(r) / sd * np.sqrt(252.0))


def moving_block_bootstrap_sharpe_delta_ci(
    ret_model: np.ndarray,
    ret_bench: np.ndarray,
    block_len: int = 20,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired moving block bootstrap 95% CI for ``NetSharpe(model) - NetSharpe(bench)``."""
    a = np.asarray(ret_model, dtype=np.float64)
    b = np.asarray(ret_bench, dtype=np.float64)
    n = min(len(a), len(b))
    a = a[:n]
    b = b[:n]
    point = _sharpe_ann(a) - _sharpe_ann(b)
    if n < block_len + 2:
        return {"point": point, "ci_low": point, "ci_high": point}

    n_blocks = int(np.ceil(n / float(block_len)))
    max_start = n - block_len + 1
    rng = np.random.default_rng(seed)
    deltas = np.empty(n_boot, dtype=np.float64)

    for bi in range(n_boot):
        starts = rng.integers(0, max_start, size=n_blocks)
        idx = np.concatenate([np.arange(s, s + block_len) for s in starts])[:n]
        deltas[bi] = _sharpe_ann(a[idx]) - _sharpe_ann(b[idx])

    lo, hi = np.quantile(deltas, [0.025, 0.975])
    return {"point": float(point), "ci_low": float(lo), "ci_high": float(hi)}


def evaluate_research_gates(
    ic_full_df: pl.DataFrame,
    ic_top500_df: pl.DataFrame,
    bt_model_daily: pl.DataFrame,
    bt_model_summary: dict[str, Any],
    bt_bench_daily: pl.DataFrame,
    nw_lags: int = 5,
    block_len: int = 20,
    n_boot: int = 2000,
) -> dict[str, Any]:
    """Evaluate all 5 Phase 2 Step 5 Research Gates on stitched OOS 2005-2017."""
    # Gate 1: Mean daily Rank IC >= 0.015, Newey-West t >= 3.0 (>= 4 lags)
    ics = ic_full_df["rank_ic"].to_numpy() if len(ic_full_df) > 0 else np.zeros(0)
    mean_ic = float(np.mean(ics)) if len(ics) > 0 else 0.0
    nw_t = newey_west_t_stat(ics, lags=nw_lags)
    gate1_pass = (mean_ic >= 0.015) and (nw_t >= 3.0)

    # Gate 2: IC positive in >= 70% of test years
    annual_ic = (
        ic_full_df.with_columns(pl.col("dlycaldt").dt.year().alias("year"))
        .group_by("year")
        .agg(pl.col("rank_ic").mean().alias("mean_ic"))
        .sort("year")
    )
    n_years = len(annual_ic)
    n_pos_years = int((annual_ic["mean_ic"] > 0.0).sum()) if n_years > 0 else 0
    pos_year_frac = (n_pos_years / float(n_years)) if n_years > 0 else 0.0
    gate2_pass = pos_year_frac >= 0.70

    # Gate 3: Top-500 IC >= 60% of full-universe IC
    ics_500 = ic_top500_df["rank_ic"].to_numpy() if len(ic_top500_df) > 0 else np.zeros(0)
    mean_ic_500 = float(np.mean(ics_500)) if len(ics_500) > 0 else 0.0
    ic_retention = (mean_ic_500 / mean_ic) if mean_ic > 1e-12 else 0.0
    gate3_pass = (mean_ic > 0.0) and (ic_retention >= 0.60)

    # Gate 4: Gross return per unit traded >= 2.0x all-in cost per unit traded
    gross_per_to = float(bt_model_summary.get("gross_per_unit_traded", 0.0))
    cost_per_to = float(bt_model_summary.get("cost_per_unit_traded", 0.0))
    cost_cov = (gross_per_to / cost_per_to) if cost_per_to > 1e-12 else 0.0
    gate4_pass = cost_cov >= 2.0

    # Gate 5: Net Sharpe(model) - Net Sharpe(equal-weight rev+mom): 95% block-bootstrap CI > 0
    joined = (
        bt_model_daily.select(["dlycaldt", pl.col("net_ret").alias("r_model")])
        .join(
            bt_bench_daily.select(["dlycaldt", pl.col("net_ret").alias("r_bench")]),
            on="dlycaldt",
            how="inner",
        )
        .sort("dlycaldt")
    )
    boot = moving_block_bootstrap_sharpe_delta_ci(
        joined["r_model"].to_numpy(),
        joined["r_bench"].to_numpy(),
        block_len=block_len,
        n_boot=n_boot,
        seed=42,
    )
    gate5_pass = boot["ci_low"] > 0.0

    return {
        "gate_1_rank_ic": {
            "mean_daily_rank_ic": mean_ic,
            "newey_west_t": nw_t,
            "nw_lags": nw_lags,
            "threshold_ic": 0.015,
            "threshold_t": 3.0,
            "pass": bool(gate1_pass),
        },
        "gate_2_annual_consistency": {
            "n_test_years": n_years,
            "n_positive_years": n_pos_years,
            "positive_year_frac": pos_year_frac,
            "threshold_frac": 0.70,
            "annual_ic": annual_ic.to_dicts(),
            "pass": bool(gate2_pass),
        },
        "gate_3_top500_retention": {
            "mean_ic_full": mean_ic,
            "mean_ic_top500": mean_ic_500,
            "retention_ratio": ic_retention,
            "threshold_ratio": 0.60,
            "pass": bool(gate3_pass),
        },
        "gate_4_cost_coverage": {
            "gross_per_unit_traded": gross_per_to,
            "cost_per_unit_traded": cost_per_to,
            "coverage_ratio": cost_cov,
            "threshold_ratio": 2.0,
            "pass": bool(gate4_pass),
        },
        "gate_5_marginal_sharpe_bootstrap": {
            "sharpe_delta": boot["point"],
            "ci_95_low": boot["ci_low"],
            "ci_95_high": boot["ci_high"],
            "block_len": block_len,
            "n_boot": n_boot,
            "pass": bool(gate5_pass),
        },
        "all_gates_passed": bool(gate1_pass and gate2_pass and gate3_pass and gate4_pass and gate5_pass),
    }
