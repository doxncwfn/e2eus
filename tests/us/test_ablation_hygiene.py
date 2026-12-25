"""Unit tests for Phase 2 orthogonal ablation feature hygiene, imputation, logger resume, and HTB toggle."""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from e2eus.optimizer import DailyReturnMatrix, run_optimized_backtest
from e2eus.signals import FEATURE_SETS, TrialLogger, get_feature_matrix


def test_has_shortint_excluded_from_all_feature_sets() -> None:
    assert set(FEATURE_SETS.keys()) == {"ohlcv", "ohlcv_comp", "ohlcv_si", "ohlcv_comp_si"}
    assert len(FEATURE_SETS["ohlcv"]) == 25
    assert len(FEATURE_SETS["ohlcv_comp"]) == 39
    assert len(FEATURE_SETS["ohlcv_si"]) == 33
    assert len(FEATURE_SETS["ohlcv_comp_si"]) == 47
    for name, cols in FEATURE_SETS.items():
        assert "has_shortint" not in cols, f"has_shortint leaked into {name}"

    df = pl.DataFrame({"has_shortint": [1, 0], "bm": [0.5, 0.2]})
    with pytest.raises(ValueError, match="has_shortint"):
        get_feature_matrix(df, cols=("bm", "has_shortint"))


def test_lgbm_feature_matrix_preserves_nan_natively() -> None:
    df = pl.DataFrame(
        {
            "dlycaldt": [date(2005, 1, 3), date(2005, 1, 3)],
            "can_open": [True, True],
            "bm": [1.0, None],
            "gr_bm": [float("inf"), None],
            "sir": [0.05, float("-inf")],
        }
    )
    x = get_feature_matrix(df, cols=("bm", "gr_bm", "sir"), impute_for_linear=False)
    assert x.dtype == np.float64
    assert x[0, 0] == 1.0
    assert np.isnan(x[1, 0])
    assert np.isnan(x[0, 1]) and np.isnan(x[1, 1])
    assert x[0, 2] == pytest.approx(0.05)
    assert np.isnan(x[1, 2])


def test_ridge_imputation_causal_same_date_median() -> None:
    # Unsorted dates to also verify row-order preservation
    df1 = pl.DataFrame(
        {
            "dlycaldt": [
                date(2005, 1, 4),
                date(2005, 1, 3),
                date(2005, 1, 3),
                date(2005, 1, 3),
                date(2005, 1, 3),
            ],
            "can_open": [True, True, True, True, False],
            "bm": [99.0, 1.0, 3.0, None, 1000.0],  # 2005-01-03 can_open median = 2.0 (excludes 1000.0 & 99.0)
            "gr_bm": [0.5, -0.2, None, 0.4, None],
            "sir": [None, None, None, None, None],  # all-null date -> 0.0
        }
    )
    x1 = get_feature_matrix(df1, cols=("bm", "gr_bm", "sir"), impute_for_linear=True)
    assert np.all(np.isfinite(x1))
    assert x1[3, 0] == pytest.approx(2.0)  # imputed with same-date can_open median
    assert x1[2, 1] == pytest.approx(0.0)  # gr_* imputed with 0.0
    assert x1[4, 1] == pytest.approx(0.0)
    assert np.all(x1[:, 2] == 0.0)

    # Perturb future date (2005-01-04) and assert 2005-01-03 rows are bit-identical
    df2 = df1.with_columns(
        pl.when(pl.col("dlycaldt") == date(2005, 1, 4))
        .then(pl.lit(-500.0))
        .otherwise(pl.col("bm"))
        .alias("bm")
    )
    x2 = get_feature_matrix(df2, cols=("bm", "gr_bm", "sir"), impute_for_linear=True)
    np.testing.assert_array_equal(x1[1:], x2[1:])


def test_trial_logger_resume_appends(tmp_path: Path) -> None:
    log_path = tmp_path / "trials.jsonl"
    l1 = TrialLogger(log_path, resume=True)
    l1.log({"stage": "a"})
    l1.log({"stage": "b"})
    assert l1.count == 2

    l2 = TrialLogger(log_path, resume=True)
    assert l2.count == 2
    l2.log({"stage": "c"})
    assert l2.count == 3

    rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert [r["trial_id"] for r in rows] == [1, 2, 3]
    assert [r["stage"] for r in rows] == ["a", "b", "c"]


def test_optimizer_htb_col_toggle() -> None:
    start = date(2004, 1, 2)
    dates = [start + timedelta(days=i) for i in range(40) if (start + timedelta(days=i)).weekday() < 5]
    permnos = [1, 2, 3, 4]
    mkt_rows = []
    sig_rows = []
    for dt in dates:
        for p in permnos:
            mkt_rows.append(
                {
                    "dlycaldt": dt,
                    "permno": p,
                    "dlyopen": 100.0,
                    "dlyclose": 100.0,
                    "dlyret_clean": 0.0,
                    "dlydelflg": "N",
                    "dlyprcflg": "TR",
                }
            )
            # Strongly negative alpha on permno 1 so optimizer wants to short it unless HTB blocks it
            mu = -0.02 if p == 1 else (0.008 if p == 2 else 0.006)
            sig_rows.append(
                {
                    "dlycaldt": dt,
                    "permno": p,
                    "can_open": True,
                    "mu": mu,
                    "beta_252d": 1.0,
                    "log_mktcap": 22.0,
                    "vol_60d": 0.25,
                    "ff48": 1,
                    "adv_20": 50_000_000.0,
                    "vol_20_ann": 0.25,
                    "cs_spread": 0.001,
                    "quoted_half_spread_20d": 0.0003,
                    "is_htb": False,
                    "htb_custom": (p == 1),
                }
            )
    df_mkt = pl.DataFrame(mkt_rows)
    df_sig = pl.DataFrame(sig_rows)
    rm = DailyReturnMatrix(df_mkt)

    eval_s, eval_e = dates[15], dates[20]
    _, _, w_free = run_optimized_backtest(
        df_sig, df_mkt, rm, lam=1.0, rho=10.0, eval_start=eval_s, eval_end=eval_e,
        record_weights=True, htb_col="is_htb",
    )
    _, _, w_blk = run_optimized_backtest(
        df_sig, df_mkt, rm, lam=1.0, rho=10.0, eval_start=eval_s, eval_end=eval_e,
        record_weights=True, htb_col="htb_custom",
    )
    last_free = w_free["weight_history"][-1][1]
    last_blk = w_blk["weight_history"][-1][1]
    assert last_free.get(1, 0.0) < -1e-4
    assert last_blk.get(1, 0.0) >= -1e-6

    with pytest.raises(KeyError, match="missing_htb"):
        run_optimized_backtest(
            df_sig, df_mkt, rm, lam=1.0, rho=10.0, eval_start=eval_s, eval_end=eval_e,
            htb_col="missing_htb",
        )
