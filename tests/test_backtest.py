"""Phase 2 Step 1: Daily backtest engine tests (strictly < 2018-01-01)."""

from __future__ import annotations

from datetime import date

import numpy as np
import polars as pl
import pytest

from e2eus.backtest import compute_cost_params, run_backtest
from e2eus.config import DEFAULT_DATA_PATH
from e2eus.ingestion import load_and_clean_ciz


def _make_market_df(rows: list[dict]) -> pl.DataFrame:
    return pl.DataFrame(
        rows,
        schema={
            "dlycaldt": pl.Date,
            "permno": pl.Int32,
            "dlyopen": pl.Float64,
            "dlyclose": pl.Float64,
            "dlyret_clean": pl.Float64,
            "dlydelflg": pl.String,
            "dlyprcflg": pl.String,
        },
    )


def test_backtest_zero_signal_no_trades() -> None:
    d1, d2, d3 = date(2015, 1, 2), date(2015, 1, 5), date(2015, 1, 6)
    mkt = _make_market_df(
        [
            {"dlycaldt": d1, "permno": 1, "dlyopen": 10.0, "dlyclose": 10.2, "dlyret_clean": 0.02, "dlydelflg": "N", "dlyprcflg": "TR"},
            {"dlycaldt": d2, "permno": 1, "dlyopen": 10.3, "dlyclose": 10.5, "dlyret_clean": 0.03, "dlydelflg": "N", "dlyprcflg": "TR"},
            {"dlycaldt": d3, "permno": 1, "dlyopen": 10.6, "dlyclose": 10.4, "dlyret_clean": -0.01, "dlydelflg": "N", "dlyprcflg": "TR"},
        ]
    )
    weights = pl.DataFrame(
        {
            "dlycaldt": [d1, d2],
            "permno": pl.Series([1, 1], dtype=pl.Int32),
            "weight": [0.0, 0.0],
        }
    )
    daily, stats = run_backtest(mkt, weights, default_c=0.0005, default_k=0.01)
    assert stats["n_days"] == 2
    assert np.allclose(daily["gross_ret"].to_numpy(), 0.0)
    assert np.allclose(daily["net_ret"].to_numpy(), 0.0)
    assert np.allclose(daily["turnover"].to_numpy(), 0.0)
    assert np.allclose(daily["tc_cost"].to_numpy(), 0.0)
    assert np.allclose(daily["borrow_cost"].to_numpy(), 0.0)


def test_backtest_no_open_halt_and_delist_mechanics() -> None:
    """Verify exact r_co/r_oc split, halt (trade=0, no re-opt), delist (r_co=ret, r_oc=0, cash-out), and drift."""
    d1, d2, d3 = date(2015, 1, 2), date(2015, 1, 5), date(2015, 1, 6)
    mkt = _make_market_df(
        [
            {"dlycaldt": d1, "permno": 1, "dlyopen": 10.0, "dlyclose": 10.0, "dlyret_clean": 0.0, "dlydelflg": "N", "dlyprcflg": "TR"},
            {"dlycaldt": d1, "permno": 2, "dlyopen": 20.0, "dlyclose": 20.0, "dlyret_clean": 0.0, "dlydelflg": "N", "dlyprcflg": "TR"},
            {"dlycaldt": d1, "permno": 3, "dlyopen": 30.0, "dlyclose": 30.0, "dlyret_clean": 0.0, "dlydelflg": "N", "dlyprcflg": "TR"},
            # Day 2: stock 1 trades normally (with dividend embedded in dlyret=0.05, open=10.2, close=10.4)
            #        stock 2 halted (missing open, dlyret=0.0) -> trade MUST be 0, NO re-opt of stock 1
            #        stock 3 delists with dlyret=-0.55 -> r_co=-0.55, r_oc=0, cashed out
            {"dlycaldt": d2, "permno": 1, "dlyopen": 10.2, "dlyclose": 10.4, "dlyret_clean": 0.05, "dlydelflg": "N", "dlyprcflg": "TR"},
            {"dlycaldt": d2, "permno": 2, "dlyopen": None, "dlyclose": 20.0, "dlyret_clean": 0.0, "dlydelflg": "N", "dlyprcflg": "TR"},
            {"dlycaldt": d2, "permno": 3, "dlyopen": None, "dlyclose": None, "dlyret_clean": -0.55, "dlydelflg": "Y", "dlyprcflg": "DP"},
            # Day 3: check stock 3 is gone (weight=0), stock 1 & 2 continue
            {"dlycaldt": d3, "permno": 1, "dlyopen": 10.4, "dlyclose": 10.4, "dlyret_clean": 0.0, "dlydelflg": "N", "dlyprcflg": "TR"},
            {"dlycaldt": d3, "permno": 2, "dlyopen": 20.0, "dlyclose": 20.0, "dlyret_clean": 0.0, "dlydelflg": "N", "dlyprcflg": "TR"},
        ]
    )
    # Initial holdings at close d1: stock 1 = 0.0, stock 2 = 0.0, stock 3 = 0.10
    # Target at close d1 (exec d2): stock 1 = 0.20, stock 2 = -0.10 (unfilled!), stock 3 = 0.0 (delisted!)
    weights = pl.DataFrame(
        {
            "dlycaldt": [d1, d1, d1, d2, d2],
            "permno": pl.Series([1, 2, 3, 1, 2], dtype=pl.Int32),
            "weight": [0.20, -0.10, 0.0, 0.20, 0.0],
        }
    )
    daily, _ = run_backtest(
        mkt,
        weights,
        borrow_annual=0.0,
        default_c=0.001,
        default_k=0.0,
        initial_weights={3: 0.10},
    )
    r2 = daily.row(0, named=True)
    expected_r_oc_1 = 10.4 / 10.2 - 1.0
    expected_pnl_co = 0.10 * (-0.55)
    expected_pnl_oc = 0.20 * expected_r_oc_1  # stock 2 did NOT fill, stock 3 cashed out
    expected_tc = 0.20 * 0.001  # only stock 1 traded!

    assert r2["pnl_co"] == pytest.approx(expected_pnl_co, abs=1e-12)
    assert r2["pnl_oc"] == pytest.approx(expected_pnl_oc, abs=1e-12)
    assert r2["gross_ret"] == pytest.approx(expected_pnl_co + expected_pnl_oc, abs=1e-12)
    assert r2["tc_cost"] == pytest.approx(expected_tc, abs=1e-12)
    assert r2["net_ret"] == pytest.approx(expected_pnl_co + expected_pnl_oc - expected_tc, abs=1e-12)
    assert r2["turnover"] == pytest.approx(0.20, abs=1e-12)
    assert r2["n_unfilled"] == 2  # stock 2 halted + stock 3 delisted
    assert r2["n_positions"] == 1  # only stock 1 remains

    # Day 3: stock 3 is gone, no new return from stock 3 even if we hadn't zeroed it
    r3 = daily.row(1, named=True)
    assert r3["gross_ret"] == pytest.approx(0.0, abs=1e-12)


def _load_real_backtest_slice() -> pl.DataFrame:
    """Load a liquid subset of real CRSP data strictly < 2018-01-01 (2010-2012)."""
    df = load_and_clean_ciz(
        DEFAULT_DATA_PATH,
        start_date=date(2010, 1, 1),
        end_date=date(2012, 12, 31),
    )
    # Pick top 100 most consistently traded liquid common stocks in 2010-2012
    top_pnos = (
        df.filter(
            (pl.col("dlydelflg") == "N")
            & pl.col("is_common_raw")
            & pl.col("dlyopen").is_not_null()
            & (pl.col("dlyprc") >= 20.0)
        )
        .group_by("permno")
        .agg(pl.len().alias("n"), pl.col("adj_dollar_vol").mean().alias("adv"))
        .filter(pl.col("n") >= 740)
        .sort("adv", descending=True)
        .head(100)["permno"]
        .to_list()
    )
    return df.filter(pl.col("permno").is_in(top_pnos)).sort(["dlycaldt", "permno"])


def _load_real_backtest_slice_with_costs() -> tuple[pl.DataFrame, pl.DataFrame]:
    """Load liquid 2010-2012 subset (< 2018-01-01) with v3.2.1 quoted half-spread cost params."""
    mkt = _load_real_backtest_slice()
    # Compute trailing 20d quoted half-spread, vol_20_ann, and adv_20 strictly <= t
    q_panel = (
        mkt.filter(pl.col("dlydelflg") == "N")
        .sort(["permno", "dlycaldt"])
        .with_columns(
            pl.when(
                pl.col("dlybid").is_not_null()
                & pl.col("dlyask").is_not_null()
                & (pl.col("dlybid") > 0.0)
                & (pl.col("dlyask") > pl.col("dlybid"))
            )
            .then((pl.col("dlyask") - pl.col("dlybid")) / (pl.col("dlyask") + pl.col("dlybid")))
            .otherwise(pl.lit(None, dtype=pl.Float64))
            .alias("__qh__"),
        )
        .with_columns(
            pl.col("__qh__").rolling_median(window_size=20, min_samples=1).over("permno").alias("quoted_half_spread_20d"),
            pl.col("adj_dollar_vol").rolling_mean(window_size=20, min_samples=1).over("permno").alias("adv_20"),
            (pl.col("dlyret_clean").rolling_std(window_size=20, min_samples=2).over("permno") * np.sqrt(252.0)).alias("vol_20_ann"),
        )
    )
    cost_df = compute_cost_params(q_panel, aum=25_000_000.0, eta=0.5, cost_mult=1.0, cost_mode="quoted")
    return mkt, cost_df


def test_backtest_random_signal_gross_near_zero_loses_costs() -> None:
    mkt, cost_df = _load_real_backtest_slice_with_costs()
    dates = mkt["dlycaldt"].unique().sort().to_list()
    pnos = mkt["permno"].unique().sort().to_list()
    rng = np.random.default_rng(12345)

    w_rows_dt = []
    w_rows_p = []
    w_rows_v = []
    for dt in dates[:-1]:
        raw = rng.normal(0.0, 1.0, size=len(pnos))
        raw -= np.mean(raw)
        w = raw / np.sum(np.abs(raw))  # gross leverage = 1.0, dollar neutral
        w_rows_dt.extend([dt] * len(pnos))
        w_rows_p.extend(pnos)
        w_rows_v.extend(w.tolist())

    weights = pl.DataFrame(
        {
            "dlycaldt": w_rows_dt,
            "permno": pl.Series(w_rows_p, dtype=pl.Int32),
            "weight": w_rows_v,
        }
    )
    daily, stats = run_backtest(mkt, weights, cost_df=cost_df, borrow_annual=0.005)
    total_gross = float(daily["gross_ret"].sum())
    total_net = float(daily["net_ret"].sum())
    total_tc = stats["total_tc"]
    total_borrow = stats["total_borrow"]
    total_cost = total_tc + total_borrow
    print(
        f"\n[random backtest v3.2.1 2010-2012] gross={total_gross:+.6f}, cost={total_tc:.6f}, "
        f"borrow={total_borrow:.6f}, net={total_net:+.6f}, "
        f"gross_sharpe={stats['gross_sharpe']:+.3f}, net_sharpe={stats['net_sharpe']:+.3f}"
    )

    assert abs(stats["gross_sharpe"]) < 1.5
    assert total_net < 0.0
    assert total_cost > 0.0
    assert total_net - total_gross == pytest.approx(-total_cost, abs=1e-12)
    assert stats["net_sharpe"] < stats["gross_sharpe"] - 1.0


def test_backtest_lookahead_signal_strongly_positive() -> None:
    """Deliberate look-ahead signal (r_oc at t+1) MUST earn strongly positive Sharpe (sign & timing proof)."""
    mkt, cost_df = _load_real_backtest_slice_with_costs()
    # Compute true next-day intraday return r_oc(t+1) and assign as signal at close t
    with_fwd = (
        mkt.filter(
            (pl.col("dlydelflg") == "N")
            & pl.col("dlyopen").is_not_null()
            & (pl.col("dlyopen") > 0.0)
            & pl.col("dlyclose").is_not_null()
        )
        .sort(["permno", "dlycaldt"])
        .with_columns(
            (pl.col("dlyclose") / pl.col("dlyopen") - 1.0).shift(-1).over("permno").alias("next_r_oc")
        )
        .filter(pl.col("next_r_oc").is_not_null())
        .sort(["dlycaldt", "permno"])
    )
    # Cross-sectionally demean and scale to gross leverage = 1.0
    w_df = (
        with_fwd.with_columns(
            (pl.col("next_r_oc") - pl.col("next_r_oc").mean().over("dlycaldt")).alias("z")
        )
        .with_columns(
            (pl.col("z") / pl.col("z").abs().sum().over("dlycaldt")).fill_null(0.0).alias("weight")
        )
        .select(["dlycaldt", "permno", "weight"])
    )
    daily, stats = run_backtest(mkt, w_df, cost_df=cost_df, borrow_annual=0.005)
    total_gross = float(daily["gross_ret"].sum())
    total_net = float(daily["net_ret"].sum())
    total_tc = stats["total_tc"]
    total_borrow = stats["total_borrow"]
    print(
        f"\n[lookahead backtest v3.2.1 2010-2012] gross={total_gross:+.6f}, cost={total_tc:.6f}, "
        f"borrow={total_borrow:.6f}, net={total_net:+.6f}, "
        f"gross_sharpe={stats['gross_sharpe']:+.3f}, net_sharpe={stats['net_sharpe']:+.3f}"
    )
    assert stats["gross_sharpe"] > 5.0
    assert stats["net_sharpe"] > 3.0


def test_backtest_future_price_changes_leave_orders_unchanged() -> None:
    """Mutating prices/returns strictly after close t must leave all orders & trades <= t identical."""
    d1, d2, d3, d4 = date(2015, 1, 2), date(2015, 1, 5), date(2015, 1, 6), date(2015, 1, 7)
    base_mkt = _make_market_df(
        [
            {"dlycaldt": d1, "permno": 1, "dlyopen": 10.0, "dlyclose": 10.2, "dlyret_clean": 0.02, "dlydelflg": "N", "dlyprcflg": "TR"},
            {"dlycaldt": d1, "permno": 2, "dlyopen": 20.0, "dlyclose": 19.8, "dlyret_clean": -0.01, "dlydelflg": "N", "dlyprcflg": "TR"},
            {"dlycaldt": d2, "permno": 1, "dlyopen": 10.3, "dlyclose": 10.5, "dlyret_clean": 0.03, "dlydelflg": "N", "dlyprcflg": "TR"},
            {"dlycaldt": d2, "permno": 2, "dlyopen": 19.7, "dlyclose": 20.1, "dlyret_clean": 0.015, "dlydelflg": "N", "dlyprcflg": "TR"},
            {"dlycaldt": d3, "permno": 1, "dlyopen": 10.6, "dlyclose": 10.7, "dlyret_clean": 0.019, "dlydelflg": "N", "dlyprcflg": "TR"},
            {"dlycaldt": d3, "permno": 2, "dlyopen": 20.0, "dlyclose": 19.5, "dlyret_clean": -0.03, "dlydelflg": "N", "dlyprcflg": "TR"},
            {"dlycaldt": d4, "permno": 1, "dlyopen": 10.8, "dlyclose": 11.0, "dlyret_clean": 0.028, "dlydelflg": "N", "dlyprcflg": "TR"},
            {"dlycaldt": d4, "permno": 2, "dlyopen": 19.4, "dlyclose": 19.2, "dlyret_clean": -0.015, "dlydelflg": "N", "dlyprcflg": "TR"},
        ]
    )
    # Heavily perturb all prices/returns strictly after d2 (i.e., d3 and d4)
    mutated_mkt = base_mkt.with_columns(
        pl.when(pl.col("dlycaldt") > d2).then(pl.col("dlyopen") * 3.0).otherwise(pl.col("dlyopen")).alias("dlyopen"),
        pl.when(pl.col("dlycaldt") > d2).then(pl.col("dlyclose") * 0.4).otherwise(pl.col("dlyclose")).alias("dlyclose"),
        pl.when(pl.col("dlycaldt") > d2).then(-0.50).otherwise(pl.col("dlyret_clean")).alias("dlyret_clean"),
    )
    weights = pl.DataFrame(
        {
            "dlycaldt": [d1, d1, d2, d2, d3, d3],
            "permno": pl.Series([1, 2, 1, 2, 1, 2], dtype=pl.Int32),
            "weight": [0.3, -0.3, -0.2, 0.2, 0.1, -0.1],
        }
    )
    daily_base, _ = run_backtest(base_mkt, weights, borrow_annual=0.005, default_c=0.0005, default_k=0.002)
    daily_mut, _ = run_backtest(mutated_mkt, weights, borrow_annual=0.005, default_c=0.0005, default_k=0.002)

    # Row 0 (exec d2, orders sized at close d1) MUST be bit-exact identical
    b0 = daily_base.filter(pl.col("dlycaldt") <= d2)
    m0 = daily_mut.filter(pl.col("dlycaldt") <= d2)
    assert len(b0) == 1 and len(m0) == 1
    for col in ("gross_ret", "net_ret", "pnl_co", "pnl_oc", "tc_cost", "borrow_cost", "turnover", "gross_leverage", "net_leverage"):
        assert b0[col][0] == pytest.approx(m0[col][0], abs=0.0)


def test_backtest_daily_nav_accounting_identity() -> None:
    """Verify exact daily NAV evolution: NAV_{t+1} == NAV_t * (1 + pnl_co + pnl_oc - tc - borrow)."""
    mkt = _load_real_backtest_slice()
    dates = mkt["dlycaldt"].unique().sort().to_list()
    pnos = mkt["permno"].unique().sort().to_list()
    rng = np.random.default_rng(7)

    w_rows_dt, w_rows_p, w_rows_v = [], [], []
    for dt in dates[:-1]:
        raw = rng.normal(0.0, 1.0, size=len(pnos))
        raw -= np.mean(raw)
        w = raw / np.sum(np.abs(raw))
        w_rows_dt.extend([dt] * len(pnos))
        w_rows_p.extend(pnos)
        w_rows_v.extend(w.tolist())

    weights = pl.DataFrame(
        {
            "dlycaldt": w_rows_dt,
            "permno": pl.Series(w_rows_p, dtype=pl.Int32),
            "weight": w_rows_v,
        }
    )
    daily, _ = run_backtest(mkt, weights, borrow_annual=0.005, default_c=0.0005, default_k=0.001)

    gross = daily["gross_ret"].to_numpy()
    net = daily["net_ret"].to_numpy()
    pnl_co = daily["pnl_co"].to_numpy()
    pnl_oc = daily["pnl_oc"].to_numpy()
    tc = daily["tc_cost"].to_numpy()
    borrow = daily["borrow_cost"].to_numpy()

    np.testing.assert_allclose(gross, pnl_co + pnl_oc, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(net, pnl_co + pnl_oc - tc - borrow, rtol=1e-12, atol=1e-12)

    nav = np.cumprod(1.0 + net)
    prev_nav = np.concatenate(([1.0], nav[:-1]))
    np.testing.assert_allclose(nav, prev_nav * (1.0 + pnl_co + pnl_oc - tc - borrow), rtol=1e-12, atol=1e-12)
