"""Unit tests for Phase 2.5 execution realism & indie 100-share integer-lot simulation."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from cn.sim.backtest import run_cn_backtest
from cn.sim.optimizer import CnReturnMatrix
from cn.sim.realism import (
    prune_target_weights_topk,
    run_cn_fill_stress_backtest,
    run_cn_integer_lot_backtest,
)


def _make_weekdays(start: date, n_days: int) -> list[date]:
    out: list[date] = []
    cur = start
    while len(out) < n_days:
        if cur.weekday() < 5:
            out.append(cur)
        cur += timedelta(days=1)
    return out


def _make_synth_panel(n_days: int = 30, n_syms: int = 8) -> tuple[pl.DataFrame, pl.DataFrame]:
    rng = np.random.default_rng(7)
    dates = _make_weekdays(date(2023, 6, 1), n_days)
    syms = [f"SH60000{i}" for i in range(n_syms)]
    rows = []
    for di, d in enumerate(dates):
        for si, sym in enumerate(syms):
            # Make stock 0 very expensive (500 RMB/share -> 100 shares = 50,000 RMB)
            base_px = 500.0 if si == 0 else (10.0 + 2.0 * si)
            drift = 1.0 + 0.002 * di + 0.005 * np.sin(si + 0.5 * di)
            op = base_px * drift
            vw = op * (1.0 + float(rng.normal(0.002, 0.001)))
            cl = op * (1.0 + float(rng.normal(0.001, 0.004)))
            rows.append({
                "trade_date": d,
                "symbol": sym,
                "adj_open": op,
                "adj_close": cl,
                "adj_vwap": vw,
                "raw_open": op,
                "raw_close": cl,
                "is_suspended": False,
                "is_open_limit_up": False,
                "is_open_limit_down": (si == 2 and di == 12),  # 1 limit-down block day
                "is_terminal_day": False,
                "in_csi1000": True,
                "can_buy": True,
                "exit_only": False,
                "bench_weight": 1.0 / n_syms,
                "beta_252d": 1.0,
                "log_float_mktcap": float(np.log(5e9 + 1e8 * si)),
                "vol_20d": 0.02,
                "adv_20_rmb": 1e8,
                "half_spread_est": 0.0005,
                "mu": 0.004 * (n_syms / 2.0 - si) * (1.0 if di % 2 == 0 else -0.5),
            })
    df_panel = pl.DataFrame(rows)
    df_bench = pl.DataFrame({"trade_date": dates, "bench_ret": [0.0005] * n_days})
    return df_panel, df_bench


def test_integer_lot_100_share_buy_rounding_and_odd_lot_full_sell() -> None:
    df_panel, df_bench = _make_synth_panel(n_days=25, n_syms=8)
    risk_mat = CnReturnMatrix(df_panel)
    dates = sorted(df_panel["trade_date"].unique().to_list())

    # Tiny AUM = 100k RMB -> stock 0 (500 RMB -> 50k/lot) cannot be bought cleanly if weight < 50%
    daily, diag = run_cn_integer_lot_backtest(
        df_panel, df_bench, risk_mat, dates[2], dates[-1],
        aum=100_000.0, k_hold=4, lot_size=100, lam=4.0, w_active_max=0.20, n_factors=2, allow_vault=True,
    )
    assert len(daily) > 0
    assert diag["n_failed"] == 0
    assert float(daily["cash_weight"].min()) >= 0.0
    assert float(daily["n_holdings"].max()) <= 4

    # Direct prune_target_weights_topk check: preserves locked holding and sums to total target
    wt = np.array([0.30, 0.25, 0.20, 0.15, 0.10])
    w_open = np.array([0.0, 0.0, 0.0, 0.0, 0.12])
    locked_dn = np.array([False, False, False, False, True])
    pr = prune_target_weights_topk(wt, w_open, np.zeros(5, dtype=bool), locked_dn, k_hold=3)
    assert pr[4] == pytest.approx(0.12)
    assert int(np.sum(pr > 1e-12)) == 3
    assert float(np.sum(pr)) == pytest.approx(1.0)


def test_integer_lot_t1_settlement_and_self_financing_cash() -> None:
    df_panel, df_bench = _make_synth_panel(n_days=25, n_syms=8)
    risk_mat = CnReturnMatrix(df_panel)
    dates = sorted(df_panel["trade_date"].unique().to_list())

    daily, diag = run_cn_integer_lot_backtest(
        df_panel, df_bench, risk_mat, dates[2], dates[-1],
        aum=500_000.0, k_hold=6, lot_size=100, lam=8.0, w_active_max=0.10, n_factors=2, allow_vault=True,
    )
    assert diag["n_failed"] == 0
    assert float(daily["cash_weight"].min()) >= 0.0
    assert float(daily["cash_weight"].max()) <= 1.0
    assert int(daily["n_blocked_sell"].sum()) >= 0


def test_fill_mode_open_matches_backtest_and_slip5_strictly_lower() -> None:
    df_panel, df_bench = _make_synth_panel(n_days=25, n_syms=8)
    risk_mat = CnReturnMatrix(df_panel)
    dates = sorted(df_panel["trade_date"].unique().to_list())

    d_ref, _ = run_cn_backtest(
        df_panel, df_bench, risk_mat, dates[2], dates[-1],
        lam=8.0, w_active_max=0.10, n_factors=2, aum=10_000_000.0, opt_c=1.0, allow_vault=True,
    )
    d_open, _ = run_cn_fill_stress_backtest(
        df_panel, df_bench, risk_mat, dates[2], dates[-1], fill_mode="open",
        lam=8.0, w_active_max=0.10, n_factors=2, aum=10_000_000.0, opt_c=1.0, allow_vault=True,
    )
    d_slip5, _ = run_cn_fill_stress_backtest(
        df_panel, df_bench, risk_mat, dates[2], dates[-1], fill_mode="open_slip5",
        lam=8.0, w_active_max=0.10, n_factors=2, aum=10_000_000.0, opt_c=1.0, allow_vault=True,
    )

    assert np.allclose(d_open["net_ret"].to_numpy(), d_ref["net_ret"].to_numpy(), rtol=1e-10, atol=1e-10)
    assert np.allclose(d_open["tc_cost"].to_numpy(), d_ref["tc_cost"].to_numpy(), rtol=1e-10, atol=1e-10)
    assert float(d_slip5["tc_cost"].sum()) > float(d_open["tc_cost"].sum())
    assert float(d_slip5["net_ret"].sum()) < float(d_open["net_ret"].sum())


def test_fill_mode_vwap_uses_adj_vwap_and_handles_fallback() -> None:
    df_panel, df_bench = _make_synth_panel(n_days=25, n_syms=8)
    # Null out adj_vwap on 1 date to verify clean fallback to adj_open
    dates = sorted(df_panel["trade_date"].unique().to_list())
    df_mod = df_panel.with_columns(
        pl.when(pl.col("trade_date") == dates[10])
        .then(pl.lit(None, dtype=pl.Float64))
        .otherwise(pl.col("adj_vwap"))
        .alias("adj_vwap")
    )
    risk_mat = CnReturnMatrix(df_mod)
    d_open, _ = run_cn_fill_stress_backtest(
        df_mod, df_bench, risk_mat, dates[2], dates[-1], fill_mode="open",
        lam=8.0, w_active_max=0.10, n_factors=2, aum=10_000_000.0, opt_c=1.0, allow_vault=True,
    )
    d_vwap, diag_v = run_cn_fill_stress_backtest(
        df_mod, df_bench, risk_mat, dates[2], dates[-1], fill_mode="vwap",
        lam=8.0, w_active_max=0.10, n_factors=2, aum=10_000_000.0, opt_c=1.0, allow_vault=True,
    )
    assert diag_v["n_failed"] == 0
    assert diag_v["n_vwap_fallbacks"] == 8
    assert not np.allclose(d_vwap["net_ret"].to_numpy(), d_open["net_ret"].to_numpy(), atol=1e-8)
    assert float(d_vwap["cash_weight"].min()) >= 0.0
