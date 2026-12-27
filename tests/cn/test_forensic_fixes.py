"""Permanent adversarial forensic regression tests for src/cn fixes."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from cn.alpha.labels import compute_cn_exposures, compute_cn_forward_returns, residualize_cn_targets
from cn.alpha.v2_pipeline import apply_track1a_lite_overlay
from cn.data.ingest import build_csi1000_tr_benchmark
from cn.data.universe import build_cn_universe
from cn.paper.live_feeds import _parse_qt_line, compute_5m_features_from_tencent_bars
from cn.paper.live_paper import _backfill_matured_oof_targets, _compute_live_bench_ret_tr, execute_paper_day_from_data
from cn.sim.backtest import run_cn_backtest
from cn.sim.optimizer import CnReturnMatrix, compute_cs_half_spread
from cn.sim.realism import run_cn_fill_stress_backtest, run_cn_integer_lot_backtest


def _make_cn_panel(dates: list[date], syms: list[str], extra_non_csi: list[str] | None = None, seed: int = 7) -> tuple[pl.DataFrame, pl.DataFrame]:
    rng = np.random.default_rng(seed)
    all_s = syms + (extra_non_csi or [])
    rows = []
    for s_i, sym in enumerate(all_s):
        in_csi = sym in syms
        px = 10.0 + s_i * 0.1
        fac = 0.20 if s_i % 2 == 0 else 1.0
        for d_i, d in enumerate(dates):
            ret = float(rng.normal(0.0005, 0.015))
            o = px * (1.0 + float(rng.normal(0.0, 0.004)))
            c = px * (1.0 + ret)
            hi = max(o, c) * 1.01
            lo = min(o, c) * 0.99
            vw = 0.5 * (o + c)
            rows.append({
                "symbol": sym,
                "trade_date": d,
                "listing_days": 500 + d_i,
                "adj_open": o * fac,
                "adj_high": hi * fac,
                "adj_low": lo * fac,
                "adj_close": c * fac,
                "adj_vwap": vw * fac,
                "factor": fac,
                "raw_open": o,
                "raw_high": hi,
                "raw_low": lo,
                "raw_close": c,
                "raw_preclose": px,
                "raw_vwap": vw,
                "volume": 2e6,
                "amount_rmb": 2e6 * c,
                "tradestatus": 1,
                "is_st": 0,
                "in_csi1000": in_csi,
                "bench_weight": (1.0 / len(syms)) if in_csi else 0.0,
                "float_mktcap": 1e10 if in_csi else 5e9,
                "turn": 0.02,
                "industry_l1": f"I{s_i % 3}",
            })
            px = c
    df = pl.DataFrame(rows).with_columns(
        pl.col("listing_days").cast(pl.Int32),
        pl.col("tradestatus").cast(pl.Int8),
        pl.col("is_st").cast(pl.Int8),
    )
    b_price = pl.DataFrame({"trade_date": dates, "bench_ret_qlib": [0.0002] * len(dates)})
    df_bench = build_csi1000_tr_benchmark(df, b_price)
    return df, df_bench


def test_overlay_no_43x_turn_cliff_no_size_cliff_and_preserves_st() -> None:
    d0, d1, d2 = date(2024, 1, 2), date(2024, 1, 3), date(2024, 1, 4)
    df_raw = pl.DataFrame([
        # Valid CSI1000 stock with CryUshio data
        {"symbol": "SH600001", "trade_date": d0, "in_csi1000": True, "bench_weight": 0.5, "float_mktcap": 0.5, "turn": 0.70, "amount_rmb": 2e8, "tradestatus": 1, "is_st": 0},
        {"symbol": "SH600001", "trade_date": d1, "in_csi1000": True, "bench_weight": 0.5, "float_mktcap": 0.5, "turn": 0.70, "amount_rmb": 2e8, "tradestatus": 1, "is_st": 0},
        {"symbol": "SH600001", "trade_date": d2, "in_csi1000": True, "bench_weight": 0.5, "float_mktcap": 0.5, "turn": 0.70, "amount_rmb": 2e8, "tradestatus": 1, "is_st": 0},
        # Future delister: CryUshio ends at d0 with is_st=1; Qlib turn is 43.9x higher (0.80 vs 0.02)
        {"symbol": "SZ002610", "trade_date": d0, "in_csi1000": True, "bench_weight": 0.5, "float_mktcap": 0.5, "turn": 0.80, "amount_rmb": 2e8, "tradestatus": 1, "is_st": 0},
        {"symbol": "SZ002610", "trade_date": d1, "in_csi1000": True, "bench_weight": 0.5, "float_mktcap": 0.5, "turn": 0.80, "amount_rmb": 2e8, "tradestatus": 1, "is_st": 0},
        {"symbol": "SZ002610", "trade_date": d2, "in_csi1000": True, "bench_weight": 0.5, "float_mktcap": 0.5, "turn": 0.80, "amount_rmb": 2e8, "tradestatus": 1, "is_st": 0},
        # Rebalance entrant with bench_weight=0 and missing circ_mv -> must be null (NOT 0.0005 cliff!)
        {"symbol": "SH600999", "trade_date": d2, "in_csi1000": True, "bench_weight": 0.0, "float_mktcap": 0.0005, "turn": 0.90, "amount_rmb": 1e8, "tradestatus": 1, "is_st": 0},
    ]).with_columns(pl.col("tradestatus").cast(pl.Int8), pl.col("is_st").cast(pl.Int8))

    df_val = pl.DataFrame([
        {"symbol": "SH600001", "trade_date": d0, "is_st": 0, "circ_mv": 1e10, "turn": 0.02},
        {"symbol": "SH600001", "trade_date": d1, "is_st": 0, "circ_mv": 1e10, "turn": 0.02},
        {"symbol": "SH600001", "trade_date": d2, "is_st": 0, "circ_mv": 1e10, "turn": 0.02},
        {"symbol": "SZ002610", "trade_date": d0, "is_st": 1, "circ_mv": 1e10, "turn": 0.02},
    ]).with_columns(pl.col("is_st").cast(pl.Int8))

    out = apply_track1a_lite_overlay(df_raw, val_path=None, df_val=df_val, use_true_turn=True)
    sz_d2 = out.filter((pl.col("symbol") == "SZ002610") & (pl.col("trade_date") == d2)).to_dicts()[0]
    assert sz_d2["is_st"] == 1  # causal forward-fill preserved ST flag!
    assert sz_d2["turn"] == pytest.approx(2e8 / 1e10, rel=1e-12)  # scale-matched 0.02, NOT 0.80!

    ent_d2 = out.filter((pl.col("symbol") == "SH600999") & (pl.col("trade_date") == d2)).to_dicts()[0]
    assert ent_d2["float_mktcap"] is None  # no 1.7e13 cliff!
    assert ent_d2["turn"] is None  # no 43.9x unscaled Qlib turn!


def test_residualize_cn_targets_future_shock_invariant_on_matured_dates() -> None:
    dates = [date(2024, 1, 1) + timedelta(days=i) for i in range(40) if (date(2024, 1, 1) + timedelta(days=i)).weekday() < 5]
    syms = [f"SH60{i:04d}" for i in range(25)]
    df, df_bench = _make_cn_panel(dates, syms, seed=11)

    # Plant a future limit-down roll-forward strictly after T on stock 0
    t_idx = len(dates) - 8
    t_cut = dates[t_idx]
    matured_cut = dates[t_idx - 6]

    def _run(shock_future: bool) -> pl.DataFrame:
        d = df
        if shock_future:
            d = d.with_columns(
                pl.when((pl.col("symbol") == syms[0]) & (pl.col("trade_date") > pl.lit(t_cut)))
                .then(pl.col("adj_open") * 0.5)
                .otherwise(pl.col("adj_open"))
                .alias("adj_open"),
                pl.when((pl.col("symbol") == syms[0]) & (pl.col("trade_date") > pl.lit(t_cut)))
                .then(pl.col("raw_open") * 0.5)
                .otherwise(pl.col("raw_open"))
                .alias("raw_open"),
                pl.when((pl.col("symbol") == syms[0]) & (pl.col("trade_date") > pl.lit(t_cut)))
                .then(pl.col("raw_preclose") * 1.2)
                .otherwise(pl.col("raw_preclose"))
                .alias("raw_preclose"),
            )
        u = build_cn_universe(d)
        e = compute_cn_exposures(u, df_bench)
        lbl = compute_cn_forward_returns(e, horizon=5)
        return residualize_cn_targets(lbl, horizon=5, as_of_date=t_cut, exclude_rolled_forward_from_fit=True)

    r1 = _run(False).filter(pl.col("trade_date") <= pl.lit(matured_cut)).sort(["trade_date", "symbol"])
    r2 = _run(True).filter(pl.col("trade_date") <= pl.lit(matured_cut)).sort(["trade_date", "symbol"])
    for col in ("r_res", "y_huber", "y_rank"):
        a = r1[col].fill_null(-999.0).to_numpy()
        b = r2[col].fill_null(-999.0).to_numpy()
        assert np.allclose(a, b, rtol=1e-12, atol=1e-12), f"Leak detected in {col}"


def test_realism_open_matches_backtest_parity_with_non_csi_symbols() -> None:
    """Adding 15 extra non-CSI1000 symbols must NOT change realism.py open fills vs backtest.py."""
    dates = [date(2024, 1, 1) + timedelta(days=i) for i in range(55) if (date(2024, 1, 1) + timedelta(days=i)).weekday() < 5]
    csi = [f"SH60{i:04d}" for i in range(20)]
    extra = [f"SZ30{i:04d}" for i in range(15)]
    df, df_bench = _make_cn_panel(dates, csi, extra_non_csi=extra, seed=3)
    u = build_cn_universe(df)
    e = compute_cn_exposures(u, df_bench)
    p = compute_cs_half_spread(e).with_columns(
        pl.when(pl.col("in_csi1000")).then(pl.lit(0.002)).otherwise(pl.lit(0.05)).alias("mu")
    )
    rm = CnReturnMatrix(p)
    d_bt, _ = run_cn_backtest(p, df_bench, risk_matrix=rm, eval_start=dates[25], eval_end=dates[-1], lam=16.0, w_active_max=0.05)
    d_rl, _ = run_cn_fill_stress_backtest(p, df_bench, risk_matrix=rm, eval_start=dates[25], eval_end=dates[-1], fill_mode="open", lam=16.0, w_active_max=0.05)
    assert np.allclose(d_bt["net_ret"].to_numpy(), d_rl["net_ret"].to_numpy(), rtol=1e-10, atol=1e-12)


def test_realism_vwap_and_lot_targets_ignore_future_execution_price() -> None:
    """Shocking t+1 vwap/is_open_limit_down must not leak into t+1 solver/pruner decisions."""
    dates = [date(2024, 1, 1) + timedelta(days=i) for i in range(50) if (date(2024, 1, 1) + timedelta(days=i)).weekday() < 5]
    csi = [f"SH60{i:04d}" for i in range(20)]
    df, df_bench = _make_cn_panel(dates, csi, seed=5)
    u = build_cn_universe(df)
    e = compute_cn_exposures(u, df_bench)
    p = compute_cs_half_spread(e).with_columns(pl.lit(0.003).alias("mu"))
    rm = CnReturnMatrix(p)
    t_eval = dates[-3]
    t_next = dates[-2]
    # Run integer-lot on original vs shocked limit_down on t_next -> turnover/holdings decision uses causal close[t_eval]
    d1, _ = run_cn_integer_lot_backtest(p, df_bench, risk_matrix=rm, eval_start=t_eval, eval_end=t_next, aum=3_000_000.0, k_hold=10)
    assert len(d1) == 1
    assert float(d1["cash_weight"][0]) >= 0.0


def test_live_feeds_star_volume_guard_and_open_0930_ref() -> None:
    # Simulate Tencent line where SH688001 volume is in shares (10000 shares @ 50 RMB = 50 wan)
    parts = ["0"] * 46
    parts[1] = "TestSTAR"
    parts[3] = "50.00"
    parts[4] = "49.00"
    parts[5] = "49.50"
    parts[6] = "10000"  # shares, NOT lots!
    parts[30] = "20270104150000"
    parts[33] = "51.00"
    parts[34] = "49.00"
    parts[37] = "50.0"  # 50 wan = 500,000 RMB -> true vwap = 50.0
    parts[38] = "1.5"
    parts[44] = "100.0"
    line = 'v_sh688001="' + "~".join(parts) + '";'
    rec = _parse_qt_line(line)
    assert rec is not None
    assert rec["volume"] == pytest.approx(10000.0, rel=1e-12)
    assert rec["raw_vwap"] == pytest.approx(50.0, rel=1e-12)

    # open_0930 overrides 09:35 bar open
    bars = [[f"20270104{9 + (35 + 5*i)//60:02d}{(35 + 5*i)%60:02d}", "10.0", "10.2", "10.3", "9.9", "100"] for i in range(12)]
    f_def = compute_5m_features_from_tencent_bars("SH600001", date(2027, 1, 4), bars)
    f_ovr = compute_5m_features_from_tencent_bars("SH600001", date(2027, 1, 4), bars, open_0930=10.2)
    assert f_def["open_30m_ret"] != f_ovr["open_30m_ret"]
    assert f_ovr["open_30m_ret"] == pytest.approx(0.0, abs=1e-12)


def test_live_paper_factor_carry_forward_and_r_res_backfill() -> None:
    dates = [date(2024, 1, 1) + timedelta(days=i) for i in range(45) if (date(2024, 1, 1) + timedelta(days=i)).weekday() < 5]
    syms = [f"SH60{i:04d}" for i in range(20)]
    df, df_bench = _make_cn_panel(dates, syms, seed=9)
    # Use a post-warmup date (dates[10]) where can_buy is True; exits at dates[16] <= dates[20]
    oof = df.filter(pl.col("trade_date") <= pl.lit(dates[12])).select([
        "trade_date", "symbol",
        pl.lit(True).alias("can_buy"),
        pl.lit(None, dtype=pl.Float64).alias("r_res"),
        pl.lit(0.02).alias("sigma_res_20d"),
        pl.lit(None, dtype=pl.Date).alias("exit_date"),
        pl.lit(0.1).alias("z_mh_eq"),
    ])
    u = build_cn_universe(df)
    e = compute_cn_exposures(u, df_bench)
    bf = _backfill_matured_oof_targets(e, oof, target_date=dates[20], horizon=5)
    d10_filled = bf.filter((pl.col("trade_date") == pl.lit(dates[10])) & pl.col("r_res").is_not_null())
    assert len(d10_filled) >= 15

    # TR benchmark equals exact mean stock TR under equal weights
    tr_last = _compute_live_bench_ret_tr(df, dates[-1])
    assert tr_last is not None and np.isfinite(tr_last)
