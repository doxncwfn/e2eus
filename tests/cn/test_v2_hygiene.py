"""Mandatory v2.0a survivorship, ST risk-hygiene, limit, and compact-cache CI tests for src/cn."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from cn.config import (
    CANARY_DELISTED,
    CSI1000_WEIGHTS_PATH,
    INTRADAY_5M_PATH,
    INTRADAY_FEATURES,
    VALUATION_PIT_PATH,
)
from cn.sim.optimizer import solve_cn_index_enhanced
from cn.data.universe import build_cn_universe, compute_price_limits


def _make_weekdays(start: date, n_days: int) -> list[date]:
    out: list[date] = []
    cur = start
    while len(out) < n_days:
        if cur.weekday() < 5:
            out.append(cur)
        cur += timedelta(days=1)
    return out


def test_is_st_enforces_can_buy_exit_only_and_5pct_limits() -> None:
    dates = _make_weekdays(date(2021, 5, 3), 25)
    rows = []
    # Main Board SH600100 flips is_st 0->1 on day 15; ChiNext SZ300100 flips 0->1 on day 15 (stays +/-20%)
    for sym in ("SH600100", "SZ300100"):
        for i, d in enumerate(dates):
            rows.append({
                "trade_date": d,
                "symbol": sym,
                "adj_open": 10.0,
                "adj_high": 10.1,
                "adj_low": 9.9,
                "adj_close": 10.0,
                "raw_open": 10.0,
                "raw_high": 10.1,
                "raw_low": 9.9,
                "raw_close": 10.0,
                "raw_preclose": 10.0,
                "volume": 5e6,
                "amount_rmb": 5e7,
                "tradestatus": 1,
                "is_st": 1 if i >= 15 else 0,
                "in_csi1000": True,
                "listing_days": 500,
            })
    univ = build_cn_universe(pl.DataFrame(rows))

    # Main Board pre-ST vs ST
    sh_pre = univ.filter((pl.col("symbol") == "SH600100") & (pl.col("trade_date") == dates[14]))
    sh_st = univ.filter((pl.col("symbol") == "SH600100") & (pl.col("trade_date") == dates[15]))
    assert bool(sh_pre["can_buy"][0]) is True
    assert sh_pre["limit_pct"][0] == pytest.approx(0.10)
    assert bool(sh_st["can_buy"][0]) is False
    assert sh_st["limit_pct"][0] == pytest.approx(0.05)
    assert sh_st["up_limit_px"][0] == pytest.approx(10.50)
    assert sh_st["down_limit_px"][0] == pytest.approx(9.50)

    # ChiNext post-2020-08-24 ST stays +/-20% while can_buy flips False
    sz_st = univ.filter((pl.col("symbol") == "SZ300100") & (pl.col("trade_date") == dates[15]))
    assert bool(sz_st["can_buy"][0]) is False
    assert sz_st["limit_pct"][0] == pytest.approx(0.20)

    # Optimizer enforces u+ == 0 when a held stock flips ST (exit_only)
    n = 6
    wb = np.full(n, 1.0 / n)
    w_prev = np.full(n, 1.0 / n)
    mu = np.array([0.05, 0.01, 0.0, -0.01, -0.02, -0.03])  # stock 0 most attractive alpha, but ST!
    can_buy = np.array([False, True, True, True, True, True])
    is_susp = np.zeros(n, dtype=bool)
    exit_only = np.array([True, False, False, False, False, False])
    res = solve_cn_index_enhanced(
        mu=mu,
        w_b=wb,
        w_prev=w_prev,
        b_mat=np.zeros((n, 2)),
        f_sqrt_h=np.array([0.01, 0.005]),
        d_sqrt_h=np.full(n, 0.02),
        x_z=np.zeros((n, 2)),
        c_buy=np.full(n, 0.0005),
        c_sell=np.full(n, 0.0010),
        k_imp=np.full(n, 0.001),
        adv_20_rmb=np.full(n, 5e7),
        can_buy=can_buy,
        exit_only=exit_only,
        is_suspended=is_susp,
        lam=4.0,
        opt_c=1.0,
        w_active_max=0.005,
    )
    assert res.status in {"optimal", "optimal_inaccurate"}
    assert res.w[0] <= w_prev[0] + 1e-6, f"ST stock 0 was bought: {res.w[0]} > {w_prev[0]}"


def test_v2_valuation_cache_hygiene() -> None:
    if not VALUATION_PIT_PATH.exists():
        pytest.skip("VALUATION_PIT_PATH not built yet")
    df = pl.read_parquet(VALUATION_PIT_PATH)
    w = pl.read_parquet(CSI1000_WEIGHTS_PATH, columns=["symbol"])
    csi_union = {s.upper() for s in w["symbol"].unique().to_list() if not s.upper().startswith("BJ")}
    syms = set(df["symbol"].unique().to_list())

    for c in CANARY_DELISTED:
        assert c in syms, f"Missing delisted canary {c} in valuation cache"
    assert len(csi_union & syms) / len(csi_union) >= 0.99
    assert df.filter(pl.col("symbol").str.starts_with("BJ")).height == 0
    for banned in ("pe_ttm", "pb_mrq", "ps_ttm"):
        assert banned not in df.columns, f"Excluded column {banned} found in v2.0a valuation cache"
    assert set(df["is_st"].unique().to_list()).issubset({0, 1})
    assert int(df["is_st"].sum()) > 100_000
    assert float(df["turn"].median()) < 0.5
    assert df.filter(pl.col("circ_mv").is_not_null() & (pl.col("circ_mv") <= 0.0)).height == 0


def test_v2_intraday_cache_hygiene() -> None:
    if not INTRADAY_5M_PATH.exists():
        pytest.skip("INTRADAY_5M_PATH not built yet")
    assert INTRADAY_5M_PATH.stat().st_size / 1e6 < 1000.0
    df = pl.read_parquet(INTRADAY_5M_PATH)
    w = pl.read_parquet(CSI1000_WEIGHTS_PATH, columns=["symbol"])
    csi_union = {s.upper() for s in w["symbol"].unique().to_list() if not s.upper().startswith("BJ")}
    syms = set(df["symbol"].unique().to_list())

    for c in CANARY_DELISTED:
        assert c in syms, f"Missing delisted canary {c} in intraday cache"
    assert len(csi_union & syms) / len(csi_union) >= 0.99
    assert df.filter(pl.col("symbol").str.starts_with("BJ")).height == 0
    for col in INTRADAY_FEATURES:
        assert col in df.columns, f"Missing intraday feature {col}"

    # Bounded ratio sanity checks
    for col, lo, hi in [
        ("first_30m_vol_share", -1e-6, 1.0001),
        ("afternoon_vol_share", -1e-6, 1.0001),
        ("intraday_rv_jump", -1e-6, 1.0001),
        ("signed_vol_imb_5m", -1.0001, 1.0001),
    ]:
        s = df[col].drop_nulls()
        assert len(s) > 0
        assert float(s.min()) >= lo and float(s.max()) <= hi, f"{col} out of bounds: [{s.min()}, {s.max()}]"

    assert df["trade_date"].max() >= date(2026, 12, 18)
