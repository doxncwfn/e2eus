"""Mandatory Phase 1 hygiene, Vault lock, board/date price limits, label & QR tests for src/cn."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from cn.config import VAULT_START
from cn.alpha.labels import compute_cn_exposures, compute_cn_forward_returns, residualize_cn_targets
from cn.data.loader import assert_vault_locked, drop_vault_exit_labels, load_cn_panel
from cn.data.universe import build_cn_universe, compute_price_limits


def _make_weekdays(start: date, n_days: int) -> list[date]:
    out: list[date] = []
    cur = start
    while len(out) < n_days:
        if cur.weekday() < 5:
            out.append(cur)
        cur += timedelta(days=1)
    return out


def test_vault_guard_blocks_dates_and_exits(tmp_path) -> None:
    dates = [date(2024, 6, 27), date(2024, 6, 28), date(2024, 7, 1), date(2024, 7, 2)]
    df = pl.DataFrame({
        "trade_date": dates,
        "symbol": ["SH600000"] * 4,
        "exit_date": [date(2024, 6, 28), date(2024, 7, 5), date(2024, 7, 8), date(2024, 7, 9)],
        "fwd_ret": [0.01, 0.02, 0.03, 0.04],
        "r_res": [0.005, 0.015, 0.025, 0.035],
        "y_huber": [0.1, 0.2, 0.3, 0.4],
        "y_rank": [0.2, 0.4, 0.6, 0.8],
        "label_censored": [False, False, False, False],
        "label_status": ["valid", "valid", "valid", "valid"],
    })
    p = tmp_path / "panel.parquet"
    df.write_parquet(p)

    with pytest.raises(ValueError, match="CN VAULT LOCKED"):
        load_cn_panel(p, end_date=date(2024, 7, 1), allow_vault=False)

    loaded = load_cn_panel(p, allow_vault=False)
    assert loaded["trade_date"].max() < VAULT_START
    assert len(loaded) == 2

    with pytest.raises(ValueError, match="CN VAULT VIOLATION"):
        assert_vault_locked(df, "trade_date", VAULT_START)

    dropped = drop_vault_exit_labels(loaded, exit_col="exit_date", cutoff=VAULT_START)
    r0 = dropped.filter(pl.col("trade_date") == date(2024, 6, 27))
    r1 = dropped.filter(pl.col("trade_date") == date(2024, 6, 28))
    assert r0["fwd_ret"][0] == pytest.approx(0.01)
    assert r1["fwd_ret"][0] is None
    assert r1["r_res"][0] is None
    assert r1["y_huber"][0] is None
    assert r1["y_rank"][0] is None
    assert r1["exit_date"][0] is None
    assert r1["label_censored"][0] is True


def test_board_date_aware_price_limits_and_rounding() -> None:
    df = pl.DataFrame({
        "symbol": ["SH600000", "SH600000", "SZ300001", "SZ300001", "SH688001", "SZ301001"],
        "trade_date": [
            date(2020, 8, 21),
            date(2020, 8, 21),
            date(2020, 8, 21),
            date(2020, 8, 24),
            date(2020, 8, 21),
            date(2021, 5, 10),
        ],
        "is_st": [0, 1, 0, 0, 0, 1],
        "raw_preclose": [10.05, 10.00, 10.00, 10.00, 50.00, 20.00],
    })
    res = compute_price_limits(df)
    assert res["limit_pct"].to_list() == pytest.approx([0.10, 0.05, 0.10, 0.20, 0.20, 0.20])
    # 10.05 * 1.10 = 11.055 -> round half up = 11.06; 10.05 * 0.90 = 9.045 -> 9.05
    assert res["up_limit_px"][0] == pytest.approx(11.06)
    assert res["down_limit_px"][0] == pytest.approx(9.05)
    assert res["up_limit_px"][1] == pytest.approx(10.50)
    assert res["down_limit_px"][1] == pytest.approx(9.50)
    assert res["up_limit_px"][2] == pytest.approx(11.00)
    assert res["up_limit_px"][3] == pytest.approx(12.00)
    assert res["down_limit_px"][3] == pytest.approx(8.00)
    assert res["up_limit_px"][4] == pytest.approx(60.00)
    assert res["up_limit_px"][5] == pytest.approx(24.00)


def test_suspension_and_bj_excluded_from_can_buy() -> None:
    dates = _make_weekdays(date(2022, 1, 4), 10)
    rows = []
    for sym, vol, amt, ts, st in [
        ("SH600001", 1e6, 5e7, 1, 0),
        ("SH600002", 0.0, 0.0, 0, 0),   # suspended
        ("SH600003", 1e6, 5e7, 1, 1),   # ST
        ("BJ830001", 1e6, 5e7, 1, 0),   # BJ excluded
    ]:
        for i, d in enumerate(dates):
            is_s = (sym == "SH600002") and (i >= 5)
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
                "volume": 0.0 if is_s else 1e6,
                "amount_rmb": 0.0 if is_s else 5e7,
                "tradestatus": 0 if is_s else 1,
                "is_st": st,
                "in_csi1000": True,
                "listing_days": 200,
            })
    univ = build_cn_universe(pl.DataFrame(rows))
    assert "BJ830001" not in univ["symbol"].unique().to_list()
    last_d = dates[-1]
    sub = univ.filter(pl.col("trade_date") == last_d).sort("symbol")
    assert sub["can_buy"].to_list() == [True, False, False]
    assert sub["is_suspended"].to_list() == [False, True, False]
    assert sub["exit_only"].to_list() == [False, False, True]


def test_label_kernel_limit_up_unfilled_limit_down_roll_and_delist() -> None:
    dates = _make_weekdays(date(2022, 3, 1), 12)
    rows = []
    # Sym A: normal trade, open[t+1=1]=10, open[t+H+1=6]=12 -> +20% (H=5)
    for i, d in enumerate(dates):
        o = 10.0 if i < 6 else 12.0
        rows.append({
            "trade_date": d, "symbol": "SH600001",
            "adj_open": o, "adj_close": o, "is_suspended": False,
            "is_open_limit_up": False, "is_open_limit_down": False, "is_terminal_day": False,
        })
    # Sym B: open limit-up on i=1 -> i=0 unfilled
    for i, d in enumerate(dates):
        rows.append({
            "trade_date": d, "symbol": "SH600002",
            "adj_open": 10.0, "adj_close": 10.0, "is_suspended": False,
            "is_open_limit_up": (i == 1), "is_open_limit_down": False, "is_terminal_day": False,
        })
    # Sym C: limit-down on i=6,7 -> exit for i=0 rolls forward to i=8 (open=8.0 -> -20%)
    for i, d in enumerate(dates):
        o = 10.0 if i < 6 else (9.0 if i == 6 else (8.1 if i == 7 else 8.0))
        rows.append({
            "trade_date": d, "symbol": "SH600003",
            "adj_open": o, "adj_close": o, "is_suspended": False,
            "is_open_limit_up": False, "is_open_limit_down": (i in (6, 7)), "is_terminal_day": False,
        })
    # Sym D: delists at i=4 (close=5.0) -> i=0 truncated with -50 bps penalty
    for i, d in enumerate(dates[:5]):
        rows.append({
            "trade_date": d, "symbol": "SH600004",
            "adj_open": 10.0 if i < 4 else 5.0, "adj_close": 10.0 if i < 4 else 5.0,
            "is_suspended": False, "is_open_limit_up": False, "is_open_limit_down": False,
            "is_terminal_day": (i == 4),
        })

    out = compute_cn_forward_returns(pl.DataFrame(rows), horizon=5, delist_penalty=0.005)
    d0 = out.filter(pl.col("trade_date") == dates[0]).sort("symbol")
    assert d0["label_status"].to_list() == ["valid", "unfilled", "rolled_forward", "delist_truncated"]
    assert d0["fwd_ret"][0] == pytest.approx(0.20)
    assert d0["exit_date"][0] == dates[6]
    assert d0["fwd_ret"][1] is None
    assert d0["fwd_ret"][2] == pytest.approx(-0.20)
    assert d0["exit_date"][2] == dates[8]
    assert d0["fwd_ret"][3] == pytest.approx((5.0 * 0.995) / 10.0 - 1.0)
    assert d0["exit_date"][3] == dates[4]


def test_qr_residualization_orthogonality_and_missing_industry() -> None:
    rng = np.random.default_rng(7)
    n_syms = 60
    inds = ["C"] * 25 + ["J"] * 20 + ["E"] * 15
    df = pl.DataFrame({
        "trade_date": [date(2022, 5, 10)] * n_syms,
        "symbol": [f"SH60{i:04d}" for i in range(n_syms)],
        "can_buy": [True] * n_syms,
        "fwd_ret": rng.normal(0.01, 0.04, size=n_syms).tolist(),
        "beta_252d": rng.normal(1.0, 0.3, size=n_syms).tolist(),
        "log_float_mktcap": rng.normal(22.0, 0.6, size=n_syms).tolist(),
        "vol_60d": rng.uniform(0.015, 0.04, size=n_syms).tolist(),
        "sigma_res_20d": rng.uniform(0.015, 0.04, size=n_syms).tolist(),
        "industry_l1": inds,
    })
    out = residualize_cn_targets(df, horizon=5, orth_tol=1e-8)
    r_res = out["r_res"].to_numpy()
    assert np.all(np.isfinite(r_res))
    assert abs(float(np.sum(r_res))) < 1e-8
    for code in ("C", "J", "E"):
        m = np.array([x == code for x in out["industry_l1"].to_list()])
        assert abs(float(np.sum(r_res[m]))) < 1e-8
    assert np.max(np.abs(out["y_huber"].to_numpy())) <= 4.0 + 1e-12
