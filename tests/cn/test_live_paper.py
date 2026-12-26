"""Unit & integration tests for src/cn/live_paper.py and src/cn/live_feeds.py."""

from __future__ import annotations

import hashlib
import json
from datetime import date, timedelta
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
import pytest

from cn.config import ALL_FEATURES, INTRADAY_FEATURES, INTRADAY_RAW_FEATURES
from cn.paper.live_feeds import StaleFeedError, compute_5m_features_from_tencent_bars
from cn.paper.live_paper import (
    _execute_indie_lots,
    evaluate_live_kill_gates,
    execute_paper_day_from_data,
)


def _make_weekdays(start: date, n_days: int) -> list[date]:
    out: list[date] = []
    cur = start
    while len(out) < n_days:
        if cur.weekday() < 5:
            out.append(cur)
        cur += timedelta(days=1)
    return out


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    h.update(p.read_bytes())
    return "sha256:" + h.hexdigest()


def _bootstrap_synthetic_env(tmp_path: Path, n_syms: int = 40, n_hist: int = 80) -> tuple[Path, Path, Path, list[date], list[str]]:
    rng = np.random.default_rng(7)
    dates = _make_weekdays(date(2026, 8, 3), n_hist + 3)
    hist_dates = dates[:n_hist]
    syms = [f"SH60{i:04d}" for i in range(n_syms)]

    # Minimal valid LightGBM text boosters (51 features)
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    feat_cols = list(ALL_FEATURES + INTRADAY_FEATURES)
    x_dummy = rng.normal(size=(200, len(feat_cols))).astype(np.float32)
    y_dummy = (0.3 * x_dummy[:, 0] + rng.normal(0.0, 0.5, size=200)).astype(np.float64)
    model_meta = {}
    for h in (5, 10, 20):
        m = lgb.LGBMRegressor(n_estimators=5, max_depth=2, random_state=h, verbose=-1)
        m.fit(x_dummy, y_dummy)
        mp = models_dir / f"lgbm_h{h}.txt"
        m.booster_.save_model(str(mp))
        model_meta[f"h{h}"] = {"file": mp.name, "sha256": _sha256_file(mp)}
    (models_dir / "manifest.json").write_text(json.dumps({
        "training_cutoff": "2026-12-21",
        "feature_cols": feat_cols,
        "models": model_meta,
    }), encoding="utf-8")

    # Rolling state
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    d_rows = []
    for di, d in enumerate(hist_dates):
        for si, sym in enumerate(syms):
            px = float(10.0 + 0.5 * si + 0.05 * di + 0.1 * np.sin(si + di))
            row: dict = {
                "symbol": sym, "trade_date": d, "listing_days": 500 + di,
                "raw_open": px, "raw_high": px * 1.01, "raw_low": px * 0.99, "raw_close": px, "raw_preclose": px,
                "adj_open": px, "adj_high": px * 1.01, "adj_low": px * 0.99, "adj_close": px, "adj_vwap": px,
                "factor": 1.0, "volume": 5e6, "amount_rmb": 5e7, "tradestatus": 1, "is_st": 0,
                "float_mktcap": 1e10 + 1e8 * si, "in_csi1000": True, "bench_weight": 1.0 / n_syms, "turn": 0.02,
                "n_5m_bars": 48,
            }
            for c in INTRADAY_RAW_FEATURES:
                row[c] = float(rng.normal(0.0, 0.01))
            d_rows.append(row)
    pl.DataFrame(d_rows).with_columns(
        pl.col("is_st").cast(pl.Int8), pl.col("tradestatus").cast(pl.Int8),
        pl.col("listing_days").cast(pl.Int32), pl.col("n_5m_bars").cast(pl.Int16),
    ).write_parquet(state_dir / "rolling_daily_300d.parquet")

    pl.DataFrame({
        "trade_date": hist_dates,
        "bench_close": [6000.0 + i for i in range(n_hist)],
        "bench_ret": [0.0005] * n_hist,
    }).write_parquet(state_dir / "rolling_bench_300d.parquet")

    oof_rows = []
    for di, d in enumerate(hist_dates[-30:]):
        for si, sym in enumerate(syms):
            r = float(rng.normal(0.0, 0.02))
            oof_rows.append({
                "trade_date": d, "symbol": sym, "can_buy": True,
                "r_res": r, "sigma_res_20d": 0.02, "exit_date": dates[n_hist - 30 + di + 6] if (n_hist - 30 + di + 6) < len(dates) else None,
                "z_mh_eq": 0.3 * (r / 0.02) + float(rng.normal(0.0, 0.5)),
            })
    pl.DataFrame(oof_rows).write_parquet(state_dir / "rolling_oof_750d.parquet")

    ledger_dir = tmp_path / "ledger"
    return models_dir, state_dir, ledger_dir, dates, syms


def _make_day_inputs(target_dt: date, syms: list[str], seed: int = 11) -> tuple[dict, pl.DataFrame, pl.DataFrame]:
    rng = np.random.default_rng(seed)
    bench = {"symbol": "SH000852", "trade_date": target_dt, "bench_close": 6100.0, "bench_preclose": 6080.0, "bench_ret": 6100.0 / 6080.0 - 1.0}
    q_rows = []
    m5_rows = []
    for si, sym in enumerate(syms):
        px = float(14.0 + 0.5 * si)
        q_rows.append({
            "symbol": sym, "trade_date": target_dt, "is_st": 0,
            "raw_open": px, "raw_high": px * 1.015, "raw_low": px * 0.99, "raw_close": px * 1.005,
            "raw_preclose": px, "raw_vwap": px * 1.002, "volume": 5e6, "amount_rmb": 5e7,
            "tradestatus": 1, "turn": 0.02, "circ_mv": 1e10 + 1e8 * si,
        })
        m5_r: dict = {"symbol": sym, "trade_date": target_dt, "n_5m_bars": 48}
        for c in INTRADAY_RAW_FEATURES:
            m5_r[c] = float(rng.normal(0.0, 0.01))
        m5_rows.append(m5_r)
    df_q = pl.DataFrame(q_rows).with_columns(pl.col("is_st").cast(pl.Int8), pl.col("tradestatus").cast(pl.Int8))
    df_m5 = pl.DataFrame(m5_rows).with_columns(pl.col("n_5m_bars").cast(pl.Int16))
    return bench, df_q, df_m5


def test_live_paper_idempotency_no_duplicate_rows(tmp_path: Path) -> None:
    models_dir, state_dir, ledger_dir, dates, syms = _bootstrap_synthetic_env(tmp_path)
    t1 = dates[-3]
    bench, df_q, df_m5 = _make_day_inputs(t1, syms)

    r1 = execute_paper_day_from_data(models_dir, state_dir, ledger_dir, t1, bench, df_q, df_m5, set(syms))
    assert r1["status"] == "OK"
    eq1 = (ledger_dir / "equity.csv").read_bytes()
    ord1 = (ledger_dir / "orders_latest.json").read_bytes()

    r2 = execute_paper_day_from_data(models_dir, state_dir, ledger_dir, t1, bench, df_q, df_m5, set(syms))
    assert r2["status"] == "ALREADY_LOGGED"
    assert (ledger_dir / "equity.csv").read_bytes() == eq1
    assert (ledger_dir / "orders_latest.json").read_bytes() == ord1
    assert len(pl.read_csv(ledger_dir / "equity.csv")) == 1


def test_live_paper_holiday_noop(tmp_path: Path) -> None:
    models_dir, state_dir, ledger_dir, dates, syms = _bootstrap_synthetic_env(tmp_path)
    hol_dt = dates[-2]
    prev_dt = dates[-3]
    bench, df_q, df_m5 = _make_day_inputs(prev_dt, syms)  # SH000852 stuck at prev_dt -> holiday!

    r = execute_paper_day_from_data(models_dir, state_dir, ledger_dir, hol_dt, bench, df_q, df_m5, set(syms))
    assert r["status"] == "NON_TRADING_DAY"
    assert not (ledger_dir / "equity.csv").exists()


def test_live_paper_stale_feed_aborts_cleanly(tmp_path: Path) -> None:
    models_dir, state_dir, ledger_dir, dates, syms = _bootstrap_synthetic_env(tmp_path)
    t1 = dates[-3]
    bench, df_q, df_m5 = _make_day_inputs(t1, syms)

    with pytest.raises(StaleFeedError, match="Fresh quote coverage"):
        execute_paper_day_from_data(models_dir, state_dir, ledger_dir, t1, bench, df_q.head(10), df_m5, set(syms))
    assert not (ledger_dir / "equity.csv").exists()

    with pytest.raises(StaleFeedError, match="Fresh 5m bar coverage"):
        execute_paper_day_from_data(models_dir, state_dir, ledger_dir, t1, bench, df_q, df_m5.head(10), set(syms))
    assert not (ledger_dir / "equity.csv").exists()


def test_live_paper_matches_realism_parity_and_lot_invariants(tmp_path: Path) -> None:
    models_dir, state_dir, ledger_dir, dates, syms = _bootstrap_synthetic_env(tmp_path)
    t1, t2 = dates[-3], dates[-2]
    b1, q1, m1 = _make_day_inputs(t1, syms, seed=1)
    r1 = execute_paper_day_from_data(models_dir, state_dir, ledger_dir, t1, b1, q1, m1, set(syms))
    assert r1["status"] == "OK"

    b2, q2, m2 = _make_day_inputs(t2, syms, seed=2)
    r2 = execute_paper_day_from_data(models_dir, state_dir, ledger_dir, t2, b2, q2, m2, set(syms))
    assert r2["status"] == "OK"

    eq = pl.read_csv(ledger_dir / "equity.csv")
    assert len(eq) == 2
    assert int(eq["solver_fails"].sum()) == 0
    assert float(eq["min_cash"].min()) >= 0.0

    # Verify Tencent 5m parser produces all 10 finite intraday features on 48 valid bars
    bars = []
    for k in range(24):
        m_tot = 9 * 60 + 35 + k * 5
        bars.append([f"20261225{m_tot // 60:02d}{m_tot % 60:02d}", "10.00", f"{10.01 + 0.01 * (k % 3):.2f}", "10.05", "9.98", "1000.0", {}, "0.1"])
    for k in range(24):
        m_tot = 13 * 60 + 5 + k * 5
        bars.append([f"20261225{m_tot // 60:02d}{m_tot % 60:02d}", "10.02", f"{10.03 + 0.01 * (k % 4):.2f}", "10.08", "9.99", "1200.0", {}, "0.1"])
    parsed = compute_5m_features_from_tencent_bars("SH600004", date(2026, 12, 25), bars)
    assert parsed["n_5m_bars"] == 48
    for c in INTRADAY_RAW_FEATURES:
        assert parsed[c] is not None and np.isfinite(parsed[c])

    # Verify odd-lot full sell + 100-share buy floor directly
    pos0 = {
        "shares": {"SH600000": 135},
        "cash_rmb": 100_000.0,
        "nav_rmb": 100_000.0 + 135 * 10.0,
        "last_close_raw": {"SH600000": 10.0},
        "last_close_adj": {"SH600000": 10.0},
        "last_buy_date": {"SH600000": "2026-12-20"},
    }
    p_new, _, _, _, cash_w, _ = _execute_indie_lots(
        pos0, ["SH600000", "SH600001"],
        np.array([10.0, 20.0]), np.array([10.0, 20.0]), np.array([10.0, 20.0]),
        np.array([10.0, 20.0]), np.array([10.0, 20.0]), np.array([10.0, 20.0]),
        np.array([False, False]), np.array([False, False]), np.array([False, False]), np.array([False, False]),
        {"SH600001": 0.99}, date(2026, 12, 25),
        np.array([0.0005, 0.0005]), np.array([0.001, 0.001]), np.array([0.0, 0.0]), 0.0,
    )
    assert "SH600000" not in p_new["shares"]  # odd-lot 135 shares fully liquidated
    assert p_new["shares"]["SH600001"] % 100 == 0
    assert cash_w >= 0.0


def test_live_paper_kill_gate_alerts() -> None:
    # Immediate alert on solver failure & negative cash
    df_bad = pl.DataFrame({
        "cont10m_open_excess": [0.001] * 5,
        "cont10m_vwap_excess": [0.001] * 5,
        "indie3m_excess": [0.001] * 5,
        "cont10m_open_to1w": [0.04] * 5,
        "solver_fails": [0, 1, 0, 0, 0],
        "min_cash": [0.0, -0.01, 0.0, 0.0, 0.0],
    })
    m_bad = evaluate_live_kill_gates(df_bad)
    assert m_bad["status"] == "ALERT"
    assert any("Clarabel" in a for a in m_bad["alerts"])
    assert any("Self-financing" in a for a in m_bad["alerts"])

    # Post-60d alert on low IR, high TO, and excessive open-vs-VWAP drag
    df_65 = pl.DataFrame({
        "cont10m_open_excess": [0.0001] * 65,
        "cont10m_vwap_excess": [-0.0005] * 65,
        "indie3m_excess": [0.0001] * 65,
        "cont10m_open_to1w": [0.08] * 65,  # ~19.4x/yr > 14x
        "solver_fails": [0] * 65,
        "min_cash": [0.0] * 65,
    })
    m_65 = evaluate_live_kill_gates(df_65)
    assert m_65["status"] == "ALERT"
    assert any("TO" in a for a in m_65["alerts"])
    assert any("VWAP" in a for a in m_65["alerts"])
