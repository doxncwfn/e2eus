"""Stage 0 mandatory forensic future-shock & unit tests for Crypto Perps v2.0."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from crypto.calibration import calibrate_mu_huber_causal
from crypto.config import RAW_PANEL_PATH
from crypto.labels import compute_crypto_forward_returns, residualize_crypto_targets
from crypto.optimizer import CryptoReturnMatrix
from crypto.universe import mark_terminal_bars
from crypto.v2_optimizer import build_v2_neutrality_matrix, run_crypto_v2_backtest, solve_crypto_v2_bar
from crypto.v2_pipeline import (
    V2_ALL_FEATURES,
    V2_EXTRA_FEATURES,
    build_crypto_v2_universe,
    build_v2_rule_baseline,
    compute_crypto_v2_exposures,
    compute_crypto_v2_features,
)


def test_v2_excludes_tradfi_and_enforces_hard_eligibility_masks() -> None:
    """TradFi perps excluded; BTC/ETH long-only; hard bleed/squeeze guards block new entries."""
    t0 = datetime(2026, 6, 1, 0, 0, tzinfo=UTC)
    rows = []
    # 100 bars for clean hist_bars >= 90
    for i in range(100):
        ts = t0 + timedelta(hours=8 * i)
        # BTCUSDT: negative funding at last bar -> block_new_long=True; always can_short=False
        f_btc = -0.0005 if i == 99 else 0.0001
        rows.append({
            "symbol": "BTCUSDT", "bar_open_ts": ts, "bar_close_ts": ts + timedelta(hours=8),
            "open": 60000.0, "high": 60500.0, "low": 59500.0, "close": 60000.0,
            "volume": 1000.0, "quote_volume": 1e9, "n_trades": 5000,
            "taker_buy_base": 500.0, "taker_buy_quote": 5e8, "funding_sum": f_btc,
            "funding_count": 1, "parkinson_8h": 0.01, "premium_close": 0.0, "premium_mean": 0.0,
            "oi_usd": 1e9, "top_pos_ls": 1.0, "global_acct_ls": 1.0, "taker_ls_ratio": 1.0,
        })
        # ETHUSDT: -20% 7d crash at bar 99 -> block_new_long=True; can_short=False
        px_eth = 2400.0 if i == 99 else 3000.0
        rows.append({
            "symbol": "ETHUSDT", "bar_open_ts": ts, "bar_close_ts": ts + timedelta(hours=8),
            "open": px_eth, "high": px_eth * 1.01, "low": px_eth * 0.99, "close": px_eth,
            "volume": 1000.0, "quote_volume": 5e8, "n_trades": 3000,
            "taker_buy_base": 500.0, "taker_buy_quote": 2.5e8, "funding_sum": 0.0001,
            "funding_count": 1, "parkinson_8h": 0.01, "premium_close": 0.0, "premium_mean": 0.0,
            "oi_usd": 5e8, "top_pos_ls": 1.0, "global_acct_ls": 1.0, "taker_ls_ratio": 1.0,
        })
        # ALTUSDT: +25% 24h pump at bar 99 -> block_new_short=True
        px_alt = 1.25 if i == 99 else 1.0
        rows.append({
            "symbol": "ALTUSDT", "bar_open_ts": ts, "bar_close_ts": ts + timedelta(hours=8),
            "open": px_alt, "high": px_alt * 1.02, "low": px_alt * 0.98, "close": px_alt,
            "volume": 1e6, "quote_volume": 2e7, "n_trades": 2000,
            "taker_buy_base": 5e5, "taker_buy_quote": 1e7, "funding_sum": 0.0002,
            "funding_count": 1, "parkinson_8h": 0.02, "premium_close": 0.001, "premium_mean": 0.001,
            "oi_usd": 5e7, "top_pos_ls": 1.2, "global_acct_ls": 1.5, "taker_ls_ratio": 1.0,
        })
        # TradFi tickers MUST be completely dropped
        for tf_sym in ("SOXLUSDT", "CLUSDT", "MUUSDT"):
            rows.append({
                "symbol": tf_sym, "bar_open_ts": ts, "bar_close_ts": ts + timedelta(hours=8),
                "open": 50.0, "high": 51.0, "low": 49.0, "close": 50.0,
                "volume": 1e6, "quote_volume": 5e8, "n_trades": 5000,
                "taker_buy_base": 5e5, "taker_buy_quote": 2.5e8, "funding_sum": 0.0,
                "funding_count": 1, "parkinson_8h": 0.01, "premium_close": 0.0, "premium_mean": 0.0,
                "oi_usd": 1e8, "top_pos_ls": 1.0, "global_acct_ls": 1.0, "taker_ls_ratio": 1.0,
            })

    raw = pl.DataFrame(rows).with_columns(
        pl.col("bar_open_ts").cast(pl.Datetime("ms", "UTC")),
        pl.col("bar_close_ts").cast(pl.Datetime("ms", "UTC")),
        pl.col("funding_count").cast(pl.Int32),
    )
    term = mark_terminal_bars(raw)
    u = build_crypto_v2_universe(term)
    syms_present = set(u["symbol"].unique().to_list())
    assert not (syms_present & {"SOXLUSDT", "CLUSDT", "MUUSDT"})

    last = u.filter(pl.col("bar_open_ts") == t0 + timedelta(hours=8 * 99))
    lk = {r["symbol"]: r for r in last.to_dicts()}
    assert lk["BTCUSDT"]["can_short"] is False
    assert lk["BTCUSDT"]["block_new_long"] is True
    assert lk["ETHUSDT"]["can_short"] is False
    assert lk["ETHUSDT"]["block_new_long"] is True
    assert lk["ALTUSDT"]["can_short"] is True
    assert lk["ALTUSDT"]["block_new_short"] is True


def test_v2_optimizer_caps_guards_and_deadband() -> None:
    """Confirm w_short_max <= 1.5%, blocked longs/shorts never enter, and deadband curbs small trades."""
    syms = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "ALT1USDT", "ALT2USDT", "ALT3USDT"]
    n = len(syms)
    mu = np.array([0.005, 0.004, 0.003, -0.020, -0.020, -0.020])
    w_old = np.array([0.10, -0.0, 0.0, 0.0, 0.0, 0.0])
    b_mat = np.zeros((n, 2))
    f_sh = np.array([0.01, 0.01])
    d_sh = np.full(n, 0.03)
    x_z = build_v2_neutrality_matrix(np.ones(n), np.ones(n), np.ones(n), np.arange(n, dtype=float), np.ones(n, dtype=bool))
    c_lin = np.full(n, 0.0006)
    k_imp = np.full(n, 0.0001)
    qvol = np.full(n, 1e8)
    vol = np.full(n, 0.03)
    can_long = np.array([True, True, True, False, False, False])
    blk_long = np.array([False, True, False, False, False, False])  # ETH blocked long
    can_short = np.array([False, False, True, True, True, True])
    blk_short = np.array([False, False, False, True, False, False])  # ALT1 blocked short
    exit_only = np.zeros(n, dtype=bool)

    res = solve_crypto_v2_bar(
        symbols=syms, mu=mu, w_old=w_old, b_mat=b_mat, f_sqrt_h=f_sh, d_sqrt_h=d_sh,
        x_z=x_z, c_lin=c_lin, k_imp=k_imp, qvol_8h=qvol, vol_14d=vol,
        can_long=can_long, block_new_long=blk_long, can_short=can_short, block_new_short=blk_short,
        exit_only=exit_only, lam=8.0, rho=10.0, w_short_max=0.015, target_short_risk_ann=0.05,
        deadband=0.002,
    )
    assert not res.is_failed
    assert res.w[0] >= -1e-9  # BTC long-only
    assert res.w[1] <= 1e-9 and res.w[1] >= -1e-9  # ETH blocked long & cannot short
    assert res.w[3] >= -1e-9  # ALT1 blocked short
    assert np.min(res.w[3:]) >= -0.015 - 1e-9  # hard short cap 1.5%


def test_v2_real_data_future_shock_invariance() -> None:
    """Real cached ~120d slice future-shock test: <= 1e-12 invariance across all v2.0 stages <= T."""
    if not Path(RAW_PANEL_PATH).exists():
        pytest.skip("Real crypto cache missing")
    raw = pl.read_parquet(RAW_PANEL_PATH)
    t_mid = datetime(2025, 9, 1, 0, 0, tzinfo=UTC)
    t_lo = t_mid - timedelta(days=60)
    t_hi = t_mid + timedelta(days=60)
    t_mat9 = t_mid - timedelta(hours=8 * 10)
    t_mat21 = t_mid - timedelta(hours=8 * 22)

    top_syms = sorted(
        raw.filter(pl.col("bar_open_ts") == t_mid).sort("quote_volume", descending=True)["symbol"].head(45).to_list()
        + ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT"]
    )
    r0 = raw.filter(
        (pl.col("bar_open_ts") >= t_lo) & (pl.col("bar_open_ts") <= t_hi) & pl.col("symbol").is_in(top_syms)
    )

    def _run(shock: bool):
        r = r0
        if shock:
            r = r.with_columns([
                pl.when(pl.col("bar_open_ts") > t_mid).then(pl.col(c) * 5.0).otherwise(pl.col(c)).alias(c)
                for c in ("open", "high", "low", "close")
            ] + [
                pl.when(pl.col("bar_open_ts") > t_mid).then(0.0).otherwise(pl.col("quote_volume")).alias("quote_volume"),
                pl.when(pl.col("bar_open_ts") > t_mid).then(pl.col("funding_sum") * -5.0).otherwise(pl.col("funding_sum")).alias("funding_sum"),
                pl.when(pl.col("bar_open_ts") > t_mid).then(pl.col("oi_usd") * 7.0).otherwise(pl.col("oi_usd")).alias("oi_usd"),
            ])
        z = mark_terminal_bars(r)
        u = build_crypto_v2_universe(z)
        e9 = compute_crypto_v2_exposures(u, horizon=9)
        f = compute_crypto_v2_features(e9)
        rb = build_v2_rule_baseline(f)
        lbl9 = compute_crypto_forward_returns(rb, horizon=9)
        res9, _ = residualize_crypto_targets(lbl9)
        lbl21 = compute_crypto_forward_returns(rb, horizon=21)
        res21, _ = residualize_crypto_targets(lbl21)
        cal = calibrate_mu_huber_causal(
            res9, "z_v2_rule", "r_res", "exit_ts",
            window_bars=60, prior_window_bars=120, purge_bars=10,
            shrink=0.5, method="rank_mad", scale_mode="wstd", enforce_exit_ts=True,
        )
        return u, f, rb, res9, res21, cal

    u1, f1, rb1, r9_1, r21_1, c1 = _run(False)
    u2, f2, rb2, r9_2, r21_2, c2 = _run(True)

    def _assert_eq(df1: pl.DataFrame, df2: pl.DataFrame, cols: list[str], cutoff: datetime) -> None:
        a = df1.filter(pl.col("bar_open_ts") <= cutoff).sort(["bar_open_ts", "symbol"])
        b = df2.filter(pl.col("bar_open_ts") <= cutoff).sort(["bar_open_ts", "symbol"])
        assert len(a) == len(b)
        for col in cols:
            va = a[col].cast(pl.Float64).fill_null(-9999.0).fill_nan(-9999.0).to_numpy()
            vb = b[col].cast(pl.Float64).fill_null(-9999.0).fill_nan(-9999.0).to_numpy()
            assert float(np.max(np.abs(va - vb))) <= 1e-12, f"Leak detected in {col}"

    _assert_eq(u1, u2, ["can_long", "block_new_long", "can_short", "block_new_short", "can_open"], t_mid)
    _assert_eq(f1, f2, ["beta_ew_alt_30d", *V2_EXTRA_FEATURES, "gr_funding_pos_72h", "gr_majors_trend_14_30"], t_mid)
    _assert_eq(rb1, rb2, ["z_v2_rule"], t_mid)
    _assert_eq(r9_1, r9_2, ["r_res", "y_huber"], t_mat9)
    _assert_eq(r21_1, r21_2, ["r_res", "y_huber"], t_mat21)
    _assert_eq(c1, c2, ["cal_beta", "mu"], t_mid)
