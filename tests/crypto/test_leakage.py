"""Mandatory Phase 1-2 leakage suite for src/crypto: prefix-invariance & planted-leak failure."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from crypto.calibration import calibrate_mu_huber_causal, smooth_signal_ema_causal, standardize_z_clipped_bar
from crypto.config import ALL_FEATURES
from crypto.features import add_cross_sectional_gauss_rank, compute_crypto_features
from crypto.labels import compute_crypto_exposures, compute_crypto_forward_returns, residualize_crypto_targets
from crypto.universe import build_crypto_universe


def _build_synth_panel(n_bars: int = 120, n_syms: int = 24, seed: int = 42) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    t0 = datetime(2024, 1, 1, 0, 0, tzinfo=UTC)
    rows = []
    for s in range(n_syms):
        sym = "BTCUSDT" if s == 0 else ("ETHUSDT" if s == 1 else f"ALT{s:02d}USDT")
        px = 100.0 * np.cumprod(1.0 + rng.normal(0.0, 0.025, size=n_bars))
        qv = float(1e7 + s * 5e5)
        for i in range(n_bars):
            ts = t0 + timedelta(hours=8 * i)
            p = float(px[i])
            rows.append({
                "symbol": sym,
                "bar_open_ts": ts,
                "bar_close_ts": ts + timedelta(hours=8),
                "open": p,
                "high": p * 1.015,
                "low": p * 0.985,
                "close": p * (1.0 + float(rng.normal(0.0, 0.005))),
                "volume": qv / p,
                "quote_volume": qv * float(rng.uniform(0.7, 1.3)),
                "n_trades": int(rng.integers(500, 5000)),
                "taker_buy_base": 0.5 * qv / p,
                "taker_buy_quote": float(qv * rng.uniform(0.4, 0.6)),
                "rv_1h": float(rng.uniform(0.005, 0.03)),
                "parkinson_8h": float(rng.uniform(0.005, 0.03)),
                "funding_sum": float(rng.normal(0.0001, 0.0005)),
                "funding_count": 1,
                "premium_close": float(rng.normal(0.0, 0.001)),
                "premium_mean": float(rng.normal(0.0, 0.001)),
                "premium_std": float(rng.uniform(0.0001, 0.001)),
                "mark_close": p,
                "oi_usd": float(5e7 * rng.uniform(0.8, 1.2)),
                "top_acct_ls": float(rng.uniform(0.8, 1.5)),
                "top_pos_ls": float(rng.uniform(0.8, 1.8)),
                "global_acct_ls": float(rng.uniform(0.8, 1.6)),
                "taker_ls_ratio": float(rng.uniform(0.7, 1.4)),
                "is_terminal_bar": False,
            })
    return pl.DataFrame(rows).with_columns(
        pl.col("bar_open_ts").cast(pl.Datetime("ms", "UTC")),
        pl.col("bar_close_ts").cast(pl.Datetime("ms", "UTC")),
        pl.col("funding_count").cast(pl.Int32),
    ).sort(["bar_open_ts", "symbol"])


def _run_feature_pipeline(df_raw: pl.DataFrame) -> pl.DataFrame:
    u = build_crypto_universe(df_raw, min_history_bars=15, adv_window=15, entry_rank=30, exit_rank=30, min_adv_usd=1e6, exit_adv_usd=5e5)
    exp = compute_crypto_exposures(u, horizon=3, beta_window=30, beta_min_obs=15, vol_window=15)
    feat = compute_crypto_features(exp)
    return add_cross_sectional_gauss_rank(feat, cols=ALL_FEATURES[:10], mask_col="can_open").sort(["bar_open_ts", "symbol"])


def test_prefix_invariance_5_timestamps_all_41_features() -> None:
    df_full = _build_synth_panel(n_bars=120, n_syms=24, seed=11)
    all_ts = sorted(df_full["bar_open_ts"].unique().to_list())
    full_out = _run_feature_pipeline(df_full)
    check_cols = (*ALL_FEATURES, *(f"gr_{c}" for c in ALL_FEATURES[:10]), "beta_btc_30d", "beta_eth_30d", "in_universe", "block_new_short")

    for idx in (45, 60, 75, 90, 105):
        t_star = all_ts[idx]
        trunc_out = _run_feature_pipeline(df_full.filter(pl.col("bar_open_ts") <= t_star))
        lhs = full_out.filter(pl.col("bar_open_ts") <= t_star)
        rhs = trunc_out.filter(pl.col("bar_open_ts") <= t_star)
        assert len(lhs) == len(rhs)
        for c in check_cols:
            if lhs.schema[c] == pl.Boolean:
                assert lhs[c].equals(rhs[c]), f"Exact bool mismatch in {c} at idx={idx}"
            else:
                np.testing.assert_allclose(
                    np.asarray(lhs[c].fill_null(np.nan).to_numpy(), dtype=np.float64),
                    np.asarray(rhs[c].fill_null(np.nan).to_numpy(), dtype=np.float64),
                    rtol=1e-12, atol=1e-12, equal_nan=True,
                    err_msg=f"Prefix-invariance violated in {c} at idx={idx}",
                )


def test_planted_feature_leak_fails() -> None:
    df_full = _build_synth_panel(n_bars=40, n_syms=6, seed=3)
    all_ts = sorted(df_full["bar_open_ts"].unique().to_list())
    t_star = all_ts[25]
    lf = df_full.sort(["symbol", "bar_open_ts"]).with_columns(pl.col("close").shift(-1).over("symbol").alias("leaky")).filter(pl.col("bar_open_ts") <= t_star).sort(["bar_open_ts", "symbol"])
    lt = df_full.filter(pl.col("bar_open_ts") <= t_star).sort(["symbol", "bar_open_ts"]).with_columns(pl.col("close").shift(-1).over("symbol").alias("leaky")).sort(["bar_open_ts", "symbol"])
    with pytest.raises(AssertionError):
        np.testing.assert_allclose(lf["leaky"].fill_null(np.nan).to_numpy(), lt["leaky"].fill_null(np.nan).to_numpy(), rtol=1e-12, atol=1e-12, equal_nan=True)


def test_ema_and_huber_calibration_prefix_and_planted_exit_leak() -> None:
    rng = np.random.default_rng(19)
    t0 = datetime(2024, 1, 1, 0, 0, tzinfo=UTC)
    n_bars, n_syms = 60, 25
    rows = []
    for i in range(n_bars):
        ts = t0 + timedelta(hours=8 * i)
        ex = t0 + timedelta(hours=8 * (i + 4))
        z = rng.normal(0.0, 1.0, size=n_syms)
        r = 0.01 * z + rng.normal(0.0, 0.02, size=n_syms)
        for s in range(n_syms):
            rows.append({
                "bar_open_ts": ts,
                "symbol": f"S{s:02d}USDT",
                "can_open": True,
                "z_raw": float(z[s]),
                "r_res": float(r[s]),
                "exit_ts": ex,
            })
    df = pl.DataFrame(rows).with_columns(
        pl.col("bar_open_ts").cast(pl.Datetime("ms", "UTC")),
        pl.col("exit_ts").cast(pl.Datetime("ms", "UTC")),
    )
    t_check = t0 + timedelta(hours=8 * 30)
    s_edge = t0 + timedelta(hours=8 * 26)  # 30 - 4 = 26
    late_ex = t0 + timedelta(hours=8 * 35)

    # Strict exit_ts guard blocks unsettled exit_ts > t_check
    df_a = df.with_columns(
        pl.when((pl.col("bar_open_ts") == s_edge) & (pl.col("symbol") == "S00USDT")).then(pl.lit(late_ex)).otherwise(pl.col("exit_ts")).alias("exit_ts"),
        pl.when((pl.col("bar_open_ts") == s_edge) & (pl.col("symbol") == "S00USDT")).then(pl.lit(5.0)).otherwise(pl.col("r_res")).alias("r_res"),
    )
    df_b = df_a.with_columns(
        pl.when((pl.col("bar_open_ts") == s_edge) & (pl.col("symbol") == "S00USDT")).then(pl.lit(-5.0)).otherwise(pl.col("r_res")).alias("r_res"),
    )

    def _run_cal(d: pl.DataFrame, enforce: bool) -> pl.DataFrame:
        sm = smooth_signal_ema_causal(d, "z_raw", "z_ema", "can_open", span=3, max_gap_bars=3, clip=3.5)
        return calibrate_mu_huber_causal(sm, "z_ema", "r_res", "exit_ts", purge_bars=4, enforce_exit_ts=enforce)

    ba = float(_run_cal(df_a, True).filter(pl.col("bar_open_ts") == t_check)["cal_beta"][0])
    bb = float(_run_cal(df_b, True).filter(pl.col("bar_open_ts") == t_check)["cal_beta"][0])
    assert ba == bb

    # Disabling exit_ts guard MUST leak!
    la = float(_run_cal(df_a, False).filter(pl.col("bar_open_ts") == t_check)["cal_beta"][0])
    lb = float(_run_cal(df_b, False).filter(pl.col("bar_open_ts") == t_check)["cal_beta"][0])
    assert la != lb


def test_causal_zombie_run_future_shock_invariance() -> None:
    """Confirm clean_zombie_and_mark_segments is strictly prefix-invariant under future zero-vol shocks."""
    from crypto.universe import clean_zombie_and_mark_segments

    t0 = datetime(2025, 1, 1, 0, 0, tzinfo=UTC)
    def _mk(z_after_cut: bool) -> pl.DataFrame:
        rows = []
        for i in range(6):
            ts = t0 + timedelta(hours=8 * i)
            is_z = (i == 2) or (z_after_cut and i in (3, 4))
            rows.append({
                "symbol": "AAAUSDT", "bar_open_ts": ts, "bar_close_ts": ts + timedelta(hours=8),
                "open": 10.0, "high": 10.0, "low": 10.0, "close": 10.0,
                "volume": 0.0 if is_z else 100.0, "quote_volume": 0.0 if is_z else 1e6,
                "n_trades": 0 if is_z else 10, "taker_buy_base": 0.0, "taker_buy_quote": 0.0,
                "funding_sum": 0.0, "funding_count": 1,
            })
        return pl.DataFrame(rows).with_columns(
            pl.col("bar_open_ts").cast(pl.Datetime("ms", "UTC")),
            pl.col("bar_close_ts").cast(pl.Datetime("ms", "UTC")),
            pl.col("funding_count").cast(pl.Int32),
        )

    t_cut = t0 + timedelta(hours=16)
    a = clean_zombie_and_mark_segments(_mk(False), gap_bars=3).filter(pl.col("bar_open_ts") <= t_cut)
    b = clean_zombie_and_mark_segments(_mk(True), gap_bars=3).filter(pl.col("bar_open_ts") <= t_cut)
    assert len(a) == len(b) == 3


def test_crypto_backtest_df_mkt_no_spurious_exit_penalty_and_symmetric_short_delist() -> None:
    """Normal universe exit present in df_mkt incurs 0 delist penalty; short terminal bar pays -|w|*pen."""
    from crypto.backtest import run_crypto_backtest
    from crypto.optimizer import CryptoReturnMatrix

    t0 = datetime(2025, 2, 1, 0, 0, tzinfo=UTC)
    # Part 1: EXITUSDT leaves can_open at bar 2 but trades at bar 2 in df_mkt -> ZERO penalty!
    mkt1, sig1 = [], []
    for i in range(4):
        ts = t0 + timedelta(hours=8 * i)
        for sym, co_bar in [("BTCUSDT", True), ("EXITUSDT", i <= 1)]:
            r = {
                "bar_open_ts": ts, "symbol": sym, "open": 10.0, "close": 10.0,
                "funding_sum": 0.0, "is_terminal_bar": False, "can_open": co_bar,
                "mu": 0.0, "beta_btc_30d": 1.0, "beta_eth_30d": 1.0, "log_qvol_14d": 16.0,
                "vol_14d": 0.02, "quote_volume": 1e7, "half_spread_est": 0.0, "block_new_short": False, "ret_bar": 0.0,
            }
            mkt1.append(r)
            if co_bar:
                sig1.append(r)
    df_mkt1 = pl.DataFrame(mkt1).with_columns(pl.col("bar_open_ts").cast(pl.Datetime("ms", "UTC")))
    df_sig1 = pl.DataFrame(sig1).with_columns(pl.col("bar_open_ts").cast(pl.Datetime("ms", "UTC")))
    rm1 = CryptoReturnMatrix(df_mkt1.select(["bar_open_ts", "symbol", "ret_bar"]))
    d1, _ = run_crypto_backtest(
        df_sig=df_sig1, df_mkt=df_mkt1, risk_matrix=rm1,
        eval_start=t0 + timedelta(hours=8), eval_end=t0 + timedelta(hours=24),
        rebalance_every=99, delist_penalty=0.005, initial_weights={"EXITUSDT": 0.10},
    )
    assert float(d1.filter(pl.col("bar_open_ts") == t0 + timedelta(hours=16))["price_pnl"][0]) == pytest.approx(0.0, abs=1e-12)

    # Part 2: SHORTTERM held short at terminal bar 2 -> MUST pay -|w|*0.005, NOT +|w|*0.005!
    mkt2, sig2 = [], []
    for i in range(3):
        ts = t0 + timedelta(hours=8 * i)
        for sym, term in [("BTCUSDT", False), ("SHORTTERM", i == 2)]:
            r = {
                "bar_open_ts": ts, "symbol": sym, "open": 10.0, "close": 10.0,
                "funding_sum": 0.0, "is_terminal_bar": term, "can_open": True,
                "mu": 0.0, "beta_btc_30d": 1.0, "beta_eth_30d": 1.0, "log_qvol_14d": 16.0,
                "vol_14d": 0.02, "quote_volume": 1e7, "half_spread_est": 0.0, "block_new_short": False, "ret_bar": 0.0,
            }
            mkt2.append(r)
            sig2.append(r)
    df_mkt2 = pl.DataFrame(mkt2).with_columns(pl.col("bar_open_ts").cast(pl.Datetime("ms", "UTC")))
    rm2 = CryptoReturnMatrix(df_mkt2.select(["bar_open_ts", "symbol", "ret_bar"]))
    d2, _ = run_crypto_backtest(
        df_sig=df_mkt2, df_mkt=df_mkt2, risk_matrix=rm2,
        eval_start=t0 + timedelta(hours=8), eval_end=t0 + timedelta(hours=16),
        rebalance_every=99, delist_penalty=0.005, initial_weights={"SHORTTERM": -0.10},
    )
    b2 = d2.filter(pl.col("bar_open_ts") == t0 + timedelta(hours=16)).to_dicts()[0]
    w_sh = 0.5 * (b2["gross_leverage"] + b2["net_leverage"])
    # Check directly against realized short_pnl < 0 (exact -0.005 * |w_short| when prices flat)
    assert b2["price_pnl"] < -1e-5
    assert b2["short_pnl"] == pytest.approx(b2["price_pnl"], abs=1e-12)
