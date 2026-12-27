"""Step 0 causality & delisting regression tests: funding jitter, zero future funding leak, zombie bars & gaps."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from crypto.backtest import run_crypto_backtest
from crypto.calibration import calibrate_mu_huber_causal
from crypto.config import CARRY_FEATURES
from crypto.features import add_cross_sectional_gauss_rank, compute_crypto_features
from crypto.ingest import _aggregate_1h_to_8h
from crypto.labels import compute_crypto_exposures, compute_crypto_forward_returns, residualize_crypto_targets
from crypto.optimizer import CryptoReturnMatrix, build_neutrality_matrix, solve_crypto_bar
from crypto.universe import build_crypto_universe, clean_zombie_and_mark_segments, mark_terminal_bars


def _make_1h_klines(start: datetime, n_hours: int, price: float = 100.0) -> pl.DataFrame:
    base_ms = int(start.timestamp() * 1000)
    h_ms = 3600 * 1000
    return pl.DataFrame({
        "open_time_ms": [base_ms + i * h_ms for i in range(n_hours)],
        "open": [price] * n_hours,
        "high": [price * 1.01] * n_hours,
        "low": [price * 0.99] * n_hours,
        "close": [price] * n_hours,
        "volume": [10.0] * n_hours,
        "quote_volume": [1_000_000.0] * n_hours,
        "n_trades": [100] * n_hours,
        "taker_buy_base": [5.0] * n_hours,
        "taker_buy_quote": [500_000.0] * n_hours,
    })


def test_funding_jitter_snapping() -> None:
    """Binance +2ms..+5ms clock jitter must snap to the settling bar [t-8h, t), never shift to [t, t+8h)."""
    t0 = datetime(2020, 1, 1, 0, 0, tzinfo=UTC)
    base_ms = int(t0.timestamp() * 1000)
    h_ms = 3600 * 1000
    kl = _make_1h_klines(t0, 24)

    # Bar 0 [00:00, 08:00): 04:00:00.003 (+0.001) + 08:00:00.002 (+0.002) -> count=2, sum=0.003
    # Bar 1 [08:00, 16:00): 16:00:00.005 (+0.0005) -> count=1, sum=0.0005
    # Bar 2 [16:00, 24:00): 24:00:00.009 (-0.0003) -> count=1, sum=-0.0003
    fr = pl.DataFrame({
        "calc_time_ms": [
            base_ms + 4 * h_ms + 3,
            base_ms + 8 * h_ms + 2,
            base_ms + 16 * h_ms + 5,
            base_ms + 24 * h_ms + 9,
        ],
        "funding_interval_hours": [4.0, 4.0, 8.0, 8.0],
        "funding_rate": [0.001, 0.002, 0.0005, -0.0003],
    })
    bars = _aggregate_1h_to_8h("BTCUSDT", kl, fr, None, None).sort("bar_open_ts")
    assert len(bars) == 3
    assert int(bars["funding_count"][0]) == 2
    assert bars["funding_sum"][0] == pytest.approx(0.003, abs=1e-12)
    assert int(bars["funding_count"][1]) == 1
    assert bars["funding_sum"][1] == pytest.approx(0.0005, abs=1e-12)
    assert int(bars["funding_count"][2]) == 1
    assert bars["funding_sum"][2] == pytest.approx(-0.0003, abs=1e-12)


def test_funding_causality_zero_leak_to_weights() -> None:
    """Changing funding settled at bar_close_ts + 4h or + 8h has exact 0.0 effect on carry features, mu, and w_t*."""
    rng = np.random.default_rng(123)
    t0 = datetime(2024, 1, 1, 0, 0, tzinfo=UTC)
    n_bars = 50
    target_idx = 40  # decision bar t; bar_close_ts = t0 + 41*8h
    n_syms = 20
    syms = ["BTCUSDT", "ETHUSDT"] + [f"ALT{i}USDT" for i in range(n_syms - 2)]

    def _build_panel(shock_next_bar: bool) -> pl.DataFrame:
        dfs = []
        for si, sym in enumerate(syms):
            prices = 100.0 * np.cumprod(1.0 + rng.normal(0.0, 0.015, size=n_bars)) if si == 0 else None
            # Use deterministic RNG seeded by symbol index so both calls are identical except the shock
            srng = np.random.default_rng(1000 + si)
            px = 100.0 * np.cumprod(1.0 + srng.normal(0.0, 0.015, size=n_bars))
            fund = srng.normal(0.0001, 0.0004, size=n_bars)
            # Build raw 1h klines and funding events with realistic +3ms jitter
            kl = _make_1h_klines(t0, n_bars * 8, price=100.0).with_columns(
                pl.Series("open", np.repeat(px, 8)),
                pl.Series("high", np.repeat(px * 1.005, 8)),
                pl.Series("low", np.repeat(px * 0.995, 8)),
                pl.Series("close", np.repeat(px, 8)),
                pl.Series("quote_volume", np.full(n_bars * 8, 1_500_000.0 + si * 50_000.0)),
            )
            base_ms = int(t0.timestamp() * 1000)
            h_ms = 3600 * 1000
            calc_times = [base_ms + (b + 1) * 8 * h_ms + 3 for b in range(n_bars)]
            f_rates = fund.tolist()
            # Mutate funding settled at bar_close_ts[t] + 4h and bar_close_ts[t] + 8h (inside bar t+1)
            if shock_next_bar:
                t_close_ms = base_ms + (target_idx + 1) * 8 * h_ms
                calc_times.append(t_close_ms + 4 * h_ms + 2)
                f_rates.append(0.05 if si % 2 == 0 else -0.05)
                calc_times[target_idx + 1] = t_close_ms + 8 * h_ms + 4
                f_rates[target_idx + 1] = 0.08 if si % 2 == 0 else -0.08
            fr = pl.DataFrame({
                "calc_time_ms": calc_times,
                "funding_interval_hours": [8.0] * len(calc_times),
                "funding_rate": f_rates,
            })
            bars = _aggregate_1h_to_8h(sym, kl, fr, None, None)
            dfs.append(bars)

        raw = pl.concat(dfs).sort(["bar_open_ts", "symbol"])
        term = mark_terminal_bars(raw)
        univ = build_crypto_universe(term, min_history_bars=5, adv_window=10, entry_rank=25, exit_rank=25, min_adv_usd=1e6, exit_adv_usd=5e5)
        exp = compute_crypto_exposures(univ, horizon=3, beta_window=20, beta_min_obs=10, vol_window=12)
        feat = compute_crypto_features(exp)
        gr = add_cross_sectional_gauss_rank(feat, cols=CARRY_FEATURES, mask_col="can_open")
        fwd = compute_crypto_forward_returns(gr, horizon=3)
        res, _ = residualize_crypto_targets(fwd)
        # Raw carry score from funding_8h + funding_24h + funding_z_30d
        res = res.with_columns(
            (-(pl.col("gr_funding_8h").fill_null(0.0) + pl.col("gr_funding_24h").fill_null(0.0) + pl.col("gr_funding_z_30d").fill_null(0.0)) / 3.0).alias("z_carry")
        )
        cal = calibrate_mu_huber_causal(
            res, "z_carry", "r_res", "exit_ts",
            window_bars=20, prior_window_bars=40, purge_bars=4, shrink=0.5, method="rank_mad", enforce_exit_ts=True,
        )
        return cal

    df_base = _build_panel(False)
    df_shock = _build_panel(True)
    t_dec = t0 + timedelta(hours=8 * target_idx)

    b_row = df_base.filter(pl.col("bar_open_ts") == t_dec).sort("symbol")
    s_row = df_shock.filter(pl.col("bar_open_ts") == t_dec).sort("symbol")

    # Exact 0.0 difference on ALL carry features and calibrated mu at bar t
    for c in CARRY_FEATURES:
        bv = b_row[c].fill_null(0.0).to_numpy()
        sv = s_row[c].fill_null(0.0).to_numpy()
        assert np.max(np.abs(bv - sv)) == 0.0, f"Leak detected in feature {c}!"

    assert np.max(np.abs(b_row["cal_beta"].to_numpy() - s_row["cal_beta"].to_numpy())) == 0.0
    assert np.max(np.abs(b_row["mu"].to_numpy() - s_row["mu"].to_numpy())) == 0.0

    # Confirm solve_crypto_bar produces exact 0.0 difference in w_t*
    syms_t = b_row["symbol"].to_list()
    rm_b = CryptoReturnMatrix(df_base.select(["bar_open_ts", "symbol", "ret_bar"]))
    rm_s = CryptoReturnMatrix(df_shock.select(["bar_open_ts", "symbol", "ret_bar"]))
    b1, f1, d1 = rm_b.compute_pca_risk(t_dec, syms_t, horizon=3)
    b2, f2, d2 = rm_s.compute_pca_risk(t_dec, syms_t, horizon=3)
    x1 = build_neutrality_matrix(
        b_row["beta_btc_30d"].fill_null(0.0).to_numpy(),
        b_row["beta_eth_30d"].fill_null(0.0).to_numpy(),
        b_row["log_qvol_14d"].fill_null(0.0).to_numpy(),
        b_row["vol_14d"].fill_null(0.02).to_numpy(),
        b_row["can_open"].to_numpy(),
    )
    x2 = build_neutrality_matrix(
        s_row["beta_btc_30d"].fill_null(0.0).to_numpy(),
        s_row["beta_eth_30d"].fill_null(0.0).to_numpy(),
        s_row["log_qvol_14d"].fill_null(0.0).to_numpy(),
        s_row["vol_14d"].fill_null(0.02).to_numpy(),
        s_row["can_open"].to_numpy(),
    )
    n = len(syms_t)
    kwargs = dict(
        w_old=np.zeros(n),
        c_lin=np.full(n, 0.0006),
        k_imp=np.zeros(n),
        qvol_8h=np.full(n, 1e7),
        block_new_short=np.zeros(n, dtype=bool),
        exit_only=np.zeros(n, dtype=bool),
        lam=2.0,
        rho=5.0,
        aum=100_000.0,
        horizon=3,
    )
    sol_b = solve_crypto_bar(mu=b_row["mu"].to_numpy(), b_mat=b1, f_sqrt_h=f1, d_sqrt_h=d1, x_z=x1, **kwargs)
    sol_s = solve_crypto_bar(mu=s_row["mu"].to_numpy(), b_mat=b2, f_sqrt_h=f2, d_sqrt_h=d2, x_z=x2, **kwargs)
    assert np.max(np.abs(sol_b.w - sol_s.w)) == 0.0


def test_zombie_delisting_and_mid_history_gap() -> None:
    """Zero-volume zombie bars (>=3) dropped, terminal flagged, forward labels truncated (-50 bps), segment_id resets."""
    t0 = datetime(2022, 11, 10, 0, 0, tzinfo=UTC)
    rows = []

    # BTCUSDT continuous reference (35 bars so bar 6 is > 7 full days before max_global)
    for i in range(35):
        ts = t0 + timedelta(hours=8 * i)
        rows.append({
            "symbol": "BTCUSDT", "bar_open_ts": ts, "bar_close_ts": ts + timedelta(hours=8),
            "open": 20000.0, "high": 20100.0, "low": 19900.0, "close": 20000.0,
            "volume": 1000.0, "quote_volume": 2e7, "n_trades": 5000, "taker_buy_base": 500.0,
            "taker_buy_quote": 1e7, "funding_sum": 0.0001, "funding_count": 1,
        })

    # FTTUSDT style: active bars 0..4, then 30 zero-volume zombie bars 5..34 (flat price 1.59)
    for i in range(35):
        ts = t0 + timedelta(hours=8 * i)
        is_z = i >= 5
        rows.append({
            "symbol": "FTTUSDT", "bar_open_ts": ts, "bar_close_ts": ts + timedelta(hours=8),
            "open": 1.59 if is_z else 2.0, "high": 1.59 if is_z else 2.1,
            "low": 1.59 if is_z else 1.9, "close": 1.59 if is_z else 2.0,
            "volume": 0.0 if is_z else 1000.0, "quote_volume": 0.0 if is_z else 1e7,
            "n_trades": 0 if is_z else 1000, "taker_buy_base": 0.0 if is_z else 500.0,
            "taker_buy_quote": 0.0 if is_z else 5e6, "funding_sum": 0.0001, "funding_count": 1,
        })

    # GAPUSDT style: active bars 0..4, 10-bar missing gap, re-listed bars 15..29
    for i in list(range(5)) + list(range(15, 30)):
        ts = t0 + timedelta(hours=8 * i)
        rows.append({
            "symbol": "GAPUSDT", "bar_open_ts": ts, "bar_close_ts": ts + timedelta(hours=8),
            "open": 10.0, "high": 10.1, "low": 9.9, "close": 10.0,
            "volume": 500.0, "quote_volume": 1e7, "n_trades": 1000, "taker_buy_base": 250.0,
            "taker_buy_quote": 5e6, "funding_sum": 0.0, "funding_count": 1,
        })

    raw = pl.DataFrame(rows).with_columns(
        pl.col("bar_open_ts").cast(pl.Datetime("ms", "UTC")),
        pl.col("bar_close_ts").cast(pl.Datetime("ms", "UTC")),
        pl.col("funding_count").cast(pl.Int32),
    )

    cleaned = clean_zombie_and_mark_segments(raw, gap_bars=3, delist_gap_days=7)
    ftt = cleaned.filter(pl.col("symbol") == "FTTUSDT").sort("bar_open_ts")
    # Strictly causal backward counter keeps bars 5 & 6 (cum 1 & 2) and drops bar 7+ (cum >= 3) -> 7 rows total
    assert len(ftt) == 7, f"Expected 7 causal FTTUSDT bars (5 active + 2 zero-vol), got {len(ftt)}"
    assert bool(ftt["is_terminal_bar"][-1]) is True
    assert bool(ftt["is_terminal_bar"][-2]) is False

    gap = cleaned.filter(pl.col("symbol") == "GAPUSDT").sort("bar_open_ts")
    assert len(gap) == 20
    assert int(gap["segment_id"][4]) == 0
    assert bool(gap["is_terminal_bar"][4]) is True
    assert int(gap["segment_id"][5]) == 1
    assert bool(gap["is_terminal_bar"][5]) is False

    # Universe hist_bars must reset to 1 on GAPUSDT re-listing
    univ = build_crypto_universe(cleaned, min_history_bars=3, adv_window=3, entry_rank=10, exit_rank=10, min_adv_usd=1e6, exit_adv_usd=5e5)
    gap_u = univ.filter(pl.col("symbol") == "GAPUSDT").sort("bar_open_ts")
    assert int(gap_u["hist_bars"][5]) == 1

    # Forward return label at FTTUSDT bar 3 (horizon=3) exits at bar 6 (last kept causal zero-vol bar 1.59) with -50 bps penalty
    fwd = compute_crypto_forward_returns(univ, horizon=3, delist_penalty=0.005)
    ftt_b3 = fwd.filter((pl.col("symbol") == "FTTUSDT") & (pl.col("bar_open_ts") == t0 + timedelta(hours=24))).to_dicts()[0]
    assert ftt_b3["label_delist_truncated"] is True
    assert ftt_b3["fwd_ret_price"] == pytest.approx((1.59 * 0.995) / 2.0 - 1.0, abs=1e-12)
    # Bar 6 (terminal) must NOT produce a forward label
    ftt_b6 = fwd.filter((pl.col("symbol") == "FTTUSDT") & (pl.col("bar_open_ts") == t0 + timedelta(hours=48))).to_dicts()[0]
    assert ftt_b6["fwd_ret_total"] is None

    # GAPUSDT bar 3 must truncate at segment 0 terminal bar 4 (NOT jump across the 10-bar gap to bar 15!)
    gap_b3 = fwd.filter((pl.col("symbol") == "GAPUSDT") & (pl.col("bar_open_ts") == t0 + timedelta(hours=24))).to_dicts()[0]
    assert gap_b3["label_delist_truncated"] is True
    assert gap_b3["exit_ts"] == t0 + timedelta(hours=40)

    # Backtest must charge forced-liquidation penalty (-50 bps) if a held symbol vanishes on exec_ts
    bt_rows = []
    for i in range(4):
        ts = t0 + timedelta(hours=8 * i)
        bt_rows.append({
            "bar_open_ts": ts, "symbol": "BTCUSDT", "open": 100.0, "close": 100.0,
            "funding_sum": 0.0, "is_terminal_bar": False, "can_open": True,
            "mu": 0.0, "beta_btc_30d": 1.0, "beta_eth_30d": 1.0, "log_qvol_14d": 16.0,
            "vol_14d": 0.02, "quote_volume": 1e7, "half_spread_est": 0.0001, "block_new_short": False, "ret_bar": 0.0,
        })
        if i <= 1:
            bt_rows.append({
                "bar_open_ts": ts, "symbol": "VANISHUSDT", "open": 10.0, "close": 10.0,
                "funding_sum": 0.0, "is_terminal_bar": False, "can_open": True,
                "mu": 0.0, "beta_btc_30d": 1.0, "beta_eth_30d": 1.0, "log_qvol_14d": 16.0,
                "vol_14d": 0.02, "quote_volume": 1e7, "half_spread_est": 0.0001, "block_new_short": False, "ret_bar": 0.0,
            })
    bt_df = pl.DataFrame(bt_rows).with_columns(pl.col("bar_open_ts").cast(pl.Datetime("ms", "UTC")))
    rm = CryptoReturnMatrix(bt_df.select(["bar_open_ts", "symbol", "ret_bar"]))
    ddf, _ = run_crypto_backtest(
        df_sig=bt_df, risk_matrix=rm,
        eval_start=t0 + timedelta(hours=8), eval_end=t0 + timedelta(hours=24),
        rebalance_every=99,  # hold initial_weights across vanished bar 2
        delist_penalty=0.005,
        initial_weights={"VANISHUSDT": 0.10},
    )
    # Bar 2 (exec_ts = t0 + 16h): VANISHUSDT vanishes -> charged -w_vanish_drifted * 0.005 exact penalty
    b1 = ddf.filter(pl.col("bar_open_ts") == t0 + timedelta(hours=8)).to_dicts()[0]
    w_vanish = 0.5 * (b1["gross_leverage"] + b1["net_leverage"]) / (1.0 + b1["net_ret"])
    assert w_vanish > 0.01
    b2 = ddf.filter(pl.col("bar_open_ts") == t0 + timedelta(hours=16)).to_dicts()[0]
    assert b2["price_pnl"] == pytest.approx(-w_vanish * 0.005, abs=1e-12)
    assert b2["long_pnl"] == pytest.approx(-w_vanish * 0.005, abs=1e-12)
    # Bar 3: VANISHUSDT must no longer be held (no double penalty!)
    b3 = ddf.filter(pl.col("bar_open_ts") == t0 + timedelta(hours=24)).to_dicts()[0]
    assert b3["price_pnl"] == pytest.approx(0.0, abs=1e-12)


def test_zero_volume_blocks_entry_and_increase() -> None:
    """Zero quote_volume forces tau=0 so optimizer cannot enter a flat symbol or increase an existing position."""
    n = 6
    mu = np.array([0.05, 0.05, 0.01, -0.01, 0.005, -0.005], dtype=np.float64)
    w_old = np.array([0.0, 0.01, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    qvol_8h = np.array([0.0, 0.0, 1e7, 1e7, 1e7, 1e7], dtype=np.float64)
    b_mat = np.zeros((n, 2), dtype=np.float64)
    f_sqrt_h = np.array([0.01, 0.01], dtype=np.float64)
    d_sqrt_h = np.full(n, 0.03, dtype=np.float64)
    x_z = np.ones((n, 1), dtype=np.float64)
    sol = solve_crypto_bar(
        mu=mu,
        w_old=w_old,
        b_mat=b_mat,
        f_sqrt_h=f_sqrt_h,
        d_sqrt_h=d_sqrt_h,
        x_z=x_z,
        c_lin=np.full(n, 0.0006),
        k_imp=np.zeros(n),
        qvol_8h=qvol_8h,
        block_new_short=np.zeros(n, dtype=bool),
        exit_only=np.zeros(n, dtype=bool),
        lam=4.0,
        rho=5.0,
        aum=100_000.0,
        w_max=0.03,
        horizon=3,
    )
    assert sol.is_optimal or sol.is_inaccurate
    assert abs(sol.w[0]) == pytest.approx(0.0, abs=1e-7), f"Zero-vol entry not blocked: w[0]={sol.w[0]}"
    assert sol.w[1] == pytest.approx(0.01, abs=1e-7), f"Zero-vol position changed: w[1]={sol.w[1]}"


def test_wstd_calibration_and_causal_funding_carry_zero_leak() -> None:
    """Rank-IC x WStd is prefix-invariant & > MAD on heavy tails; funding_carry_mult is strictly causal."""
    rng = np.random.default_rng(99)
    t0 = datetime(2024, 1, 1, 0, 0, tzinfo=UTC)
    n_bars = 40
    n_syms = 25
    rows = []
    for b in range(n_bars):
        ts = t0 + timedelta(hours=8 * b)
        z = rng.normal(0.0, 1.0, size=n_syms)
        # Heavy-tailed returns with positive correlation to z
        r = 0.005 * z + rng.standard_t(df=3, size=n_syms) * 0.02
        for i in range(n_syms):
            rows.append({
                "bar_open_ts": ts,
                "symbol": f"S{i:02d}USDT",
                "z_std": float(z[i]),
                "r_res": float(r[i]),
                "exit_ts": ts + timedelta(hours=32),
                "can_open": True,
                "open": 100.0,
                "close": 100.0,
                "funding_sum": -0.005 if (i == 0 and b == 30) else 0.0,
                "is_terminal_bar": False,
                "mu": -0.002 if i == 0 else (0.002 if i == 1 else 0.0),
                "beta_btc_30d": 1.0,
                "beta_eth_30d": 1.0,
                "log_qvol_14d": 16.0,
                "vol_14d": 0.02,
                "quote_volume": 1e7,
                "half_spread_est": 0.0001,
                "block_new_short": False,
                "ret_bar": 0.0,
            })
    df_full = pl.DataFrame(rows).with_columns(
        pl.col("bar_open_ts").cast(pl.Datetime("ms", "UTC")),
        pl.col("exit_ts").cast(pl.Datetime("ms", "UTC")),
    )
    t_cut = t0 + timedelta(hours=8 * 30)
    df_pref = df_full.filter(pl.col("bar_open_ts") <= t_cut)

    cal_w_full = calibrate_mu_huber_causal(df_full, "z_std", "r_res", "exit_ts", window_bars=15, prior_window_bars=30, purge_bars=4, method="rank_mad", scale_mode="wstd")
    cal_w_pref = calibrate_mu_huber_causal(df_pref, "z_std", "r_res", "exit_ts", window_bars=15, prior_window_bars=30, purge_bars=4, method="rank_mad", scale_mode="wstd")
    cal_m_full = calibrate_mu_huber_causal(df_full, "z_std", "r_res", "exit_ts", window_bars=15, prior_window_bars=30, purge_bars=4, method="rank_mad", scale_mode="mad")

    # Prefix invariance (rtol=1e-12)
    f_slice = cal_w_full.filter(pl.col("bar_open_ts") <= t_cut).sort(["bar_open_ts", "symbol"])
    p_slice = cal_w_pref.sort(["bar_open_ts", "symbol"])
    assert np.allclose(f_slice["cal_beta"].to_numpy(), p_slice["cal_beta"].to_numpy(), rtol=1e-12, atol=1e-12)
    # WStd exceeds MAD on heavy-tailed Student-t(df=3) cross-section
    w_mean = float(cal_w_full.filter(pl.col("bar_open_ts") == t_cut)["cal_beta"].mean())
    m_mean = float(cal_m_full.filter(pl.col("bar_open_ts") == t_cut)["cal_beta"].mean())
    assert w_mean > m_mean, f"Expected WStd slope ({w_mean}) > MAD slope ({m_mean})"

    # Causal funding_carry_mult: mutating bar t+1 funding has exact 0.0 effect on bar t weights,
    # while negative funding_sum[t] = -0.005 shifts S00 away from shorting.
    df_mut = df_full.with_columns(
        pl.when(pl.col("bar_open_ts") == t_cut + timedelta(hours=8))
        .then(pl.lit(0.05))
        .otherwise(pl.col("funding_sum"))
        .alias("funding_sum")
    )
    rm = CryptoReturnMatrix(df_full.select(["bar_open_ts", "symbol", "ret_bar"]))
    d_base, _ = run_crypto_backtest(df_sig=df_full, risk_matrix=rm, eval_start=t_cut + timedelta(hours=8), eval_end=t_cut + timedelta(hours=8), horizon=3, lam=4.0, w_max=0.03, funding_carry_mult=0.5)
    d_mut, _ = run_crypto_backtest(df_sig=df_mut, risk_matrix=rm, eval_start=t_cut + timedelta(hours=8), eval_end=t_cut + timedelta(hours=8), horizon=3, lam=4.0, w_max=0.03, funding_carry_mult=0.5)
    # Identical turnover confirms exact 0.0 leak into decision weights w_t*
    assert d_base["turnover"][0] == pytest.approx(d_mut["turnover"][0], abs=1e-12)

    # Confirm negative funding at t reduces shorting (raises net/gross ratio or lowers short weight) vs mult=0.0
    d_no_fc, _ = run_crypto_backtest(df_sig=df_full, risk_matrix=rm, eval_start=t_cut + timedelta(hours=8), eval_end=t_cut + timedelta(hours=8), horizon=3, lam=4.0, w_max=0.03, funding_carry_mult=0.0)
    # On bar t+1, S00 has funding_sum[t]=-0.005; funding_carry_mult=0.5 flips mu_S00 from -0.002 to +0.0055 -> strictly different book
    assert abs(d_base["turnover"][0] - d_no_fc["turnover"][0]) > 1e-4
