"""Phase 3 optimizer tests for src/crypto: w_max=0.03, gross_lev<=2.0, squeeze guard, exit_only, neutrality."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl

from crypto.optimizer import CryptoReturnMatrix, build_neutrality_matrix, solve_crypto_bar


def test_crypto_optimizer_constraints_and_squeeze_guard() -> None:
    rng = np.random.default_rng(7)
    n = 60
    t0 = datetime(2024, 1, 1, 0, 0, tzinfo=UTC)
    syms = ["BTCUSDT", "ETHUSDT"] + [f"ALT{i:02d}USDT" for i in range(n - 2)]
    rows = []
    for i in range(50):
        ts = t0 + timedelta(hours=8 * i)
        for s in syms:
            rows.append({"bar_open_ts": ts, "symbol": s, "ret_bar": float(rng.normal(0.0, 0.02))})
    rm = CryptoReturnMatrix(pl.DataFrame(rows).with_columns(pl.col("bar_open_ts").cast(pl.Datetime("ms", "UTC"))))
    b_mat, f_sh, d_sh = rm.compute_pca_risk(t0 + timedelta(hours=8 * 49), syms, window=45, n_factors=8, horizon=3)

    w_old = np.zeros(n)
    w_old[0] = 0.02
    w_old[1] = -0.02
    exit_only = np.zeros(n, dtype=bool)
    exit_only[0] = True
    exit_only[1] = True

    block_short = np.zeros(n, dtype=bool)
    block_short[2] = True  # must stay >= 0
    block_short[3] = True
    w_old[3] = -0.01  # existing short cannot short more

    mu = rng.normal(0.0, 0.01, size=n)
    mu[2] = -0.05  # strongly negative mu on squeeze-guarded coin
    mu[3] = -0.05
    qvol = np.full(n, 5_000_000.0)
    qvol[0] = 200_000.0  # tau = 0.02 * 2e5 / 1e5 = 0.04
    qvol[1] = 50_000.0   # tau = 0.01 -> exit_only short winds down from -0.02 to -0.01

    x_z = build_neutrality_matrix(
        rng.normal(1.0, 0.3, n), rng.normal(1.0, 0.3, n), rng.normal(16.0, 1.0, n), rng.uniform(0.01, 0.04, n), ~exit_only
    )
    res = solve_crypto_bar(
        mu=mu, w_old=w_old, b_mat=b_mat, f_sqrt_h=f_sh, d_sqrt_h=d_sh, x_z=x_z,
        c_lin=np.full(n, 0.0006), k_imp=np.full(n, 0.002), qvol_8h=qvol,
        block_new_short=block_short, exit_only=exit_only,
        lam=2.0, rho=10.0, aum=100_000.0, w_max=0.03, max_gross_lev=2.0, horizon=3,
    )
    assert res.is_optimal or res.is_inaccurate
    assert not res.is_failed
    w = res.w
    assert abs(w[0]) < 1e-6
    assert abs(w[1] - (-0.01)) < 1e-6
    assert w[2] >= -1e-6
    assert w[3] >= -0.01 - 1e-6
    assert float(np.max(np.abs(w))) <= 0.03 + 1e-6
    assert float(np.sum(np.abs(w))) <= 2.0 + 1e-6
    assert res.max_exp < 0.05


def test_opt_c_scales_solver_only_not_realized_fees() -> None:
    """opt_c scales the solver linear fee penalty only; realized backtest charges full 1.0x linear fee + impact."""
    from crypto.backtest import run_crypto_backtest

    n = 10
    mu = np.array([0.0005 if i % 2 == 0 else -0.0005 for i in range(n)], dtype=np.float64)
    w_old = np.zeros(n, dtype=np.float64)
    b_mat = np.zeros((n, 2), dtype=np.float64)
    f_sh = np.array([0.005, 0.005], dtype=np.float64)
    d_sh = np.full(n, 0.02, dtype=np.float64)
    x_z = np.ones((n, 1), dtype=np.float64)
    c_lin = np.full(n, 0.0006, dtype=np.float64)
    k_imp = np.zeros(n, dtype=np.float64)
    qvol = np.full(n, 1e7, dtype=np.float64)

    sol_10 = solve_crypto_bar(
        mu=mu, w_old=w_old, b_mat=b_mat, f_sqrt_h=f_sh, d_sqrt_h=d_sh, x_z=x_z,
        c_lin=c_lin, k_imp=k_imp, qvol_8h=qvol,
        block_new_short=np.zeros(n, dtype=bool), exit_only=np.zeros(n, dtype=bool),
        lam=4.0, rho=5.0, aum=100_000.0, w_max=0.03, horizon=3, opt_c=1.0,
    )
    sol_01 = solve_crypto_bar(
        mu=mu, w_old=w_old, b_mat=b_mat, f_sqrt_h=f_sh, d_sqrt_h=d_sh, x_z=x_z,
        c_lin=c_lin, k_imp=k_imp, qvol_8h=qvol,
        block_new_short=np.zeros(n, dtype=bool), exit_only=np.zeros(n, dtype=bool),
        lam=4.0, rho=5.0, aum=100_000.0, w_max=0.03, horizon=3, opt_c=0.1,
    )
    to_10 = float(np.sum(np.abs(sol_10.w - w_old)))
    to_01 = float(np.sum(np.abs(sol_01.w - w_old)))
    assert to_01 > to_10 + 0.05, f"Expected opt_c=0.1 turnover ({to_01}) > opt_c=1.0 ({to_10})"

    t0 = datetime(2024, 1, 1, 0, 0, tzinfo=UTC)
    rows = []
    for b in range(4):
        ts = t0 + timedelta(hours=8 * b)
        for i in range(n):
            rows.append({
                "bar_open_ts": ts, "symbol": f"S{i}USDT", "open": 100.0, "close": 100.0,
                "funding_sum": 0.0, "is_terminal_bar": False, "can_open": True,
                "mu": float(mu[i]), "beta_btc_30d": 1.0, "beta_eth_30d": 1.0, "log_qvol_14d": 16.0,
                "vol_14d": 0.02, "quote_volume": 1e7, "half_spread_est": 0.0001, "block_new_short": False, "ret_bar": 0.0,
            })
    df = pl.DataFrame(rows).with_columns(pl.col("bar_open_ts").cast(pl.Datetime("ms", "UTC")))
    rm = CryptoReturnMatrix(df.select(["bar_open_ts", "symbol", "ret_bar"]))
    ddf, _ = run_crypto_backtest(
        df_sig=df, risk_matrix=rm, eval_start=t0 + timedelta(hours=8), eval_end=t0 + timedelta(hours=16),
        lam=4.0, rho=5.0, aum=100_000.0, fee_rate=0.0005, spread_floor=0.0001, use_spread=True,
        eta=0.5, horizon=3, w_max=0.03, opt_c=0.1,
    )
    b0 = ddf.to_dicts()[0]
    assert b0["turnover"] > 0.05
    # Realized linear cost per unit turnover must be exact un-discounted 5 bps + 1 bps = 0.0006
    eff_lin = b0["tc_lin_cost"] / b0["turnover"]
    assert eff_lin == 0.0006 or abs(eff_lin - 0.0006) < 1e-12
    assert b0["tc_imp_cost"] > 0.0
