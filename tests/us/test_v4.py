"""v4.0 Mandatory Verification Suite: H=20 labels, robust calibration causality, outlier immunity, horizon scaling."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from e2eus.calibration import (
    _calibrate_mu_strict_impl,
    calibrate_mu_ols_causal_strict,
    calibrate_mu_robust_causal,
    standardize_z_clipped_daily,
)
from e2eus.labels import compute_forward_returns, residualize_and_build_targets
from e2eus.optimizer import (
    DailyReturnMatrix,
    build_zscored_exposure_matrix,
    solve_daily_portfolio,
)
from e2eus.v4_labels import build_v4_h20_labels, compute_v4_forward_returns


def _make_weekdays(start: date, n_days: int) -> list[date]:
    out: list[date] = []
    cur = start
    while len(out) < n_days:
        if cur.weekday() < 5:
            out.append(cur)
        cur += timedelta(days=1)
    return out


def test_h20_label_edge_cases_and_qr_orthogonality() -> None:
    """Verify standard H=20 open-to-open, delisting at t+10, unfilled O_{t+1}, halted O_{t+21} roll-forward & QR."""
    dates = _make_weekdays(date(2020, 1, 2), 30)
    rows: list[dict] = []

    # permno 1: standard 20-day open-to-open with known price/return path
    p1_open = np.full(30, 100.0)
    p1_close = np.full(30, 101.0)
    p1_ret = np.full(30, 0.01)
    # entry at t=1 (close/open = 1.01), days t+2..t+20 multiply (1+0.01), exit at t=21 overnight = 1.01/1.01 = 1.0
    p1_ret[21] = 0.0201  # overnight factor = 1.0201 / (101/100) = 1.01
    for i, d in enumerate(dates):
        rows.append(
            {
                "permno": 1,
                "dlycaldt": d,
                "dlyopen": float(p1_open[i]),
                "dlyclose": float(p1_close[i]),
                "dlyret_clean": float(p1_ret[i]),
                "dlydelflg": "N",
                "dlyprcflg": "TR",
            }
        )

    # permno 2: delisting at t+10 (index 10 for t=0)
    for i in range(11):
        rows.append(
            {
                "permno": 2,
                "dlycaldt": dates[i],
                "dlyopen": 50.0 if i < 10 else None,
                "dlyclose": 50.5 if i < 10 else None,
                "dlyret_clean": -0.25 if i == 10 else 0.01,
                "dlydelflg": "Y" if i == 10 else "N",
                "dlyprcflg": "TR" if i < 10 else "BA",
            }
        )

    # permno 3: missing O_{t+1} (index 1 for t=0) -> unfilled
    for i, d in enumerate(dates):
        rows.append(
            {
                "permno": 3,
                "dlycaldt": d,
                "dlyopen": None if i == 1 else 20.0,
                "dlyclose": 20.0,
                "dlyret_clean": 0.0,
                "dlydelflg": "N",
                "dlyprcflg": "TR",
            }
        )

    # permno 4: halted O_{t+21} (indices 21, 22 missing open/BA) -> rolls forward to index 23
    for i, d in enumerate(dates):
        halted = i in (21, 22)
        rows.append(
            {
                "permno": 4,
                "dlycaldt": d,
                "dlyopen": None if halted else 40.0,
                "dlyclose": None if halted else 40.8,  # c/o = 1.02
                "dlyret_clean": 0.005 if i <= 20 else (0.01 if halted else 0.0302),
                "dlydelflg": "N",
                "dlyprcflg": "BA" if halted else "TR",
            }
        )

    df_clean = pl.DataFrame(rows, schema={
        "permno": pl.Int32,
        "dlycaldt": pl.Date,
        "dlyopen": pl.Float64,
        "dlyclose": pl.Float64,
        "dlyret_clean": pl.Float64,
        "dlydelflg": pl.String,
        "dlyprcflg": pl.String,
    })
    df_fwd = compute_v4_forward_returns(df_clean, horizon=20)
    t0_rows = {int(r["permno"]): r for r in df_fwd.filter(pl.col("dlycaldt") == dates[0]).to_dicts()}

    # Standard H=20 check
    exp_p1 = (101.0 / 100.0) * (1.01 ** 19) * (1.0201 / (101.0 / 100.0)) - 1.0
    assert t0_rows[1]["fwd_ret_20d"] == pytest.approx(exp_p1, rel=1e-12, abs=1e-12)
    assert t0_rows[1]["label_exit_date"] == dates[21]
    assert not t0_rows[1]["label_rolled_forward"]
    assert not t0_rows[1]["label_delist_truncated"]

    # Delisting at t+10 check
    exp_p2 = (50.5 / 50.0) * (1.01 ** 8) * (1.0 - 0.25) - 1.0
    assert t0_rows[2]["label_delist_truncated"] is True
    assert t0_rows[2]["label_exit_date"] == dates[10]
    assert t0_rows[2]["fwd_ret_20d"] == pytest.approx(exp_p2, rel=1e-12, abs=1e-12)

    # Unfilled O_{t+1} check
    assert t0_rows[3]["label_unfilled"] is True
    assert t0_rows[3]["fwd_ret_20d"] is None
    assert t0_rows[3]["label_exit_date"] is None

    # Halted O_{t+21} roll-forward check (exits at index 23)
    exp_p4 = (40.8 / 40.0) * (1.005 ** 19) * (1.01 ** 2) * (1.0302 / (40.8 / 40.0)) - 1.0
    assert t0_rows[4]["label_rolled_forward"] is True
    assert t0_rows[4]["label_exit_date"] == dates[23]
    assert t0_rows[4]["fwd_ret_20d"] == pytest.approx(exp_p4, rel=1e-12, abs=1e-12)

    # QR residualization orthogonality test (no intercept, drop empty FF48 industries)
    rng = np.random.default_rng(123)
    n_cs = 80
    dt = dates[0]
    panel_rows = []
    clean_qr = []
    for p in range(1, n_cs + 1):
        panel_rows.append(
            {
                "permno": p,
                "dlycaldt": dt,
                "in_universe": True,
                "beta_252d": float(rng.normal(1.0, 0.3)),
                "log_mktcap": float(rng.normal(22.0, 1.5)),
                "vol_60d": float(rng.uniform(0.15, 0.5)),
                "ff48": int(rng.choice([1, 5, 12, 30, 48])),
                "sigma_h_res": float(rng.uniform(0.02, 0.08)),
                "fwd_ret_20d": float(rng.normal(0.0, 0.08)),
                "label_exit_date": dates[21],
                "label_unfilled": False,
                "label_delist_truncated": False,
                "label_rolled_forward": False,
                "label_censored": False,
                "label_status_code": 0,
                "label_status": "valid",
            }
        )
    df_qr = pl.DataFrame(panel_rows).with_columns(
        pl.col("permno").cast(pl.Int32),
        pl.col("ff48").cast(pl.Int16),
        pl.col("label_status_code").cast(pl.Int8),
    )
    res_df, qr_stats = residualize_and_build_targets(df_qr, horizon=20)
    assert qr_stats["max_orth_err"] < 1e-8
    assert qr_stats["max_dollar_err"] < 1e-9
    assert res_df["y_rank"].is_not_null().sum() == n_cs
    assert res_df["y_vol"].is_not_null().sum() == n_cs


def _build_synthetic_cal_panel(n_dates: int = 80, n_stocks: int = 60, seed: int = 7) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    dates = _make_weekdays(date(2020, 1, 2), n_dates + 30)
    rows: list[dict] = []
    for di in range(n_dates):
        dt = dates[di]
        ex = dates[di + 21]
        z = rng.normal(0.0, 1.0, size=n_stocks)
        r = 0.008 * z + rng.normal(0.0, 0.04, size=n_stocks)
        sig = rng.uniform(0.03, 0.08, size=n_stocks)
        for j in range(n_stocks):
            rows.append(
                {
                    "dlycaldt": dt,
                    "permno": j + 1,
                    "can_open": True,
                    "z_std": float(z[j]),
                    "r_res_20": float(r[j]),
                    "sigma_res_20": float(sig[j]),
                    "exit_date_20": ex,
                }
            )
    return pl.DataFrame(rows).with_columns(pl.col("permno").cast(pl.Int32))


def test_robust_calibration_blocks_unsettled_exit_dates() -> None:
    """Rolled-forward exit_date > t MUST be excluded even when s <= t - 21."""
    df_a = _build_synthetic_cal_panel(n_dates=50, n_stocks=50, seed=11)
    dates = sorted(df_a["dlycaldt"].unique().to_list())
    t_check = dates[30]
    s_edge = dates[9]  # exactly 21 trading days prior: 30 - 21 = 9
    late_exit = dates[35]  # strictly > t_check

    # Mark 5 stocks on s_edge as having rolled-forward exit > t_check and assign extreme opposite returns
    df_a = df_a.with_columns(
        pl.when((pl.col("dlycaldt") == s_edge) & (pl.col("permno") <= 5))
        .then(pl.lit(late_exit))
        .otherwise(pl.col("exit_date_20"))
        .alias("exit_date_20"),
        pl.when((pl.col("dlycaldt") == s_edge) & (pl.col("permno") <= 5))
        .then(pl.lit(100.0))
        .otherwise(pl.col("r_res_20"))
        .alias("r_res_20"),
    )
    df_b = df_a.with_columns(
        pl.when((pl.col("dlycaldt") == s_edge) & (pl.col("permno") <= 5))
        .then(pl.lit(-100.0))
        .otherwise(pl.col("r_res_20"))
        .alias("r_res_20"),
    )

    cal_a = calibrate_mu_robust_causal(df_a, target_type="y_rank", purge_days=21, window=252, prior_window=756)
    cal_b = calibrate_mu_robust_causal(df_b, target_type="y_rank", purge_days=21, window=252, prior_window=756)

    ba = float(cal_a.filter(pl.col("dlycaldt") == t_check)["cal_beta"][0])
    bb = float(cal_b.filter(pl.col("dlycaldt") == t_check)["cal_beta"][0])
    assert ba == bb


def test_robust_calibration_outlier_immunity_vs_ols() -> None:
    """+500% squeeze outlier on 1 negative-z stock flips OLS negative/zero while Robust stays positive."""
    df_base = _build_synthetic_cal_panel(n_dates=45, n_stocks=80, seed=19)
    dates = sorted(df_base["dlycaldt"].unique().to_list())
    t_eval = dates[-1]
    s_matured = dates[10]

    # Pick stock with lowest z on matured date s_matured and inject +500% squeeze (+5.0)
    worst_pno = int(
        df_base.filter(pl.col("dlycaldt") == s_matured)
        .sort("z_std")["permno"][0]
    )
    # Apply the squeeze across matured days to mirror a short-squeeze episode
    df_out = df_base.with_columns(
        pl.when((pl.col("dlycaldt") <= dates[23]) & (pl.col("permno") == worst_pno))
        .then(pl.lit(5.0))
        .otherwise(pl.col("r_res_20"))
        .alias("r_res_20"),
    )

    # Set the worst_pno's z strongly negative on matured days so OLS gets heavily dragged negative
    df_base2 = df_base.with_columns(
        pl.when((pl.col("dlycaldt") <= dates[23]) & (pl.col("permno") == worst_pno))
        .then(pl.lit(-3.0))
        .otherwise(pl.col("z_std"))
        .alias("z_std"),
    )
    df_out2 = df_out.with_columns(
        pl.when((pl.col("dlycaldt") <= dates[23]) & (pl.col("permno") == worst_pno))
        .then(pl.lit(-3.0))
        .otherwise(pl.col("z_std"))
        .alias("z_std"),
    )

    rob_base = float(calibrate_mu_robust_causal(df_base2, purge_days=21).filter(pl.col("dlycaldt") == t_eval)["cal_beta"][0])
    rob_out = float(calibrate_mu_robust_causal(df_out2, purge_days=21).filter(pl.col("dlycaldt") == t_eval)["cal_beta"][0])
    ols_base = float(calibrate_mu_ols_causal_strict(df_base2, purge_days=21).filter(pl.col("dlycaldt") == t_eval)["cal_beta"][0])
    ols_out = float(calibrate_mu_ols_causal_strict(df_out2, purge_days=21).filter(pl.col("dlycaldt") == t_eval)["cal_beta"][0])

    assert rob_base > 0.0
    assert rob_out > 0.0
    assert abs(rob_out - rob_base) / rob_base < 0.25
    assert ols_base > 0.0
    assert ols_out == 0.0  # clipped from negative raw OLS slope


def test_prefix_invariance_3_dates_and_planted_leak() -> None:
    """Prefix-invariance (rtol=1e-12) across 3 dates for H=20 labels + robust calibration, plus planted-leak failure."""
    rng = np.random.default_rng(99)
    n_days = 90
    n_stocks = 40
    dates = _make_weekdays(date(2020, 1, 2), n_days)
    clean_rows = []
    panel_rows = []
    for di, d in enumerate(dates):
        for p in range(1, n_stocks + 1):
            sig_p = 1.0 if p <= n_stocks // 2 else -1.0  # orthogonal to ff48 = (p % 4) + 1
            r = float(0.015 * sig_p + rng.normal(0.0, 0.01))
            clean_rows.append(
                {
                    "permno": p,
                    "dlycaldt": d,
                    "dlyopen": 100.0,
                    "dlyclose": 100.0 * (1.0 + 0.5 * r),
                    "dlyret_clean": r,
                    "dlydelflg": "N",
                    "dlyprcflg": "TR",
                }
            )
            panel_rows.append(
                {
                    "permno": p,
                    "dlycaldt": d,
                    "in_universe": True,
                    "can_open": True,
                    "beta_252d": float(rng.normal(1.0, 0.2)),
                    "log_mktcap": float(rng.normal(22.0, 1.0)),
                    "vol_60d": float(rng.uniform(0.15, 0.45)),
                    "ff48": int((p % 4) + 1),
                    "sigma_h_res": float(rng.uniform(0.02, 0.06)),
                    "z_raw": float(sig_p + rng.normal(0.0, 0.5)),
                }
            )

    df_clean_full = pl.DataFrame(clean_rows).with_columns(pl.col("permno").cast(pl.Int32))
    df_panel_full = pl.DataFrame(panel_rows).with_columns(
        pl.col("permno").cast(pl.Int32),
        pl.col("ff48").cast(pl.Int16),
    )

    def _run_pipeline(dc: pl.DataFrame, dp: pl.DataFrame, max_dt: date, enforce_exit: bool = True) -> pl.DataFrame:
        lbl, _ = build_v4_h20_labels(dp, dc, horizon=20, max_dt=max_dt)
        joined = dp.select(["permno", "dlycaldt", "can_open", "z_raw"]).join(
            lbl.select(["permno", "dlycaldt", "r_res_20", "sigma_res_20", "exit_date_20"]),
            on=["permno", "dlycaldt"],
            how="left",
        )
        z_df = standardize_z_clipped_daily(joined, z_col="z_raw", out_col="z_std", mask_col="can_open", clip=3.5)
        return _calibrate_mu_strict_impl(
            z_df,
            method="robust",
            target_type="y_rank",
            purge_days=21,
            window=252,
            prior_window=756,
            clip_z=None,
            enforce_exit_date=enforce_exit,
        ).sort(["dlycaldt", "permno"])

    full_out = _run_pipeline(df_clean_full, df_panel_full, max_dt=dates[-1], enforce_exit=True)
    for t_idx in (45, 60, 75):
        t_star = dates[t_idx]
        trunc_out = _run_pipeline(
            df_clean_full.filter(pl.col("dlycaldt") <= t_star),
            df_panel_full.filter(pl.col("dlycaldt") <= t_star),
            max_dt=t_star,
            enforce_exit=True,
        )
        lhs = full_out.filter(pl.col("dlycaldt") <= t_star)
        rhs = trunc_out.filter(pl.col("dlycaldt") <= t_star)
        np.testing.assert_allclose(
            lhs["cal_beta"].to_numpy(), rhs["cal_beta"].to_numpy(), rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(
            lhs["mu"].to_numpy(), rhs["mu"].to_numpy(), rtol=1e-12, atol=1e-12
        )
    assert float(full_out.filter(pl.col("dlycaldt") == dates[75])["cal_beta"][0]) > 0.0

    # Planted leak: rolled-forward exit_date_20 > t_leak MUST trigger failure when enforce_exit_date=False
    t_leak = dates[46]
    s_edge = dates[25]  # 46 - 21 = 25
    lbl_full, _ = build_v4_h20_labels(df_panel_full, df_clean_full, horizon=20, max_dt=dates[-1])
    joined_full = (
        df_panel_full.select(["permno", "dlycaldt", "can_open", "z_raw"])
        .join(lbl_full.select(["permno", "dlycaldt", "r_res_20", "sigma_res_20", "exit_date_20"]), on=["permno", "dlycaldt"], how="left")
        .with_columns(
            pl.when((pl.col("dlycaldt") == s_edge) & (pl.col("permno") <= 5))
            .then(pl.lit(dates[48]))
            .otherwise(pl.col("exit_date_20"))
            .alias("exit_date_20"),
            pl.when((pl.col("dlycaldt") == s_edge) & (pl.col("permno") <= 5))
            .then(pl.lit(-2.0))
            .otherwise(pl.col("r_res_20"))
            .alias("r_res_20"),
        )
    )
    joined_trunc = joined_full.filter(pl.col("dlycaldt") <= t_leak).with_columns(
        pl.when(pl.col("exit_date_20") > t_leak)
        .then(pl.lit(None, dtype=pl.Float64))
        .otherwise(pl.col("r_res_20"))
        .alias("r_res_20")
    )
    zf = standardize_z_clipped_daily(joined_full, z_col="z_raw", out_col="z_std", mask_col="can_open", clip=3.5)
    zt = standardize_z_clipped_daily(joined_trunc, z_col="z_raw", out_col="z_std", mask_col="can_open", clip=3.5)

    # Strict exit_date guard is invariant
    strict_f = _calibrate_mu_strict_impl(zf, method="robust", purge_days=21, clip_z=None, enforce_exit_date=True)
    strict_t = _calibrate_mu_strict_impl(zt, method="robust", purge_days=21, clip_z=None, enforce_exit_date=True)
    np.testing.assert_allclose(
        strict_f.filter(pl.col("dlycaldt") <= t_leak)["cal_beta"].to_numpy(),
        strict_t.filter(pl.col("dlycaldt") <= t_leak)["cal_beta"].to_numpy(),
        rtol=1e-12,
        atol=1e-12,
    )

    # Disabling exit_date guard leaks future settled returns on s_edge
    leaky_f = _calibrate_mu_strict_impl(zf, method="robust", purge_days=21, clip_z=None, enforce_exit_date=False)
    leaky_t = _calibrate_mu_strict_impl(zt, method="robust", purge_days=21, clip_z=None, enforce_exit_date=False)
    with pytest.raises(AssertionError):
        np.testing.assert_allclose(
            leaky_f.filter(pl.col("dlycaldt") <= t_leak)["cal_beta"].to_numpy(),
            leaky_t.filter(pl.col("dlycaldt") <= t_leak)["cal_beta"].to_numpy(),
            rtol=1e-12,
            atol=1e-12,
        )


def test_optimizer_horizon_scaling_and_daily_cap() -> None:
    """Assert F_20 = 20*F_daily, D_20 = 20*D_daily, b_20 = b_ann*20/252, and daily |dw_i| <= 0.05*ADV/AUM."""
    rng = np.random.default_rng(5)
    dates = _make_weekdays(date(2020, 1, 2), 80)
    n_stocks = 30
    rows = []
    for d in dates:
        for p in range(1, n_stocks + 1):
            rows.append(
                {
                    "dlycaldt": d,
                    "permno": p,
                    "dlyret_clean": float(rng.normal(0.0, 0.02)),
                    "dlydelflg": "N",
                }
            )
    df_c = pl.DataFrame(rows).with_columns(pl.col("permno").cast(pl.Int32))
    rm = DailyReturnMatrix(df_c)
    pnos = np.arange(1, n_stocks + 1, dtype=np.int32)

    b1, f1, d1 = rm.compute_pca_risk(dates[-1], pnos, window=60, n_factors=5, horizon=1)
    b20, f20, d20 = rm.compute_pca_risk(dates[-1], pnos, window=60, n_factors=5, horizon=20)
    np.testing.assert_allclose(b20, b1, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(f20 ** 2, 20.0 * (f1 ** 2), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(d20 ** 2, 20.0 * (d1 ** 2), rtol=1e-12, atol=1e-12)

    # Check borrow scaling (b_20 = b_ann * 20 / 252 > b_5) & annualized vol uses horizon parameter
    mu = np.zeros(n_stocks, dtype=np.float64)
    w_old = np.zeros(n_stocks, dtype=np.float64)
    w_old[:5] = -0.01
    x_z = build_zscored_exposure_matrix(
        np.ones(n_stocks),
        np.linspace(20.0, 24.0, n_stocks),
        np.full(n_stocks, 0.25),
        np.array([1, 2, 3] * 10, dtype=np.int16),
        np.ones(n_stocks, dtype=bool),
    )
    adv_20 = np.full(n_stocks, 2_000_000.0)
    aum = 25_000_000.0
    # daily cap = 0.05 * 2e6 / 25e6 = 0.004
    daily_cap = 0.05 * 2_000_000.0 / aum

    res5 = solve_daily_portfolio(
        mu=mu,
        w_old=w_old,
        b_mat=b1,
        f_sqrt_h=f1 * np.sqrt(5.0),
        d_sqrt_h=d1 * np.sqrt(5.0),
        x_z=x_z,
        c_lin=np.zeros(n_stocks),
        k_imp=np.zeros(n_stocks),
        adv_20=adv_20,
        is_htb=np.zeros(n_stocks, dtype=bool),
        exit_only=np.zeros(n_stocks, dtype=bool),
        lam=1.0,
        rho=0.0,
        aum=aum,
        participation=0.05,
        borrow_annual=0.252,  # 25.2% ann -> b_5 = 0.005, b_20 = 0.020
        horizon=5,
    )
    res20 = solve_daily_portfolio(
        mu=mu,
        w_old=w_old,
        b_mat=b1,
        f_sqrt_h=f1 * np.sqrt(20.0),
        d_sqrt_h=d1 * np.sqrt(20.0),
        x_z=x_z,
        c_lin=np.zeros(n_stocks),
        k_imp=np.zeros(n_stocks),
        adv_20=adv_20,
        is_htb=np.zeros(n_stocks, dtype=bool),
        exit_only=np.zeros(n_stocks, dtype=bool),
        lam=1.0,
        rho=0.0,
        aum=aum,
        participation=0.05,
        borrow_annual=0.252,
        horizon=20,
    )
    assert res5.is_optimal or res5.is_inaccurate
    assert res20.is_optimal or res20.is_inaccurate
    # Daily cap strictly enforced at H=20 (NOT scaled by 20!)
    assert np.all(np.abs(res20.w - w_old) <= daily_cap + 1e-6)
    # Higher borrow cost at H=20 forces strictly less short exposure than H=5 (or same if capped)
    short5 = float(np.sum(np.maximum(-res5.w, 0.0)))
    short20 = float(np.sum(np.maximum(-res20.w, 0.0)))
    assert short20 <= short5 + 1e-7

    # Identical daily covariance with horizon=5 vs horizon=20 and zero borrow/costs yields matching ex_ante_vol_ann
    res_vol5 = solve_daily_portfolio(
        mu=np.linspace(-0.01, 0.01, n_stocks),
        w_old=np.zeros(n_stocks),
        b_mat=b1,
        f_sqrt_h=f1 * np.sqrt(5.0),
        d_sqrt_h=d1 * np.sqrt(5.0),
        x_z=x_z,
        c_lin=np.zeros(n_stocks),
        k_imp=np.zeros(n_stocks),
        adv_20=np.full(n_stocks, 100_000_000.0),
        is_htb=np.zeros(n_stocks, dtype=bool),
        exit_only=np.zeros(n_stocks, dtype=bool),
        lam=2.0,
        rho=0.0,
        borrow_annual=0.0,
        horizon=5,
    )
    res_vol20 = solve_daily_portfolio(
        mu=np.linspace(-0.01, 0.01, n_stocks) * 4.0,  # 4x horizon return matches 4x variance scaling
        w_old=np.zeros(n_stocks),
        b_mat=b1,
        f_sqrt_h=f1 * np.sqrt(20.0),
        d_sqrt_h=d1 * np.sqrt(20.0),
        x_z=x_z,
        c_lin=np.zeros(n_stocks),
        k_imp=np.zeros(n_stocks),
        adv_20=np.full(n_stocks, 100_000_000.0),
        is_htb=np.zeros(n_stocks, dtype=bool),
        exit_only=np.zeros(n_stocks, dtype=bool),
        lam=2.0,
        rho=0.0,
        borrow_annual=0.0,
        horizon=20,
    )
    assert res_vol20.ex_ante_vol_ann == pytest.approx(res_vol5.ex_ante_vol_ann, rel=1e-4, abs=1e-4)
