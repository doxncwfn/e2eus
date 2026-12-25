"""v4.1 Mandatory Verification Suite: causal 5d EMA smoothing, gap reset, planted leak, and w_max=0.005 cap."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from e2eus.calibration import (
    calibrate_mu_robust_causal,
    smooth_signal_ema_causal,
)
from e2eus.optimizer import (
    DailyReturnMatrix,
    build_zscored_exposure_matrix,
    solve_daily_portfolio,
)


def _make_weekdays(start: date, n_days: int) -> list[date]:
    out: list[date] = []
    cur = start
    while len(out) < n_days:
        if cur.weekday() < 5:
            out.append(cur)
        cur += timedelta(days=1)
    return out


def _build_synthetic_ema_panel(n_days: int = 80, n_stocks: int = 50, seed: int = 42) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    dates = _make_weekdays(date(2020, 1, 2), n_days + 25)
    rows: list[dict] = []
    for di in range(n_days):
        dt = dates[di]
        ex = dates[di + 21]
        z = rng.normal(0.0, 1.0, size=n_stocks)
        r = 0.006 * z + rng.normal(0.0, 0.03, size=n_stocks)
        sig = rng.uniform(0.03, 0.07, size=n_stocks)
        for p in range(1, n_stocks + 1):
            # Create a >5 trading-day gap (6 days missing) on permno 1 (di=20..25)
            # and a 5 trading-day gap on permno 2 (di=20..23 -> td diff = 24 - 19 = 5)
            if p == 1 and 20 <= di <= 25:
                continue
            if p == 2 and 20 <= di <= 23:
                continue
            rows.append(
                {
                    "dlycaldt": dt,
                    "permno": p,
                    "can_open": True,
                    "z_std": float(z[p - 1]),
                    "r_res_20": float(r[p - 1]),
                    "sigma_res_20": float(sig[p - 1]),
                    "exit_date_20": ex,
                }
            )
    return pl.DataFrame(rows).with_columns(pl.col("permno").cast(pl.Int32))


def test_ema_prefix_invariance_and_planted_leak() -> None:
    """Truncate at 3 dates t*: EMA + robust calibration MUST match exactly (rtol=1e-12); 1d look-ahead MUST fail."""
    df_full = _build_synthetic_ema_panel(n_days=80, n_stocks=50, seed=17)
    dates = sorted(df_full["dlycaldt"].unique().to_list())

    def _run_causal(df: pl.DataFrame) -> pl.DataFrame:
        sm = smooth_signal_ema_causal(
            df, z_col="z_std", out_col="z_ema", mask_col="can_open", span=5, max_gap_days=5, clip=3.5
        )
        return calibrate_mu_robust_causal(
            sm,
            target_type="y_rank",
            z_col="z_ema",
            r_res_col="r_res_20",
            sigma_col="sigma_res_20",
            exit_date_col="exit_date_20",
            window=252,
            prior_window=756,
            purge_days=21,
            shrink=0.5,
            clip_z=None,
        ).sort(["dlycaldt", "permno"])

    full_out = _run_causal(df_full)
    for t_idx in (35, 55, 70):
        t_star = dates[t_idx]
        trunc_in = df_full.filter(pl.col("dlycaldt") <= t_star).with_columns(
            pl.when(pl.col("exit_date_20") > t_star)
            .then(pl.lit(None, dtype=pl.Float64))
            .otherwise(pl.col("r_res_20"))
            .alias("r_res_20")
        )
        trunc_out = _run_causal(trunc_in)
        lhs = full_out.filter(pl.col("dlycaldt") <= t_star)
        rhs = trunc_out.filter(pl.col("dlycaldt") <= t_star)
        np.testing.assert_allclose(lhs["z_ema"].to_numpy(), rhs["z_ema"].to_numpy(), rtol=1e-12, atol=1e-12, equal_nan=True)
        np.testing.assert_allclose(lhs["cal_beta"].to_numpy(), rhs["cal_beta"].to_numpy(), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(lhs["mu"].to_numpy(), rhs["mu"].to_numpy(), rtol=1e-12, atol=1e-12)

    # Planted 1-day look-ahead (centered/forward EMA) MUST fail prefix-invariance
    def _run_leaky(df: pl.DataFrame) -> pl.DataFrame:
        return (
            df.sort(["permno", "dlycaldt"])
            .with_columns(
                (0.5 * pl.col("z_std") + 0.5 * pl.col("z_std").shift(-1).over("permno").fill_null(pl.col("z_std"))).alias("z_ema")
            )
            .sort(["dlycaldt", "permno"])
        )

    t_leak = dates[50]
    lf = _run_leaky(df_full).filter(pl.col("dlycaldt") <= t_leak)
    lt = _run_leaky(df_full.filter(pl.col("dlycaldt") <= t_leak))
    with pytest.raises(AssertionError):
        np.testing.assert_allclose(lf["z_ema"].to_numpy(), lt["z_ema"].to_numpy(), rtol=1e-12, atol=1e-12)


def test_ema_resets_after_gap_gt_5_trading_days() -> None:
    """EMA resets cleanly on >5 trading-day gap (diff >= 6) and carries across <=5 trading-day gap (diff == 5)."""
    dates = _make_weekdays(date(2020, 1, 2), 15)
    # Use constant background cross-section (permno 10..49) so we can verify exact relative value on permno 1 & 2
    rows: list[dict] = []
    for di, d in enumerate(dates):
        # permno 1: active di=0 (z=+2.0), gap di=1..6 (next di=7 -> td diff=7 > 5 -> MUST RESET to -2.0)
        if di == 0 or di == 7:
            rows.append({"dlycaldt": d, "permno": 1, "can_open": True, "z_std": 2.0 if di == 0 else -2.0})
        # permno 2: active di=0 (z=+2.0), gap di=1..4 (next di=5 -> td diff=5 <= 5 -> MUST CARRY EMA)
        if di == 0 or di == 5:
            rows.append({"dlycaldt": d, "permno": 2, "can_open": True, "z_std": 2.0 if di == 0 else -2.0})
        # permno 3: reference control, active di=0 (z=+2.0), di=5 (z=-2.0), di=7 (z=-2.0) with NO gap
        if di == 0 or di in (5, 7):
            rows.append({"dlycaldt": d, "permno": 3, "can_open": True, "z_std": 2.0 if di == 0 else -2.0})
        # permno 4: exact control active di=0 and di=7 with z=-2.0 (also reset)
        if di == 7:
            rows.append({"dlycaldt": d, "permno": 4, "can_open": True, "z_std": -2.0})
        # Symmetric background to give nonzero std on every date
        for p in range(10, 30):
            rows.append({"dlycaldt": d, "permno": p, "can_open": True, "z_std": 1.0 if p % 2 == 0 else -1.0})

    df = pl.DataFrame(rows).with_columns(pl.col("permno").cast(pl.Int32))
    out = smooth_signal_ema_causal(df, z_col="z_std", out_col="z_ema", mask_col="can_open", span=5, max_gap_days=5, clip=None)

    # On di=5 (td diff = 5): permno 2 carried state from di=0 (+2.0) -> alpha*(-2) + (1-alpha)*(+2) = +2/3
    # permno 3 also has td diff = 5 from di=0 -> IDENTICAL to permno 2
    d5 = {int(r["permno"]): float(r["z_ema"]) for r in out.filter(pl.col("dlycaldt") == dates[5]).to_dicts()}
    assert d5[2] == pytest.approx(d5[3], rel=1e-12, abs=1e-12)
    assert d5[2] > 0.0  # carried positive EMA despite current z = -2.0!

    # On di=7 (td diff = 7 > 5): permno 1 MUST reset to -2.0, matching brand-new permno 4 exactly (NOT carried!)
    d7 = {int(r["permno"]): float(r["z_ema"]) for r in out.filter(pl.col("dlycaldt") == dates[7]).to_dicts()}
    assert d7[1] == pytest.approx(d7[4], rel=1e-12, abs=1e-12)
    assert d7[1] < -1.0  # reset to negative raw z = -2.0!


def test_optimizer_tight_cap_50bps_and_constraints() -> None:
    """Assert w_max=0.005 enforced on every day alongside HTB, gross lev <= 2.0, daily ADV cap, and neutrality."""
    rng = np.random.default_rng(7)
    n = 150
    k = 10
    dates = _make_weekdays(date(2020, 1, 2), 80)
    ret_rows = []
    for d in dates:
        for p in range(1, n + 1):
            ret_rows.append({"dlycaldt": d, "permno": p, "dlyret_clean": float(rng.normal(0.0, 0.02)), "dlydelflg": "N"})
    rm = DailyReturnMatrix(pl.DataFrame(ret_rows).with_columns(pl.col("permno").cast(pl.Int32)))
    pnos = np.arange(1, n + 1, dtype=np.int32)
    b_mat, f_sqrt_h, d_sqrt_h = rm.compute_pca_risk(dates[-1], pnos, window=60, n_factors=k, horizon=20)

    beta = rng.normal(1.0, 0.25, size=n)
    lmc = rng.normal(22.0, 1.5, size=n)
    v60 = rng.uniform(0.15, 0.45, size=n)
    ff48 = rng.choice(np.array([1, 2, 10, 34, 48], dtype=np.int16), size=n)
    can_open = np.ones(n, dtype=bool)
    exit_only = np.zeros(n, dtype=bool)
    is_htb = np.zeros(n, dtype=bool)
    is_htb[:15] = True  # HTB names (must stay >= 0)
    x_z = build_zscored_exposure_matrix(beta, lmc, v60, ff48, can_open)
    adv_20 = np.full(n, 8_000_000.0)
    aum = 25_000_000.0
    tau = 0.05 * adv_20 / aum
    c_lin = np.full(n, 0.0005)
    k_imp = np.full(n, 0.005)

    w_cur = np.zeros(n, dtype=np.float64)
    for day in range(5):
        mu = rng.normal(0.0, 0.02, size=n)  # strong signal that would hit 2% cap if unconstrained
        res = solve_daily_portfolio(
            mu=mu,
            w_old=w_cur,
            b_mat=b_mat,
            f_sqrt_h=f_sqrt_h,
            d_sqrt_h=d_sqrt_h,
            x_z=x_z,
            c_lin=c_lin,
            k_imp=k_imp,
            adv_20=adv_20,
            is_htb=is_htb,
            exit_only=exit_only,
            lam=1.0,
            rho=1.0,
            aum=aum,
            participation=0.05,
            borrow_annual=0.005,
            max_name_weight=0.005,
            max_gross_lev=2.0,
            horizon=20,
            linear_cost_decay=1.0,
        )
        assert res.is_optimal or res.is_inaccurate
        assert not res.is_failed
        w = res.w
        assert float(np.max(np.abs(w))) <= 0.005 + 1e-7
        assert np.all(w[is_htb] >= -1e-7)
        assert float(np.sum(np.abs(w))) <= 2.0 + 1e-6
        assert np.all(np.abs(w - w_cur) <= tau + 1e-6)
        assert res.max_factor_exp < 0.05
        w_cur = w
