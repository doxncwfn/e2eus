"""Mandatory Phase 2 causality tests: EMA + Rank-IC WStd/MAD prefix-invariance & planted exit_date leak."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from cn.alpha.calibration import (
    calibrate_mu_robust_causal,
    smooth_signal_ema_causal,
    standardize_z_clipped_day,
)
from cn.config import VAULT_START
from cn.alpha.signals import build_cn_annual_folds, purge_split_df


def _make_weekdays(start: date, n_days: int) -> list[date]:
    out: list[date] = []
    cur = start
    while len(out) < n_days:
        if cur.weekday() < 5:
            out.append(cur)
        cur += timedelta(days=1)
    return out


def _synth_cal_panel(n_days: int = 80, n_syms: int = 40, seed: int = 23) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    dates = _make_weekdays(date(2021, 1, 4), n_days + 20)
    rows = []
    for di in range(n_days):
        dt = dates[di]
        ex = dates[di + 6]  # H=5 -> purge=6
        z = rng.normal(0.0, 1.0, size=n_syms)
        r = 0.008 * z + rng.normal(0.0, 0.03, size=n_syms)
        sig = rng.uniform(0.015, 0.04, size=n_syms)
        for s in range(n_syms):
            # Gap > 5 trading days on sym 0 (missing di=20..25 -> diff=6)
            if s == 0 and 20 <= di <= 25:
                continue
            rows.append({
                "trade_date": dt,
                "symbol": f"SH60{s:04d}",
                "can_buy": True,
                "z_raw": float(z[s]),
                "r_res": float(r[s]),
                "sigma_res_20d": float(sig[s]),
                "exit_date": ex,
            })
    return pl.DataFrame(rows).sort(["trade_date", "symbol"])


def test_ema_and_calibration_prefix_invariance() -> None:
    df_full = _synth_cal_panel(n_days=80, n_syms=40, seed=17)
    all_dates = sorted(df_full["trade_date"].unique().to_list())

    for scale_mode in ("wstd", "mad"):
        def _run(df: pl.DataFrame) -> pl.DataFrame:
            st = standardize_z_clipped_day(df, "z_raw", "z_std", "can_buy", clip=3.5)
            sm = smooth_signal_ema_causal(st, "z_std", "z_ema", "can_buy", span=3, max_gap_days=5, clip=3.5)
            return calibrate_mu_robust_causal(
                sm,
                z_col="z_ema",
                r_res_col="r_res",
                sigma_col="sigma_res_20d",
                exit_col="exit_date",
                target_type="y_huber",
                horizon=5,
                window_days=20,
                prior_window_days=40,
                purge_days=6,
                scale_mode=scale_mode,
                min_cs=15,
                enforce_exit_date=True,
            ).sort(["trade_date", "symbol"])

        full_out = _run(df_full)
        for idx in (35, 50, 65):
            t_star = all_dates[idx]
            trunc_in = df_full.filter(pl.col("trade_date") <= t_star).with_columns(
                pl.when(pl.col("exit_date") > t_star)
                .then(pl.lit(None, dtype=pl.Float64))
                .otherwise(pl.col("r_res"))
                .alias("r_res")
            )
            trunc_out = _run(trunc_in)
            lhs = full_out.filter(pl.col("trade_date") <= t_star)
            rhs = trunc_out.filter(pl.col("trade_date") <= t_star)
            for c in ("z_std", "z_ema", "cal_beta", "mu"):
                np.testing.assert_allclose(
                    lhs[c].fill_null(np.nan).to_numpy(),
                    rhs[c].fill_null(np.nan).to_numpy(),
                    rtol=1e-12,
                    atol=1e-12,
                    equal_nan=True,
                    err_msg=f"Prefix-invariance violated in {c} ({scale_mode}) at idx={idx}",
                )

    # Verify EMA gap > 5 trading days resets state cleanly (include calendar anchor symbol)
    d_dates = _make_weekdays(date(2022, 1, 4), 10)
    df_gap = pl.DataFrame({
        "trade_date": [d_dates[0], d_dates[6], *d_dates],  # SH600001 diff == 6 > 5 on calendar
        "symbol": ["SH600001", "SH600001", *(["SH600002"] * len(d_dates))],
        "can_buy": [True, True, *([True] * len(d_dates))],
        "z_std": [10.0, -2.0, *([0.0] * len(d_dates))],
    })
    sm_gap = smooth_signal_ema_causal(df_gap, "z_std", "z_ema", "can_buy", span=5, max_gap_days=5, clip=None)
    assert sm_gap.filter(pl.col("symbol") == "SH600001").sort("trade_date")["z_ema"][1] == pytest.approx(-2.0)


def test_planted_exit_date_leak_fails() -> None:
    df = _synth_cal_panel(n_days=60, n_syms=35, seed=9)
    all_dates = sorted(df["trade_date"].unique().to_list())
    t_check = all_dates[30]
    s_edge = all_dates[24]  # 30 - 6 = 24
    late_ex = all_dates[35]

    df_a = df.with_columns(
        pl.when((pl.col("trade_date") == s_edge) & (pl.col("symbol") == "SH600001")).then(pl.lit(late_ex)).otherwise(pl.col("exit_date")).alias("exit_date"),
        pl.when((pl.col("trade_date") == s_edge) & (pl.col("symbol") == "SH600001")).then(pl.lit(5.0)).otherwise(pl.col("r_res")).alias("r_res"),
    )
    df_b = df_a.with_columns(
        pl.when((pl.col("trade_date") == s_edge) & (pl.col("symbol") == "SH600001")).then(pl.lit(-5.0)).otherwise(pl.col("r_res")).alias("r_res"),
    )

    def _run_cal(d: pl.DataFrame, enforce: bool) -> float:
        st = standardize_z_clipped_day(d, "z_raw", "z_std", "can_buy", clip=3.5)
        out = calibrate_mu_robust_causal(
            st,
            z_col="z_std",
            r_res_col="r_res",
            sigma_col="sigma_res_20d",
            exit_col="exit_date",
            target_type="y_huber",
            horizon=5,
            window_days=20,
            prior_window_days=40,
            purge_days=6,
            scale_mode="wstd",
            min_cs=15,
            enforce_exit_date=enforce,
        )
        return float(out.filter(pl.col("trade_date") == t_check)["cal_beta"][0])

    assert _run_cal(df_a, True) == _run_cal(df_b, True)

    # Disabling exit_date guard MUST leak!
    with pytest.raises(AssertionError):
        assert _run_cal(df_a, False) == _run_cal(df_b, False)


def test_purge_split_blocks_overlap_and_vault() -> None:
    folds = build_cn_annual_folds(allow_vault=False)
    assert len(folds) == 8
    assert folds[0].train_start == date(2015, 6, 1)
    assert folds[0].test_start == date(2017, 1, 1)
    assert folds[-1].test_end == date(2024, 6, 30)
    assert all(f.test_end < VAULT_START for f in folds)

    dates = _make_weekdays(date(2022, 12, 19), 20)
    split_start = dates[10]
    df = pl.DataFrame({
        "trade_date": dates[:10],
        "exit_date": [dates[i + 5] if i != 3 else dates[12] for i in range(10)],
    })
    purged = purge_split_df(df, split_start, dates, horizon=5)
    # Allowed trade_date <= dates[10 - 6 = 4], and i=3 excluded because exit_date=dates[12] >= split_start
    assert purged["trade_date"].to_list() == [dates[0], dates[1], dates[2], dates[4]]
    assert all(ex < split_start for ex in purged["exit_date"].to_list())
