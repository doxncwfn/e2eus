"""Mandatory Phase 1 prefix-invariance (rtol=1e-12) & planted-leak CI tests for src/cn."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from cn.config import ALL_FEATURES
from cn.alpha.features import add_cross_sectional_gauss_rank, compute_cn_features
from cn.alpha.labels import compute_cn_exposures
from cn.data.universe import build_cn_universe


def _make_weekdays(start: date, n_days: int) -> list[date]:
    out: list[date] = []
    cur = start
    while len(out) < n_days:
        if cur.weekday() < 5:
            out.append(cur)
        cur += timedelta(days=1)
    return out


def _build_synth_cn_panel(n_days: int = 160, n_syms: int = 40, seed: int = 42) -> tuple[pl.DataFrame, pl.DataFrame]:
    rng = np.random.default_rng(seed)
    dates = _make_weekdays(date(2020, 6, 1), n_days)  # spans ChiNext 2020-08-24 reform!
    bench_rets = rng.normal(0.0003, 0.012, size=n_days)
    df_bench = pl.DataFrame({"trade_date": dates, "bench_ret": bench_rets.tolist()})

    rows: list[dict] = []
    for s in range(n_syms):
        if s < 15:
            sym = f"SH60{s:04d}"
        elif s < 30:
            sym = f"SZ300{s:03d}"  # ChiNext (crosses 2020-08-24)
        else:
            sym = f"SH688{s:03d}"  # STAR
        px = 20.0 * np.cumprod(1.0 + rng.normal(0.0002, 0.025, size=n_days))
        pre = np.concatenate(([20.0], px[:-1]))
        is_st_sym = 1 if s in (2, 18) else 0
        for i, d in enumerate(dates):
            susp = (s == 5 and 70 <= i <= 75) or (s == 22 and 110 <= i <= 112)
            c = float(px[i])
            p0 = float(pre[i])
            o = float(p0 * (1.0 + rng.normal(0.0, 0.006)))
            h = float(max(o, c) * (1.0 + rng.uniform(0.0, 0.02)))
            lo = float(min(o, c) * (1.0 - rng.uniform(0.0, 0.02)))
            if s == 7 and i == 80:
                c = round(p0 * 1.10, 2)  # limit-up day
                h = max(h, c)
            if s == 8 and i == 90:
                c = round(p0 * 0.90, 2)  # limit-down day
                lo = min(lo, c)
            vol = 0.0 if susp else float(rng.uniform(1e6, 5e6))
            amt = 0.0 if susp else float(vol * c)
            turn = 0.0 if susp else float(rng.uniform(0.5, 6.0))
            rows.append({
                "trade_date": d,
                "symbol": sym,
                "adj_open": o,
                "adj_high": h,
                "adj_low": lo,
                "adj_close": c,
                "adj_vwap": float(0.5 * (o + c)),
                "raw_open": o,
                "raw_high": h,
                "raw_low": lo,
                "raw_close": c,
                "raw_preclose": p0,
                "volume": vol,
                "amount_rmb": amt,
                "turn": turn,
                "float_mktcap": float(5e9 * rng.uniform(0.7, 1.3)) if not susp else np.nan,
                "tradestatus": 0 if susp else 1,
                "is_st": is_st_sym,
                "in_csi1000": True,
                "listing_days": 200 + i,
                "industry_l1": ["C", "J", "E", "I"][s % 4],
            })
    df_raw = pl.DataFrame(rows).sort(["trade_date", "symbol"])
    return df_raw, df_bench


def _run_cn_feature_pipeline(df_raw: pl.DataFrame, df_bench: pl.DataFrame) -> pl.DataFrame:
    u = build_cn_universe(df_raw, min_listing_days=60, min_adv_20_rmb=1e6)
    exp = compute_cn_exposures(u, df_bench=df_bench, beta_window=60, beta_min_obs=20, vol_60_window=40, vol_20_window=20)
    feat = compute_cn_features(exp)
    return add_cross_sectional_gauss_rank(feat, cols=ALL_FEATURES, mask_col="can_buy").sort(["trade_date", "symbol"])


def test_prefix_invariance_5_dates_all_36_features() -> None:
    df_full, df_bench = _build_synth_cn_panel(n_days=160, n_syms=40, seed=13)
    all_dates = sorted(df_full["trade_date"].unique().to_list())
    full_out = _run_cn_feature_pipeline(df_full, df_bench)

    check_cols = (
        *ALL_FEATURES,
        *(f"gr_{c}" for c in ALL_FEATURES),
        "beta_252d",
        "log_float_mktcap",
        "vol_60d",
        "vol_20d",
        "sigma_res_20d",
        "adv_20_rmb",
        "is_close_limit_up",
        "is_close_limit_down",
        "is_open_limit_up",
        "is_open_limit_down",
        "can_buy",
        "exit_only",
    )

    for idx in (60, 80, 100, 120, 140):
        t_star = all_dates[idx]
        trunc_raw = df_full.filter(pl.col("trade_date") <= t_star)
        trunc_bench = df_bench.filter(pl.col("trade_date") <= t_star)
        trunc_out = _run_cn_feature_pipeline(trunc_raw, trunc_bench)
        lhs = full_out.filter(pl.col("trade_date") <= t_star)
        rhs = trunc_out.filter(pl.col("trade_date") <= t_star)
        assert len(lhs) == len(rhs)
        for c in check_cols:
            if lhs.schema[c] == pl.Boolean:
                assert lhs[c].equals(rhs[c]), f"Exact bool mismatch in {c} at idx={idx}"
            else:
                np.testing.assert_allclose(
                    np.asarray(lhs[c].fill_null(np.nan).to_numpy(), dtype=np.float64),
                    np.asarray(rhs[c].fill_null(np.nan).to_numpy(), dtype=np.float64),
                    rtol=1e-12,
                    atol=1e-12,
                    equal_nan=True,
                    err_msg=f"Prefix-invariance violated in {c} at idx={idx}",
                )


def test_planted_feature_lookahead_fails() -> None:
    df_full, _ = _build_synth_cn_panel(n_days=60, n_syms=10, seed=5)
    all_dates = sorted(df_full["trade_date"].unique().to_list())
    t_star = all_dates[40]
    lf = (
        df_full.sort(["symbol", "trade_date"])
        .with_columns(pl.col("adj_close").shift(-1).over("symbol").alias("leaky"))
        .filter(pl.col("trade_date") <= t_star)
        .sort(["trade_date", "symbol"])
    )
    lt = (
        df_full.filter(pl.col("trade_date") <= t_star)
        .sort(["symbol", "trade_date"])
        .with_columns(pl.col("adj_close").shift(-1).over("symbol").alias("leaky"))
        .sort(["trade_date", "symbol"])
    )
    with pytest.raises(AssertionError):
        np.testing.assert_allclose(
            lf["leaky"].fill_null(np.nan).to_numpy(),
            lt["leaky"].fill_null(np.nan).to_numpy(),
            rtol=1e-12,
            atol=1e-12,
            equal_nan=True,
        )
