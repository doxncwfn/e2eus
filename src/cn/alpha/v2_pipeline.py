"""Flag-gated v2.0a pipeline helpers: Track 1a-Lite overlay, Track 2 intraday features, Multi-Horizon blends."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import norm, rankdata

from cn.alpha.calibration import standardize_z_clipped_day
from cn.config import (
    INTRADAY_5M_PATH,
    INTRADAY_FEATURES,
    VALUATION_PIT_PATH,
)
from cn.alpha.signals import CnFold, build_cn_annual_folds


def build_all_11_folds(max_vault_dt: date) -> list[CnFold]:
    """Return Folds 0..7 (Dev: 2017-01..2024-06) + Folds 8..10 (Contaminated Dev: 2024-07..max_vault_dt)."""
    dev_folds = build_cn_annual_folds(allow_vault=False)
    contam_folds = [
        CnFold(8, date(2018, 1, 1), date(2022, 12, 31), date(2023, 1, 1), date(2023, 12, 31), date(2024, 7, 1), date(2024, 12, 31)),
        CnFold(9, date(2019, 1, 1), date(2023, 12, 31), date(2024, 1, 1), date(2024, 12, 31), date(2025, 1, 1), date(2025, 12, 31)),
        CnFold(10, date(2020, 1, 1), date(2024, 12, 31), date(2025, 1, 1), date(2025, 12, 31), date(2026, 1, 1), max_vault_dt),
    ]
    return dev_folds + contam_folds


def apply_track1a_lite_overlay(
    df_raw: pl.DataFrame,
    val_path: Path | None = VALUATION_PIT_PATH,
    df_val: pl.DataFrame | None = None,
    use_true_turn: bool = False,
) -> pl.DataFrame:
    """Overlay CryUshio daily PIT ``is_st``, ``circ_mv``, and optional ``turn`` strictly causally.

    Applies max-1-trading-day causal forward-fill per symbol (handles the 2026-12-21 tail cleanly).
    Falls back to existing ``bench_weight`` size proxy when ``circ_mv`` is missing or non-positive.
    """
    if df_val is None:
        if val_path is None or not Path(val_path).exists():
            raise FileNotFoundError(f"CryUshio valuation cache missing: {val_path}")
        df_val = pl.read_parquet(val_path, columns=["symbol", "trade_date", "is_st", "circ_mv", "turn"])
    else:
        df_val = df_val.select(["symbol", "trade_date", "is_st", "circ_mv", "turn"])

    # Rename incoming valuation columns cleanly to avoid collisions
    v_ren = df_val.rename({
        "is_st": "__v_is_st__",
        "circ_mv": "__v_circ_mv__",
        "turn": "__v_turn__",
    }).unique(subset=["symbol", "trade_date"], keep="last")

    joined = (
        df_raw.join(v_ren, on=["symbol", "trade_date"], how="left")
        .sort(["symbol", "trade_date"])
        .with_columns(
            # Strictly causal carry-forward for is_st so truncated ST delisters never silently reset to 0
            pl.col("__v_is_st__").forward_fill().over("symbol").alias("__st_ff__"),
            # Strictly causal max-1-trading-day carry-forward per symbol for circ_mv & turn
            pl.coalesce([
                pl.when(pl.col("__v_circ_mv__").is_finite() & (pl.col("__v_circ_mv__") > 0.0))
                .then(pl.col("__v_circ_mv__"))
                .otherwise(pl.lit(None, dtype=pl.Float64)),
                pl.when(
                    pl.col("__v_circ_mv__").shift(1).over("symbol").is_finite()
                    & (pl.col("__v_circ_mv__").shift(1).over("symbol") > 0.0)
                )
                .then(pl.col("__v_circ_mv__").shift(1).over("symbol"))
                .otherwise(pl.lit(None, dtype=pl.Float64)),
            ]).alias("__cmv_ff__"),
            pl.coalesce([
                pl.when(pl.col("__v_turn__").is_finite() & (pl.col("__v_turn__") >= 0.0))
                .then(pl.col("__v_turn__"))
                .otherwise(pl.lit(None, dtype=pl.Float64)),
                pl.when(
                    pl.col("__v_turn__").shift(1).over("symbol").is_finite()
                    & (pl.col("__v_turn__").shift(1).over("symbol") >= 0.0)
                )
                .then(pl.col("__v_turn__").shift(1).over("symbol"))
                .otherwise(pl.lit(None, dtype=pl.Float64)),
            ]).alias("__turn_ff__"),
        )
    )

    # Scale-consistent causal fallback: convert bench_weight to RMB using same-date median(circ_mv / bench_weight)
    # on valid in_csi1000 rows. Never fall back to raw Qlib bench_weight proxy (~1e-3 vs ~1e10 RMB = 1.7e13 cliff!).
    drop_cols = ["__v_is_st__", "__v_circ_mv__", "__v_turn__", "__st_ff__", "__cmv_ff__", "__turn_ff__"]
    if "bench_weight" in joined.columns:
        ratio_expr = (
            pl.when(
                pl.col("__cmv_ff__").is_not_null()
                & (pl.col("__cmv_ff__") > 0.0)
                & pl.col("bench_weight").is_not_null()
                & (pl.col("bench_weight") > 0.0)
            )
            .then(pl.col("__cmv_ff__") / pl.col("bench_weight"))
            .otherwise(pl.lit(None, dtype=pl.Float64))
        )
        if "in_csi1000" in joined.columns:
            ratio_expr = pl.when(pl.col("in_csi1000").fill_null(False)).then(ratio_expr).otherwise(pl.lit(None, dtype=pl.Float64))
        day_scale = (
            joined.with_columns(ratio_expr.alias("__tot_mv_est__"))
            .group_by("trade_date")
            .agg(pl.col("__tot_mv_est__").median().alias("__day_mv_scale__"))
            .sort("trade_date")
            .with_columns(pl.col("__day_mv_scale__").forward_fill())
        )
        joined = joined.join(day_scale, on="trade_date", how="left")
        drop_cols.append("__day_mv_scale__")
        fallback_mv = (
            pl.when(
                pl.col("__day_mv_scale__").is_not_null()
                & (pl.col("__day_mv_scale__") > 0.0)
                & pl.col("bench_weight").is_not_null()
                & (pl.col("bench_weight") > 0.0)
            )
            .then(pl.col("bench_weight") * pl.col("__day_mv_scale__"))
            .otherwise(pl.lit(None, dtype=pl.Float64))
        )
    else:
        fallback_mv = pl.lit(None, dtype=pl.Float64)

    rmb_mv_expr = (
        pl.when(pl.col("__cmv_ff__").is_not_null() & (pl.col("__cmv_ff__") >= 1e7))
        .then(pl.col("__cmv_ff__"))
        .otherwise(fallback_mv)
    )
    updates: list[pl.Expr] = [
        pl.col("__st_ff__").fill_null(0).cast(pl.Int8).alias("is_st"),
        pl.when(pl.col("__cmv_ff__").is_not_null() & (pl.col("__cmv_ff__") > 0.0))
        .then(pl.col("__cmv_ff__"))
        .otherwise(fallback_mv)
        .alias("float_mktcap"),
    ]
    if use_true_turn:
        # Scale-matched fallback (amount_rmb / float_mktcap_rmb) or NaN; NEVER fall back to unscaled 43.9x Qlib turn
        has_amt = "amount_rmb" in joined.columns
        has_ts = "tradestatus" in joined.columns
        if has_amt:
            ts_ok = (pl.col("tradestatus") == 1) if has_ts else pl.lit(True)
            scale_matched_turn = (
                pl.when(
                    ts_ok
                    & pl.col("amount_rmb").is_not_null()
                    & (pl.col("amount_rmb") > 0.0)
                    & rmb_mv_expr.is_not_null()
                    & (rmb_mv_expr >= 1e7)
                )
                .then(pl.col("amount_rmb") / rmb_mv_expr)
                .otherwise(pl.lit(None, dtype=pl.Float64))
            )
        else:
            scale_matched_turn = pl.lit(None, dtype=pl.Float64)
        updates.append(
            pl.when(pl.col("__turn_ff__").is_not_null())
            .then(pl.col("__turn_ff__"))
            .otherwise(scale_matched_turn)
            .alias("turn")
        )

    return (
        joined.with_columns(updates)
        .drop(drop_cols)
        .sort(["symbol", "trade_date"])
    )


def _winsorize_z_qr_day(
    vals: np.ndarray,
    log_sz: np.ndarray,
    beta: np.ndarray,
    mask: np.ndarray,
    min_cs: int = 30,
) -> tuple[np.ndarray, np.ndarray]:
    """Cross-sectional [1%, 99%] winsorize -> z-std -> non-singular QR residualize vs [1, log_sz, beta] -> GaussRank."""
    n = len(vals)
    z_out = np.full(n, np.nan, dtype=np.float64)
    gr_out = np.full(n, np.nan, dtype=np.float64)

    ok_raw = mask & np.isfinite(vals)
    if int(np.sum(ok_raw)) < min_cs:
        return z_out, gr_out

    v_ref = vals[ok_raw]
    lo, hi = float(np.quantile(v_ref, 0.01)), float(np.quantile(v_ref, 0.99))
    vc = np.clip(v_ref, lo, hi)
    sd = float(np.std(vc, ddof=0))
    if sd <= 1e-12:
        return z_out, gr_out
    vz = (vc - float(np.mean(vc))) / sd

    # Build style design matrix [1, z(log_sz), z(beta)] over valid rows (zero-fill missing style)
    m_idx = np.flatnonzero(ok_raw)
    cols = [np.ones(len(m_idx), dtype=np.float64)]
    for arr in (log_sz[m_idx], beta[m_idx]):
        ok_s = np.isfinite(arr)
        if int(np.sum(ok_s)) >= 10:
            s_sd = float(np.std(arr[ok_s], ddof=0))
            if s_sd > 1e-12:
                sc = np.zeros(len(m_idx), dtype=np.float64)
                sc[ok_s] = np.clip((arr[ok_s] - float(np.mean(arr[ok_s]))) / s_sd, -5.0, 5.0)
                cols.append(sc)
    x_mat = np.column_stack(cols)
    q_mat, _ = np.linalg.qr(x_mat, mode="reduced")
    resid = vz - q_mat @ (q_mat.T @ vz)

    r_sd = float(np.std(resid, ddof=0))
    if r_sd > 1e-12:
        r_std = np.clip((resid - float(np.mean(resid))) / r_sd, -5.0, 5.0)
        z_out[m_idx] = r_std
        ranks = rankdata(r_std, method="average")
        u = np.clip(ranks / (float(len(r_std)) + 1.0), 1e-6, 1.0 - 1e-6)
        gr_out[m_idx] = norm.ppf(u)

    return z_out, gr_out


def attach_intraday_features_causal(
    df_feat: pl.DataFrame,
    intra_path: Path | None = INTRADAY_5M_PATH,
    df_intra: pl.DataFrame | None = None,
    feature_cols: tuple[str, ...] = INTRADAY_FEATURES,
    min_cs: int = 30,
) -> tuple[pl.DataFrame, tuple[str, ...]]:
    """Join intraday 5m features and apply per-date winsorize + z-std + QR residualization + GaussRank.

    Returns ``(df_with_features, intraday_z_col_names)`` where raw columns are overwritten with their
    QR-residualized z-scores and ``gr_<col>`` holds the corresponding cross-sectional GaussRank.
    """
    if df_intra is None:
        if intra_path is None or not Path(intra_path).exists():
            raise FileNotFoundError(f"Intraday 5m cache missing: {intra_path}")
        df_intra = pl.read_parquet(intra_path, columns=["symbol", "trade_date", *feature_cols])
    else:
        df_intra = df_intra.select(["symbol", "trade_date", *feature_cols])

    df_intra = df_intra.unique(subset=["symbol", "trade_date"], keep="last")
    # Drop any pre-existing intraday columns to make call idempotent
    drop_existing = [c for c in feature_cols if c in df_feat.columns] + [f"gr_{c}" for c in feature_cols if f"gr_{c}" in df_feat.columns]
    base = df_feat.drop(drop_existing) if drop_existing else df_feat
    ordered = base.join(df_intra, on=["symbol", "trade_date"], how="left").sort(["trade_date", "symbol"])

    n = len(ordered)
    if n == 0:
        empty_exprs = [pl.lit(None, dtype=pl.Float64).alias(c) for c in feature_cols] + [
            pl.lit(None, dtype=pl.Float64).alias(f"gr_{c}") for c in feature_cols
        ]
        return ordered.with_columns(empty_exprs), feature_cols

    dt_int = ordered["trade_date"].to_physical().to_numpy().astype(np.int32, copy=False)
    mask = ordered["in_csi1000"].fill_null(False).to_numpy().astype(bool, copy=False)
    log_sz = (
        np.asarray(ordered["log_float_mktcap"].fill_null(np.nan).to_numpy(), dtype=np.float64)
        if "log_float_mktcap" in ordered.columns
        else np.full(n, np.nan, dtype=np.float64)
    )
    beta = (
        np.asarray(ordered["beta_252d"].fill_null(np.nan).to_numpy(), dtype=np.float64)
        if "beta_252d" in ordered.columns
        else np.full(n, np.nan, dtype=np.float64)
    )

    bounds = [0]
    if n > 1:
        bounds.extend((np.flatnonzero(dt_int[1:] != dt_int[:-1]) + 1).tolist())
    bounds.append(n)

    out_series: list[pl.Series] = []
    for c in feature_cols:
        raw_arr = np.asarray(ordered[c].fill_null(np.nan).to_numpy(), dtype=np.float64)
        z_arr = np.full(n, np.nan, dtype=np.float64)
        gr_arr = np.full(n, np.nan, dtype=np.float64)
        for bi in range(len(bounds) - 1):
            s, e = bounds[bi], bounds[bi + 1]
            zd, grd = _winsorize_z_qr_day(raw_arr[s:e], log_sz[s:e], beta[s:e], mask[s:e], min_cs=min_cs)
            z_arr[s:e] = zd
            gr_arr[s:e] = grd
        out_series.append(pl.Series(c, z_arr, dtype=pl.Float64).fill_nan(None))
        out_series.append(pl.Series(f"gr_{c}", gr_arr, dtype=pl.Float64).fill_nan(None))

    return ordered.with_columns(out_series), feature_cols


def build_multi_horizon_blends(
    oof_h5: pl.DataFrame,
    oof_h10: pl.DataFrame,
    oof_h20: pl.DataFrame,
) -> pl.DataFrame:
    """Build the 2 pre-registered multi-horizon blends (mh_eq & mh_5_10_20) on daily standardized scores."""
    base = (
        oof_h5.select(["trade_date", "symbol", "can_buy", "r_res", "sigma_res_20d", "exit_date", pl.col("z_raw").alias("z_raw_5")])
        .join(oof_h10.select(["trade_date", "symbol", pl.col("z_raw").alias("z_raw_10")]), on=["trade_date", "symbol"], how="left")
        .join(oof_h20.select(["trade_date", "symbol", pl.col("z_raw").alias("z_raw_20")]), on=["trade_date", "symbol"], how="left")
    )
    b1 = standardize_z_clipped_day(base, "z_raw_5", "z_h5", "can_buy", clip=3.5)
    b2 = standardize_z_clipped_day(b1, "z_raw_10", "z_h10", "can_buy", clip=3.5)
    b3 = standardize_z_clipped_day(b2, "z_raw_20", "z_h20", "can_buy", clip=3.5)
    b4 = b3.with_columns(
        ((pl.col("z_h5") + pl.col("z_h10") + pl.col("z_h20")) / 3.0).alias("__mh_eq__"),
        (0.50 * pl.col("z_h5") + 0.30 * pl.col("z_h10") + 0.20 * pl.col("z_h20")).alias("__mh_5_10_20__"),
    )
    b5 = standardize_z_clipped_day(b4, "__mh_eq__", "z_mh_eq", "can_buy", clip=3.5)
    b6 = standardize_z_clipped_day(b5, "__mh_5_10_20__", "z_mh_5_10_20", "can_buy", clip=3.5)
    return b6.drop(["__mh_eq__", "__mh_5_10_20__"]).sort(["trade_date", "symbol"])
