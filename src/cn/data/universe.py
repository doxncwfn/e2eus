"""Strictly causal PIT universe, board/date-aware price limits, and suspension hygiene for src/cn."""

from __future__ import annotations

import polars as pl

from cn.config import (
    CHINEXT_REFORM_DATE,
    DELIST_GAP_DAYS,
    MIN_ADV_20_RMB,
    MIN_LISTING_DAYS,
)


def _round_half_up_2(expr: pl.Expr) -> pl.Expr:
    """Exact tick rounding to 0.01 RMB using round-half-up."""
    return ((expr * 100.0 + 0.5 + 1e-12).floor() / 100.0)


def compute_price_limits(df: pl.DataFrame) -> pl.DataFrame:
    """Compute exact board- & date-aware A-share price limits (Main ±10%/±5% ST, ChiNext ±10%/±20%, STAR ±20%)."""
    is_star = pl.col("symbol").str.starts_with("SH688")
    is_chinext = pl.col("symbol").str.starts_with("SZ300") | pl.col("symbol").str.starts_with("SZ301")
    is_st_eff = pl.col("is_st").fill_null(0).cast(pl.Int8) == 1

    limit_pct = (
        pl.when(is_star)
        .then(pl.lit(0.20))
        .when(is_chinext & (pl.col("trade_date") >= pl.lit(CHINEXT_REFORM_DATE)))
        .then(pl.lit(0.20))
        .when(is_st_eff)
        .then(pl.lit(0.05))
        .otherwise(pl.lit(0.10))
        .cast(pl.Float64)
    )

    has_pre = pl.col("raw_preclose").is_not_null() & pl.col("raw_preclose").is_finite() & (pl.col("raw_preclose") > 0.0)
    return df.with_columns(limit_pct.alias("limit_pct")).with_columns(
        pl.when(has_pre)
        .then(_round_half_up_2(pl.col("raw_preclose") * (1.0 + pl.col("limit_pct"))))
        .otherwise(pl.lit(None, dtype=pl.Float64))
        .alias("up_limit_px"),
        pl.when(has_pre)
        .then(_round_half_up_2(pl.col("raw_preclose") * (1.0 - pl.col("limit_pct"))))
        .otherwise(pl.lit(None, dtype=pl.Float64))
        .alias("down_limit_px"),
    )


def build_cn_universe(
    df_raw: pl.DataFrame,
    min_listing_days: int = MIN_LISTING_DAYS,
    min_adv_20_rmb: float = MIN_ADV_20_RMB,
    delist_gap_days: int = DELIST_GAP_DAYS,
) -> pl.DataFrame:
    """Apply BJ exclusion, suspensions, board/date-aware limits, and causal close-t ``can_buy`` mask."""
    if len(df_raw) == 0:
        return df_raw

    # Exclude Beijing Stock Exchange tickers
    filtered = df_raw.filter(~pl.col("symbol").str.starts_with("BJ")).sort(["symbol", "trade_date"])

    # Ensure raw_preclose fallback if missing
    if "raw_preclose" not in filtered.columns:
        filtered = filtered.with_columns(
            pl.col("raw_close").shift(1).over("symbol").alias("raw_preclose")
        )
    else:
        filtered = filtered.with_columns(
            pl.when(pl.col("raw_preclose").is_not_null() & (pl.col("raw_preclose") > 0.0))
            .then(pl.col("raw_preclose"))
            .otherwise(pl.col("raw_close").shift(1).over("symbol"))
            .alias("raw_preclose")
        )

    # Ensure optional columns exist cleanly
    if "is_st" not in filtered.columns:
        filtered = filtered.with_columns(pl.lit(0, dtype=pl.Int8).alias("is_st"))
    if "tradestatus" not in filtered.columns:
        filtered = filtered.with_columns(pl.lit(1, dtype=pl.Int8).alias("tradestatus"))
    if "in_csi1000" not in filtered.columns:
        filtered = filtered.with_columns(pl.lit(True).alias("in_csi1000"))

    with_lim = compute_price_limits(filtered)

    is_susp = (
        (pl.col("tradestatus").fill_null(1).cast(pl.Int8) == 0)
        | pl.col("volume").is_null()
        | (~pl.col("volume").is_finite())
        | (pl.col("volume") <= 0.0)
        | pl.col("amount_rmb").is_null()
        | (~pl.col("amount_rmb").is_finite())
        | (pl.col("amount_rmb") <= 0.0)
    )

    has_listing = "listing_days" in with_lim.columns
    max_global_dt = with_lim["trade_date"].max()

    out = with_lim.with_columns(is_susp.alias("is_suspended")).with_columns(
        (
            (~pl.col("is_suspended"))
            & pl.col("up_limit_px").is_not_null()
            & pl.col("raw_close").is_not_null()
            & (pl.col("raw_close") >= pl.col("up_limit_px") - 1e-4)
        ).alias("is_close_limit_up"),
        (
            (~pl.col("is_suspended"))
            & pl.col("down_limit_px").is_not_null()
            & pl.col("raw_close").is_not_null()
            & (pl.col("raw_close") <= pl.col("down_limit_px") + 1e-4)
        ).alias("is_close_limit_down"),
        (
            (~pl.col("is_suspended"))
            & pl.col("up_limit_px").is_not_null()
            & pl.col("raw_open").is_not_null()
            & (pl.col("raw_open") >= pl.col("up_limit_px") - 1e-4)
        ).alias("is_open_limit_up"),
        (
            (~pl.col("is_suspended"))
            & pl.col("down_limit_px").is_not_null()
            & pl.col("raw_open").is_not_null()
            & (pl.col("raw_open") <= pl.col("down_limit_px") + 1e-4)
        ).alias("is_open_limit_down"),
        (
            pl.when(~pl.col("is_suspended"))
            .then(pl.col("amount_rmb"))
            .otherwise(pl.lit(None, dtype=pl.Float64))
            .rolling_median(window_size=20, min_samples=5)
            .over("symbol")
            .alias("adv_20_rmb")
        ),
        (
            pl.col("listing_days")
            if has_listing
            else pl.int_range(1, pl.len() + 1).over("symbol").cast(pl.Int32)
        ).alias("listing_days"),
        # Backtest/label hygiene flag only (NEVER used as a feature in can_buy)
        (
            (pl.col("trade_date") == pl.col("trade_date").max().over("symbol"))
            & ((pl.lit(max_global_dt) - pl.col("trade_date")).dt.total_days() > int(delist_gap_days))
        ).alias("is_terminal_day"),
    )

    is_st_eff = pl.col("is_st").fill_null(0).cast(pl.Int8) == 1
    in_idx = pl.col("in_csi1000").fill_null(False)
    adv_ok = pl.col("adv_20_rmb").is_not_null() & (pl.col("adv_20_rmb") >= float(min_adv_20_rmb))

    out = out.with_columns(
        (
            in_idx
            & (~is_st_eff)
            & (~pl.col("is_suspended"))
            & (pl.col("listing_days") >= int(min_listing_days))
            & adv_ok
            & (~pl.col("is_close_limit_up"))
        ).alias("can_buy"),
        ((~in_idx) | is_st_eff | (~adv_ok)).alias("exit_only"),
    )

    return out.sort(["trade_date", "symbol"])
