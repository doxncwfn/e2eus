"""Strictly causal PIT universe hysteresis (60/80), delisting flags, and short-squeeze guard."""

from __future__ import annotations

import numpy as np
import polars as pl

from crypto.config import (
    ADV_WINDOW_BARS,
    BARS_PER_DAY,
    DELIST_GAP_DAYS,
    ENTRY_RANK,
    EXCLUDED_SYMBOLS,
    EXIT_ADV_USD,
    EXIT_RANK,
    MIN_ADV_USD,
    MIN_HISTORY_BARS,
    SQUEEZE_FUNDING_8H_MIN,
    SQUEEZE_RET_24H_MAX,
)


def clean_zombie_and_mark_segments(
    df_raw: pl.DataFrame,
    gap_bars: int = 3,
    delist_gap_days: int = DELIST_GAP_DAYS,
) -> pl.DataFrame:
    """Drop runs of >= gap_bars consecutive zero-volume zombie bars, mark terminal bars, and assign segment_id.

    A bar is marked ``is_terminal_bar=True`` when either:
      1. The next observed bar for that symbol is >= gap_bars * 8h later (delist / halt / re-list gap), OR
      2. It is the symbol's final bar and ends more than ``delist_gap_days`` before the dataset max timestamp.
    ``segment_id`` increments whenever ``prev_gap_h >= gap_bars * 8`` so re-listed symbols reset history cleanly.
    """
    if len(df_raw) == 0:
        return df_raw.with_columns(
            pl.lit(False).alias("is_terminal_bar"),
            pl.lit(0, dtype=pl.Int32).alias("segment_id"),
        )

    gap_hours = int(gap_bars) * 8
    max_global = df_raw["bar_open_ts"].max()

    ordered = df_raw.sort(["symbol", "bar_open_ts"])
    if "quote_volume" in ordered.columns:
        cleaned = (
            ordered.with_columns(
                (pl.col("quote_volume").is_null() | (pl.col("quote_volume") <= 0.0)).alias("__is_z__")
            )
            .with_columns(
                (
                    (pl.col("__is_z__") != pl.col("__is_z__").shift(1).over("symbol").fill_null(~pl.col("__is_z__")))
                    .cast(pl.Int32)
                    .cum_sum()
                    .over("symbol")
                ).alias("__z_run__")
            )
            # Strictly causal backward consecutive zero-volume count (never peeks ahead into future bars!)
            .with_columns(
                (pl.int_range(0, pl.len()).over(["symbol", "__z_run__"]) + 1).alias("__z_cum__")
            )
            .filter(~(pl.col("__is_z__") & (pl.col("__z_cum__") >= int(gap_bars))))
            .drop(["__is_z__", "__z_run__", "__z_cum__"])
        )
    else:
        cleaned = ordered

    if len(cleaned) == 0:
        return cleaned.with_columns(
            pl.lit(False).alias("is_terminal_bar"),
            pl.lit(0, dtype=pl.Int32).alias("segment_id"),
        )

    return (
        cleaned.sort(["symbol", "bar_open_ts"])
        .with_columns(
            (pl.col("bar_open_ts") - pl.col("bar_open_ts").shift(1).over("symbol")).dt.total_hours().alias("__prev_gap_h__"),
            (pl.col("bar_open_ts").shift(-1).over("symbol") - pl.col("bar_open_ts")).dt.total_hours().alias("__next_gap_h__"),
        )
        .with_columns(
            (
                (pl.col("__next_gap_h__").is_not_null() & (pl.col("__next_gap_h__") >= gap_hours))
                | (
                    pl.col("__next_gap_h__").is_null()
                    & ((pl.lit(max_global) - pl.col("bar_open_ts")).dt.total_days() > int(delist_gap_days))
                )
            ).alias("is_terminal_bar"),
            (
                (pl.col("__prev_gap_h__").is_not_null() & (pl.col("__prev_gap_h__") >= gap_hours))
                .cast(pl.Int32)
                .cum_sum()
                .over("symbol")
                .cast(pl.Int32)
            ).alias("segment_id"),
        )
        .drop(["__prev_gap_h__", "__next_gap_h__"])
    )


def mark_terminal_bars(df_raw: pl.DataFrame, gap_days: int = DELIST_GAP_DAYS, gap_bars: int = 3) -> pl.DataFrame:
    """Drop zero-volume zombie runs, flag delisted/halted terminal bars, and attach segment_id."""
    return clean_zombie_and_mark_segments(df_raw, gap_bars=gap_bars, delist_gap_days=gap_days)


def build_crypto_universe(
    df_raw: pl.DataFrame,
    min_history_bars: int = MIN_HISTORY_BARS,
    adv_window: int = ADV_WINDOW_BARS,
    entry_rank: int = ENTRY_RANK,
    exit_rank: int = EXIT_RANK,
    min_adv_usd: float = MIN_ADV_USD,
    exit_adv_usd: float = EXIT_ADV_USD,
    squeeze_ret_24h: float = SQUEEZE_RET_24H_MAX,
    squeeze_funding_8h: float = SQUEEZE_FUNDING_8H_MIN,
) -> pl.DataFrame:
    """Build strictly causal bar-by-bar PIT universe with liquidity hysteresis (60/80)."""
    has_seg = "segment_id" in df_raw.columns
    part_cols = ["symbol", "segment_id"] if has_seg else ["symbol"]
    base = (
        df_raw.filter(~pl.col("symbol").is_in(list(EXCLUDED_SYMBOLS)))
        .sort([*part_cols, "bar_open_ts"])
        .with_columns(
            pl.int_range(1, pl.len() + 1).over(part_cols).alias("hist_bars"),
            (
                pl.col("quote_volume")
                .rolling_median(window_size=adv_window, min_samples=min(adv_window, max(1, adv_window // 3)))
                .over(part_cols)
                * float(BARS_PER_DAY)
            ).alias("adv_usd_14d"),
            (pl.col("close") / pl.col("close").shift(1).over(part_cols) - 1.0).alias("ret_bar"),
            (pl.col("close") / pl.col("close").shift(3).over(part_cols) - 1.0).alias("ret_24h_raw"),
        )
        .with_columns(
            (
                (pl.col("hist_bars") >= int(min_history_bars))
                & pl.col("adv_usd_14d").is_not_null()
                & pl.col("adv_usd_14d").is_finite()
                & (pl.col("adv_usd_14d") >= float(exit_adv_usd))
                & pl.col("open").is_not_null()
                & (pl.col("open") > 0.0)
                & pl.col("close").is_not_null()
                & (pl.col("close") > 0.0)
            ).alias("liq_ok")
        )
    )

    # Rank liquid symbols by adv_usd_14d descending per bar (strictly causal)
    ranked = base.with_columns(
        pl.when(pl.col("liq_ok"))
        .then(pl.col("adv_usd_14d").rank(method="ordinal", descending=True).over(["bar_open_ts", "liq_ok"]))
        .otherwise(pl.lit(None, dtype=pl.UInt32))
        .alias("adv_rank")
    ).sort(["bar_open_ts", "symbol"])

    n = len(ranked)
    if n == 0:
        return ranked.with_columns(
            pl.lit(False).alias("in_universe"),
            pl.lit(False).alias("can_open"),
            pl.lit(False).alias("is_exiting"),
            pl.lit(False).alias("block_new_short"),
        )

    ts_arr = ranked["bar_open_ts"].to_numpy()
    sym_arr = ranked["symbol"].to_numpy()
    adv_arr = np.asarray(ranked["adv_usd_14d"].fill_null(0.0).to_numpy(), dtype=np.float64)
    rank_arr = np.asarray(ranked["adv_rank"].fill_null(999999).to_numpy(), dtype=np.int64)
    liq_arr = ranked["liq_ok"].fill_null(False).to_numpy().astype(bool, copy=False)

    in_univ = np.zeros(n, dtype=bool)
    is_exiting = np.zeros(n, dtype=bool)

    bounds = [0]
    if n > 1:
        bounds.extend((np.flatnonzero(ts_arr[1:] != ts_arr[:-1]) + 1).tolist())
    bounds.append(n)

    active: set[str] = set()
    for i in range(len(bounds) - 1):
        s, e = bounds[i], bounds[i + 1]
        next_active: set[str] = set()
        for j in range(s, e):
            sym = str(sym_arr[j])
            rk = int(rank_arr[j])
            adv = float(adv_arr[j])
            ok = bool(liq_arr[j])
            if sym in active:
                if ok and rk <= exit_rank and adv >= exit_adv_usd:
                    in_univ[j] = True
                    next_active.add(sym)
                else:
                    is_exiting[j] = True
            else:
                if ok and rk <= entry_rank and adv >= min_adv_usd:
                    in_univ[j] = True
                    next_active.add(sym)
        active = next_active

    fund_col = "funding_sum" if "funding_sum" in ranked.columns else None
    squeeze_expr = pl.col("ret_24h_raw").fill_null(0.0) > float(squeeze_ret_24h)
    if fund_col is not None:
        squeeze_expr = squeeze_expr | (pl.col(fund_col).fill_null(0.0) < float(squeeze_funding_8h))

    out = ranked.with_columns(
        pl.Series("in_universe", in_univ, dtype=pl.Boolean),
        pl.Series("is_exiting", is_exiting, dtype=pl.Boolean),
        squeeze_expr.alias("block_new_short"),
    ).with_columns(
        pl.col("in_universe").alias("can_open")
    )
    return out
