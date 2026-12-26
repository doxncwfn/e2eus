"""Strictly causal single-day 1m -> 5m intraday microstructure features for src/cn v2.0a."""

from __future__ import annotations

import numpy as np
import polars as pl

from cn.config import (
    INTRADAY_MA5_SOURCES,
    INTRADAY_RAW_FEATURES,
)

EMPTY_DAILY_SCHEMA: dict[str, pl.DataType] = {
    "symbol": pl.String,
    "trade_date": pl.Date,
    "n_5m_bars": pl.Int16,
    **{c: pl.Float64 for c in INTRADAY_RAW_FEATURES},
}


def _empty_daily_df() -> pl.DataFrame:
    return pl.DataFrame(schema=EMPTY_DAILY_SCHEMA)


def _compute_daily_features_from_5m(bars_5m: pl.DataFrame, day_aux: pl.DataFrame) -> pl.DataFrame:
    """Compute the 10 raw daily features strictly within each (symbol, date) group."""
    if len(bars_5m) == 0:
        return _empty_daily_df()

    ordered = bars_5m.sort(["symbol", "date", "bucket"])

    # Previous valid 5m close strictly within the same (symbol, date)
    ordered = ordered.with_columns(
        pl.col("close_b").shift(1).over(["symbol", "date"]).alias("prev_close_b"),
        pl.when(pl.col("close_b") > pl.col("open_b"))
        .then(pl.col("shares_b").cast(pl.Float64))
        .when(pl.col("close_b") < pl.col("open_b"))
        .then(-pl.col("shares_b").cast(pl.Float64))
        .otherwise(pl.lit(0.0))
        .alias("signed_vol_b"),
    ).with_columns(
        pl.when(
            pl.col("prev_close_b").is_not_null()
            & (pl.col("prev_close_b") > 0.0)
            & (pl.col("close_b") > 0.0)
        )
        .then((pl.col("close_b") / pl.col("prev_close_b")).log())
        .otherwise(pl.lit(None, dtype=pl.Float64))
        .alias("r_5m")
    ).with_columns(
        (pl.col("r_5m") * pl.col("r_5m")).alias("r_5m_sq"),
    )

    # Aggregate 5m statistics strictly per (symbol, date)
    agg = ordered.group_by(["symbol", "date"]).agg(
        pl.len().cast(pl.Int16).alias("n_5m_bars"),
        pl.col("open_b").first().alias("first_bar_open"),
        pl.col("close_b").filter(pl.col("bucket") <= 6).last().alias("close_b6"),
        pl.col("close_b").filter(pl.col("bucket") <= 42).last().alias("close_b42"),
        pl.col("close_b").filter((pl.col("bucket") >= 7) & (pl.col("bucket") <= 42)).last().alias("close_mid_end"),
        pl.col("close_b").filter(pl.col("bucket") >= 43).last().alias("close_last30_end"),
        pl.col("r_5m_sq").sum().alias("rv_sum_sq"),
        pl.col("r_5m_sq").max().alias("rv_max_sq"),
        pl.col("r_5m").count().alias("n_ret"),
        pl.col("r_5m").mean().alias("r_mean"),
        pl.col("r_5m").std(ddof=1).alias("r_std"),
        pl.col("r_5m").skew(bias=False).alias("r_skew_raw"),
        pl.col("shares_b").cast(pl.Float64).sum().alias("s_5m_day"),
        pl.col("shares_b").filter(pl.col("bucket") >= 25).cast(pl.Float64).sum().alias("s_pm"),
        pl.col("signed_vol_b").sum().alias("signed_vol_sum"),
        pl.col("shares_b").filter(pl.col("bucket") >= 43).cast(pl.Float64).sum().alias("s_last30"),
        pl.col("val_ok_b").filter(pl.col("bucket") >= 43).sum().alias("val_ok_last30"),
        pl.col("n_ok_b").filter(pl.col("bucket") >= 43).sum().alias("n_ok_last30"),
        pl.col("n_rows_b").filter(pl.col("bucket") >= 43).sum().alias("n_rows_last30"),
        pl.col("typ_val_b").filter(pl.col("bucket") >= 43).sum().alias("typ_val_last30"),
    )

    joined = agg.join(day_aux, on=["symbol", "date"], how="left")

    # Opening reference: 09:30 auction open if present & > 0, else first valid continuous bar open
    open_ref = pl.when(pl.col("open_0930").is_not_null() & (pl.col("open_0930") > 0.0)).then(
        pl.col("open_0930")
    ).otherwise(pl.col("first_bar_open"))

    s_day_eff = pl.when(pl.col("s_day_all").is_not_null() & (pl.col("s_day_all") > 0.0)).then(
        pl.col("s_day_all")
    ).otherwise(pl.col("s_5m_day"))

    vwap_last30 = pl.when(pl.col("s_last30") > 0.0).then(
        pl.when(pl.col("n_ok_last30") == pl.col("n_rows_last30"))
        .then(pl.col("val_ok_last30") / pl.col("s_last30"))
        .otherwise(pl.col("typ_val_last30") / pl.col("s_last30"))
    ).otherwise(pl.lit(None, dtype=pl.Float64))

    valid_day = pl.col("n_5m_bars") >= 12

    out = joined.with_columns(
        open_ref.alias("__open_ref__"),
        s_day_eff.alias("__s_day__"),
        vwap_last30.alias("__vwap_last30__"),
    ).select(
        pl.col("symbol"),
        pl.col("date").alias("trade_date"),
        pl.col("n_5m_bars"),
        pl.when(valid_day & (pl.col("__open_ref__") > 0.0) & pl.col("close_b6").is_not_null())
        .then(pl.col("close_b6") / pl.col("__open_ref__") - 1.0)
        .otherwise(pl.lit(None, dtype=pl.Float64))
        .alias("open_30m_ret"),
        pl.when(valid_day & pl.col("close_last30_end").is_not_null() & (pl.col("close_b42") > 0.0))
        .then(pl.col("close_last30_end") / pl.col("close_b42") - 1.0)
        .otherwise(pl.lit(None, dtype=pl.Float64))
        .alias("close_30m_ret"),
        pl.when(valid_day & pl.col("close_mid_end").is_not_null() & (pl.col("close_b6") > 0.0))
        .then(pl.col("close_mid_end") / pl.col("close_b6") - 1.0)
        .otherwise(pl.lit(None, dtype=pl.Float64))
        .alias("midday_ret"),
        pl.when(valid_day & (pl.col("n_ret") >= 1) & pl.col("rv_sum_sq").is_not_null())
        .then(pl.col("rv_sum_sq").sqrt())
        .otherwise(pl.lit(None, dtype=pl.Float64))
        .alias("intraday_rv_5m"),
        pl.when(valid_day & (pl.col("n_ret") >= 1) & pl.col("rv_sum_sq").is_not_null())
        .then(pl.col("rv_max_sq") / (pl.col("rv_sum_sq") + 1e-12))
        .otherwise(pl.lit(None, dtype=pl.Float64))
        .alias("intraday_rv_jump"),
        pl.when(valid_day & (pl.col("__s_day__") > 0.0))
        .then(pl.col("shares_first30m").fill_null(0.0) / (pl.col("__s_day__") + 1e-12))
        .otherwise(pl.lit(None, dtype=pl.Float64))
        .alias("first_30m_vol_share"),
        pl.when(valid_day & (pl.col("__s_day__") > 0.0))
        .then(pl.col("s_pm").fill_null(0.0) / (pl.col("__s_day__") + 1e-12))
        .otherwise(pl.lit(None, dtype=pl.Float64))
        .alias("afternoon_vol_share"),
        pl.when(valid_day & (pl.col("n_ret") >= 3))
        .then(
            pl.when(pl.col("r_std").is_not_null() & (pl.col("r_std") >= 1e-12))
            .then(pl.col("r_skew_raw"))
            .otherwise(pl.lit(0.0))
        )
        .otherwise(pl.lit(None, dtype=pl.Float64))
        .alias("vwap_skew_5m"),
        pl.when(valid_day & (pl.col("s_5m_day") > 0.0))
        .then(pl.col("signed_vol_sum") / (pl.col("s_5m_day") + 1e-12))
        .otherwise(pl.lit(None, dtype=pl.Float64))
        .alias("signed_vol_imb_5m"),
        pl.when(valid_day & pl.col("close_last30_end").is_not_null() & (pl.col("__vwap_last30__") > 0.0))
        .then(pl.col("close_last30_end") / pl.col("__vwap_last30__") - 1.0)
        .otherwise(pl.lit(None, dtype=pl.Float64))
        .alias("close_to_vwap_last30m"),
    )

    # Sanitize non-finite values -> null
    clean_exprs = [
        pl.when(pl.col(c).is_finite()).then(pl.col(c)).otherwise(pl.lit(None, dtype=pl.Float64)).alias(c)
        for c in INTRADAY_RAW_FEATURES
    ]
    return out.with_columns(clean_exprs).sort(["symbol", "trade_date"])


def aggregate_1m_to_daily_5m_features(df_1m: pl.DataFrame) -> pl.DataFrame:
    """Aggregate raw dwjoeikr 1-minute bars into strictly single-day 5m microstructure features.

    All operations are strictly confined within (symbol, date), so no future bar can leak into day t.
    """
    if len(df_1m) == 0:
        return _empty_daily_df()

    base = df_1m.filter(
        (pl.col("minute") >= 570) & (pl.col("minute") <= 900)
    ).with_columns(
        (pl.col("open").cast(pl.Float64) / 100.0).alias("open_rmb"),
        (pl.col("high").cast(pl.Float64) / 100.0).alias("high_rmb"),
        (pl.col("low").cast(pl.Float64) / 100.0).alias("low_rmb"),
        (pl.col("close").cast(pl.Float64) / 100.0).alias("close_rmb"),
        pl.col("shares").fill_null(0).cast(pl.Float64).alias("shares_f"),
        pl.col("flags").fill_null(0).cast(pl.UInt8).alias("flags_u8"),
    )

    if len(base) == 0:
        return _empty_daily_df()

    # Daily auxiliary stats from 1m bars: 09:30 auction open, first 30m shares, total session shares
    day_aux = base.group_by(["symbol", "date"]).agg(
        pl.col("open_rmb")
        .filter((pl.col("minute") == 570) & (pl.col("open_rmb") > 0.0))
        .first()
        .alias("open_0930"),
        pl.col("shares_f")
        .filter((pl.col("minute") >= 570) & (pl.col("minute") <= 600) & (pl.col("shares_f") > 0.0))
        .sum()
        .alias("shares_first30m"),
        pl.col("shares_f")
        .filter(pl.col("shares_f") > 0.0)
        .sum()
        .alias("s_day_all"),
    )

    # Continuous trading bars (morning 09:31..11:30 -> buckets 1..24; afternoon 13:01..15:00 -> 25..48)
    cont = base.filter(
        (((pl.col("minute") >= 571) & (pl.col("minute") <= 690))
         | ((pl.col("minute") >= 781) & (pl.col("minute") <= 900)))
        & (pl.col("shares_f") > 0.0)
        & (pl.col("close_rmb") > 0.0)
        & (pl.col("open_rmb") > 0.0)
    )

    if len(cont) == 0:
        return _empty_daily_df()

    cont = cont.with_columns(
        pl.when(pl.col("minute") <= 690)
        .then(((pl.col("minute") - 571) // 5) + 1)
        .otherwise(((pl.col("minute") - 781) // 5) + 25)
        .cast(pl.Int16)
        .alias("bucket"),
        (
            ((pl.col("flags_u8") & 18) == 0)
            & pl.col("value_fen").is_not_null()
            & (pl.col("value_fen") > 0)
        ).alias("val_is_ok"),
        (((pl.col("high_rmb") + pl.col("low_rmb") + pl.col("close_rmb")) / 3.0) * pl.col("shares_f")).alias("typ_val"),
    ).with_columns(
        pl.when(pl.col("val_is_ok"))
        .then(pl.col("value_fen").cast(pl.Float64) / 100.0)
        .otherwise(pl.lit(0.0))
        .alias("val_ok_rmb"),
        pl.col("val_is_ok").cast(pl.Int32).alias("n_ok_row"),
    ).sort(["symbol", "date", "minute"])

    bars_5m = cont.group_by(["symbol", "date", "bucket"]).agg(
        pl.col("open_rmb").first().alias("open_b"),
        pl.col("high_rmb").max().alias("high_b"),
        pl.col("low_rmb").min().alias("low_b"),
        pl.col("close_rmb").last().alias("close_b"),
        pl.col("shares_f").sum().alias("shares_b"),
        pl.col("val_ok_rmb").sum().alias("val_ok_b"),
        pl.col("n_ok_row").sum().alias("n_ok_b"),
        pl.len().cast(pl.Int32).alias("n_rows_b"),
        pl.col("typ_val").sum().alias("typ_val_b"),
    )

    return _compute_daily_features_from_5m(bars_5m, day_aux)


def add_intraday_causal_ma5(df_daily: pl.DataFrame) -> pl.DataFrame:
    """Append strictly causal 5-trading-day rolling means on the 5 pre-registered noisy intraday ratios."""
    if len(df_daily) == 0:
        return df_daily.with_columns([
            pl.lit(None, dtype=pl.Float64).alias(f"{c}_ma5") for c in INTRADAY_MA5_SOURCES
        ])

    ordered = df_daily.sort(["symbol", "trade_date"])
    ma_exprs = [
        pl.col(c).rolling_mean(window_size=5, min_samples=3).over("symbol").alias(f"{c}_ma5")
        for c in INTRADAY_MA5_SOURCES
    ]
    out = ordered.with_columns(ma_exprs)
    # Guard against NaN -> null
    clean_exprs = [
        pl.when(pl.col(f"{c}_ma5").is_finite())
        .then(pl.col(f"{c}_ma5"))
        .otherwise(pl.lit(None, dtype=pl.Float64))
        .alias(f"{c}_ma5")
        for c in INTRADAY_MA5_SOURCES
    ]
    return out.with_columns(clean_exprs).sort(["symbol", "trade_date"])
