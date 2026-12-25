"""41 strictly causal cross-sectional features across 5 orthogonal families for Binance USD-M Perps."""

from __future__ import annotations

import numpy as np
import polars as pl
from scipy.stats import norm, rankdata

from crypto.config import ALL_FEATURES


def compute_crypto_features(df_exp: pl.DataFrame) -> pl.DataFrame:
    """Compute all 41 strictly causal features (<= bar_close_ts t) without any future leakage."""
    has_oi = "oi_usd" in df_exp.columns
    if not has_oi:
        df_exp = df_exp.with_columns(
            pl.lit(None, dtype=pl.Float64).alias("oi_usd"),
            pl.lit(None, dtype=pl.Float64).alias("top_pos_ls"),
            pl.lit(None, dtype=pl.Float64).alias("global_acct_ls"),
            pl.lit(None, dtype=pl.Float64).alias("taker_ls_ratio"),
        )

    part_cols = ["symbol", "segment_id"] if "segment_id" in df_exp.columns else ["symbol"]
    base = (
        df_exp.sort([*part_cols, "bar_open_ts"])
        .with_columns(
            pl.col("funding_sum").fill_null(0.0).alias("__f__"),
            pl.col("funding_count").fill_null(0).cast(pl.Float64).alias("__fc__"),
            pl.col("premium_mean").fill_null(pl.col("premium_close")).alias("__pm__"),
            (pl.col("close") / pl.col("close").shift(1).over(part_cols) - 1.0).alias("__r1__"),
            (pl.col("close") / pl.col("close").shift(3).over(part_cols) - 1.0).alias("__r3__"),
            (pl.col("close") / pl.col("close").shift(9).over(part_cols) - 1.0).alias("__r9__"),
            (pl.col("close") / pl.col("close").shift(21).over(part_cols) - 1.0).alias("__r21__"),
            (pl.col("close") / pl.col("close").shift(42).over(part_cols) - 1.0).alias("__r42__"),
            (pl.col("close") / pl.col("close").shift(90).over(part_cols) - 1.0).alias("__r90__"),
            pl.when(pl.col("quote_volume") > 0.0)
            .then(pl.col("taker_buy_quote") / pl.col("quote_volume"))
            .otherwise(pl.lit(None, dtype=pl.Float64))
            .alias("__tbr__"),
        )
        .with_columns(
            # Realized bar volatility for vol-scaling
            pl.col("__r1__").rolling_std(window_size=42, min_samples=14).over(part_cols).alias("idio_vol_14d"),
            # BTC residual bar return (causal beta_btc_30d * btc_ret)
            (pl.col("__r1__") - pl.col("beta_btc_30d").fill_null(1.0) * pl.col("__btc_ret__").fill_null(0.0)).alias("__btc_res_1__"),
            # 1. Carry & Funding (8)
            pl.col("__f__").alias("funding_8h"),
            pl.col("__f__").rolling_sum(window_size=3, min_samples=1).over(part_cols).alias("funding_24h"),
            pl.col("__f__").rolling_sum(window_size=9, min_samples=3).over(part_cols).alias("funding_72h"),
            pl.col("__f__").rolling_sum(window_size=21, min_samples=7).over(part_cols).alias("funding_7d"),
            pl.col("__fc__").rolling_sum(window_size=3, min_samples=1).over(part_cols).alias("funding_interval_count_24h"),
            # 2. Basis (5)
            pl.col("__pm__").alias("basis_8h"),
            pl.col("__pm__").rolling_mean(window_size=3, min_samples=1).over(part_cols).alias("basis_24h"),
            pl.col("__pm__").rolling_mean(window_size=21, min_samples=7).over(part_cols).alias("basis_7d"),
            pl.col("__pm__").rolling_std(window_size=21, min_samples=7).over(part_cols).alias("basis_vol_7d"),
            # 3. OI & Positioning (10)
            pl.when(pl.col("oi_usd").is_not_null() & (pl.col("oi_usd") > 0.0))
            .then(pl.col("oi_usd").log())
            .otherwise(pl.lit(None, dtype=pl.Float64))
            .alias("log_oi_usd"),
            (pl.col("oi_usd") / pl.col("oi_usd").shift(1).over(part_cols) - 1.0).alias("d_oi_8h"),
            (pl.col("oi_usd") / pl.col("oi_usd").shift(3).over(part_cols) - 1.0).alias("d_oi_24h"),
            (pl.col("oi_usd") / pl.col("oi_usd").shift(9).over(part_cols) - 1.0).alias("d_oi_72h"),
            (pl.col("oi_usd") / pl.col("oi_usd").shift(21).over(part_cols) - 1.0).alias("d_oi_7d"),
            pl.when(pl.col("quote_volume").rolling_sum(window_size=3, min_samples=1).over(part_cols) > 0.0)
            .then(pl.col("oi_usd") / pl.col("quote_volume").rolling_sum(window_size=3, min_samples=1).over(part_cols))
            .otherwise(pl.lit(None, dtype=pl.Float64))
            .alias("oi_to_vol_24h"),
            pl.col("top_pos_ls").alias("top_pos_ls"),
            (pl.col("top_pos_ls") - pl.col("top_pos_ls").shift(3).over(part_cols)).alias("d_top_pos_ls_24h"),
            (pl.col("top_pos_ls") - pl.col("global_acct_ls")).alias("smart_minus_retail_ls"),
            # 4. Signed Orderflow & Microstructure (8)
            pl.col("__tbr__").alias("taker_buy_ratio_8h"),
            pl.col("__tbr__").rolling_mean(window_size=3, min_samples=1).over(part_cols).alias("taker_buy_ratio_24h"),
            pl.col("__tbr__").rolling_mean(window_size=9, min_samples=3).over(part_cols).alias("taker_buy_ratio_72h"),
            (
                (2.0 * pl.col("taker_buy_quote") - pl.col("quote_volume")).rolling_sum(window_size=3, min_samples=1).over(part_cols)
                / pl.col("quote_volume").rolling_sum(window_size=3, min_samples=1).over(part_cols).clip(lower_bound=1.0)
            ).alias("vol_imb_24h"),
            (pl.col("taker_ls_ratio") - pl.col("taker_ls_ratio").shift(3).over(part_cols)).alias("d_taker_ls_24h"),
            pl.when(pl.col("n_trades").rolling_mean(window_size=42, min_samples=14).over(part_cols) > 0.0)
            .then(pl.col("n_trades") / pl.col("n_trades").rolling_mean(window_size=42, min_samples=14).over(part_cols))
            .otherwise(pl.lit(None, dtype=pl.Float64))
            .alias("trade_intensity_14d"),
            (
                pl.col("__r1__").abs() / pl.col("quote_volume").clip(lower_bound=1.0)
            ).rolling_mean(window_size=42, min_samples=14).over(part_cols).alias("amihud_14d"),
            pl.col("parkinson_8h").rolling_mean(window_size=21, min_samples=7).over(part_cols).alias("parkinson_vol_7d"),
            # 5. Skew (1)
            pl.col("__r1__").rolling_skew(window_size=42, min_samples=20).over(part_cols).alias("ret_skew_14d"),
        )
        .with_columns(
            (pl.col("funding_24h") / 3.0 - pl.col("funding_7d") / 21.0).alias("funding_mom_24h_7d"),
            (
                (pl.col("__f__") - pl.col("__f__").rolling_mean(window_size=90, min_samples=30).over(part_cols))
                / pl.col("__f__").rolling_std(window_size=90, min_samples=30).over(part_cols).clip(lower_bound=1e-6)
            ).alias("funding_z_30d"),
            (pl.col("funding_8h") - pl.col("basis_8h").fill_null(0.0)).alias("funding_minus_basis"),
            (pl.col("basis_24h") - pl.col("basis_7d")).alias("basis_mom_24h_7d"),
            (pl.col("__r3__").fill_null(0.0) * pl.col("d_oi_24h").clip(-1.0, 2.0)).alias("price_x_oi_24h"),
            # Vol-scaled momentum / reversal features
            (pl.col("__r1__") / pl.col("idio_vol_14d").clip(lower_bound=1e-4)).alias("ret_8h"),
            (pl.col("__r3__") / (pl.col("idio_vol_14d").clip(lower_bound=1e-4) * np.sqrt(3.0))).alias("ret_24h"),
            (pl.col("__r9__") / (pl.col("idio_vol_14d").clip(lower_bound=1e-4) * np.sqrt(9.0))).alias("ret_72h"),
            (pl.col("__r21__") / (pl.col("idio_vol_14d").clip(lower_bound=1e-4) * np.sqrt(21.0))).alias("ret_7d"),
            (pl.col("__r42__") / (pl.col("idio_vol_14d").clip(lower_bound=1e-4) * np.sqrt(42.0))).alias("ret_14d"),
            (pl.col("__r90__") / (pl.col("idio_vol_14d").clip(lower_bound=1e-4) * np.sqrt(90.0))).alias("ret_30d"),
            (
                pl.col("__btc_res_1__").rolling_sum(window_size=21, min_samples=7).over(part_cols)
                / (pl.col("idio_vol_14d").clip(lower_bound=1e-4) * np.sqrt(21.0))
            ).alias("btc_res_mom_7d"),
            (
                pl.col("__btc_res_1__").rolling_sum(window_size=42, min_samples=14).over(part_cols)
                / (pl.col("idio_vol_14d").clip(lower_bound=1e-4) * np.sqrt(42.0))
            ).alias("btc_res_mom_14d"),
        )
        .with_columns(
            # Replace inf/-inf with null across all 41 features
            *[
                pl.when(pl.col(c).is_finite()).then(pl.col(c)).otherwise(pl.lit(None, dtype=pl.Float64)).alias(c)
                for c in ALL_FEATURES
            ],
            # Empirical half-spread proxy from intra-8h high/low Parkinson vol (conservative 1 bps floor applied in optimizer)
            (0.05 * pl.col("parkinson_8h").fill_null(0.002)).clip(0.0001, 0.005).alias("half_spread_est"),
        )
        .drop(
            [
                "__f__", "__fc__", "__pm__", "__r1__", "__r3__", "__r9__",
                "__r21__", "__r42__", "__r90__", "__tbr__", "__btc_res_1__",
            ]
        )
        .sort(["bar_open_ts", "symbol"])
    )
    return base


def add_cross_sectional_gauss_rank(
    df: pl.DataFrame,
    cols: tuple[str, ...] = ALL_FEATURES,
    mask_col: str = "can_open",
    prefix: str = "gr_",
) -> pl.DataFrame:
    """Attach strictly same-bar cross-sectional GaussRank columns computed only on ``mask_col`` rows."""
    ordered = df.sort(["bar_open_ts", "symbol"])
    n = len(ordered)
    if n == 0:
        return ordered.with_columns([pl.lit(None, dtype=pl.Float64).alias(f"{prefix}{c}") for c in cols])

    ts_arr = ordered["bar_open_ts"].to_numpy()
    mask_arr = ordered[mask_col].fill_null(False).to_numpy().astype(bool, copy=False)
    bounds = [0]
    if n > 1:
        bounds.extend((np.flatnonzero(ts_arr[1:] != ts_arr[:-1]) + 1).tolist())
    bounds.append(n)

    new_cols: list[pl.Series] = []
    for c in cols:
        arr = np.asarray(ordered[c].fill_null(np.nan).to_numpy(), dtype=np.float64)
        out = np.full(n, np.nan, dtype=np.float64)
        for i in range(len(bounds) - 1):
            s, e = bounds[i], bounds[i + 1]
            m = mask_arr[s:e] & np.isfinite(arr[s:e])
            loc = np.flatnonzero(m)
            k = len(loc)
            if k < 5:
                continue
            rk = rankdata(arr[s + loc], method="average")
            u = np.clip((rk - 0.5) / float(k), 1e-4, 1.0 - 1e-4)
            out[s + loc] = norm.ppf(u)
        new_cols.append(pl.Series(f"{prefix}{c}", out, dtype=pl.Float64).fill_nan(None))
    return ordered.with_columns(new_cols)
