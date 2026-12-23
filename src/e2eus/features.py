"""Section 3: Strictly causal OHLCV features, FF48 industry features, and scaling."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import norm

from e2eus.config import (
    ADV_WINDOW,
    AMIHUD_WINDOW,
    CS_SPREAD_WINDOW,
    HORIZON,
    MOM_12_2_LAG,
    MOM_12_2_WINDOW,
    PARKINSON_WINDOW,
    RAW_FEATURE_COLUMNS,
    RETURN_WINDOWS,
    TRADING_DAYS_PER_YEAR,
    VOL_WINDOWS,
    VSCALED_RETURN_COLUMNS,
)
from e2eus.ff48 import map_sic_to_ff48

_CS_K = 3.0 - 2.0 * np.sqrt(2.0)
_SQRT_2 = float(np.sqrt(2.0))
_SQRT_CS_K = float(np.sqrt(_CS_K))
_PARKINSON_DENOM = float(4.0 * np.log(2.0))
_ANN_FACTOR = float(np.sqrt(TRADING_DAYS_PER_YEAR))
_SQRT_H = float(np.sqrt(HORIZON))


def _gauss_rank_1d(values: np.ndarray) -> np.ndarray:
    """Compute GaussRank ``Phi^-1((rank - 0.5) / N)`` on a 1D array, preserving NaNs.

    Callers must supply rows in deterministic tie-break order (e.g., ``permno`` ascending).
    """
    out = np.full(len(values), np.nan, dtype=np.float64)
    valid = np.isfinite(values)
    n_valid = int(np.sum(valid))
    if n_valid == 0:
        return out
    idx = np.flatnonzero(valid)
    order = np.argsort(values[idx], kind="mergesort")
    ranks = np.empty(n_valid, dtype=np.float64)
    ranks[order] = np.arange(1, n_valid + 1, dtype=np.float64)
    u = (ranks - 0.5) / float(n_valid)
    out[idx] = norm.ppf(u)
    return out


def compute_gauss_rank_cross_sectional(
    df: pl.DataFrame,
    feature_cols: tuple[str, ...] | list[str],
    date_col: str = "dlycaldt",
    tie_col: str = "permno",
    prefix: str = "gr_",
) -> pl.DataFrame:
    """Attach cross-sectional ``GaussRank`` columns per date (deterministic tie-break on permno)."""
    ordered = df.sort([date_col, tie_col])
    n = len(ordered)
    if n == 0:
        return ordered.with_columns([pl.lit(None, dtype=pl.Float64).alias(f"{prefix}{c}") for c in feature_cols])

    dates = ordered[date_col].to_numpy()
    # Find contiguous date boundaries
    boundaries = [0]
    if n > 1:
        change_idx = np.flatnonzero(dates[1:] != dates[:-1]) + 1
        boundaries.extend(change_idx.tolist())
    boundaries.append(n)

    new_cols: list[pl.Series] = []
    for c in feature_cols:
        arr = ordered[c].cast(pl.Float64).fill_nan(None).to_numpy()
        arr_f = np.asarray(arr, dtype=np.float64)
        gr = np.full(n, np.nan, dtype=np.float64)
        for i in range(len(boundaries) - 1):
            s = boundaries[i]
            e = boundaries[i + 1]
            gr[s:e] = _gauss_rank_1d(arr_f[s:e])
        series = pl.Series(f"{prefix}{c}", gr, dtype=pl.Float64).fill_nan(None)
        new_cols.append(series)

    return ordered.with_columns(new_cols)


def compute_stock_time_series_features(df_clean: pl.DataFrame) -> pl.DataFrame:
    """Compute strictly causal per-permno OHLCV features on active (non-delisting) rows.

    Uses ``dlyret_clean`` for compounded total returns and ``dlyfacprc`` (single-day
    price adjustment factor: ``prev_px / dlyfacprc`` puts day ``t-1`` onto day ``t``'s
    split basis) for Corwin-Schultz 2-day high-low ranges. Never uses ``dlycumfacpr``.
    """
    active = df_clean.filter(pl.col("dlydelflg") == "N").sort(["permno", "dlycaldt"])

    # Safe log(1 + r) for compounding total returns
    active = active.with_columns(
        pl.when(pl.col("dlyret_clean").is_not_null() & (pl.col("dlyret_clean") > -0.999999))
        .then(pl.col("dlyret_clean").log1p())
        .when(pl.col("dlyret_clean").is_not_null())
        .then(pl.lit(float(np.log1p(-0.999999))))
        .otherwise(pl.lit(None, dtype=pl.Float64))
        .alias("__log1p_r__"),
    )

    ret_exprs = [
        pl.col("__log1p_r__")
        .rolling_sum(window_size=w, min_samples=w)
        .over("permno")
        .exp()
        .sub(1.0)
        .alias(f"ret_{w}d")
        for w in RETURN_WINDOWS
    ]
    # Classic 12-to-2 month momentum: compounded return from t-252 to t-21
    mom_expr = (
        pl.col("__log1p_r__")
        .rolling_sum(window_size=MOM_12_2_WINDOW, min_samples=MOM_12_2_WINDOW)
        .shift(MOM_12_2_LAG)
        .over("permno")
        .exp()
        .sub(1.0)
        .alias("mom_12_2")
    )

    vol_exprs = [
        (
            pl.col("dlyret_clean")
            .rolling_std(window_size=w, min_samples=w)
            .over("permno")
            * _ANN_FACTOR
        ).alias(f"vol_{w}d")
        for w in VOL_WINDOWS
    ]

    # Single-day valid OHLC flag for range-based microstructure features
    valid_hl = (
        pl.col("dlyhigh").is_not_null()
        & pl.col("dlylow").is_not_null()
        & (pl.col("dlylow") > 0.0)
        & (pl.col("dlyhigh") >= pl.col("dlylow"))
        & (pl.col("dlyprcflg") != "BA")
    )

    # Spec v3.2.1: Valid CRSP closing quote (bid > 0 and ask > bid) for quoted half-spread
    has_bid_ask = ("dlybid" in active.columns) and ("dlyask" in active.columns)
    if has_bid_ask:
        valid_q = (
            pl.col("dlybid").is_not_null()
            & pl.col("dlyask").is_not_null()
            & (pl.col("dlybid") > 0.0)
            & (pl.col("dlyask") > pl.col("dlybid"))
        )
        q_half_expr = (
            pl.when(valid_q)
            .then((pl.col("dlyask") - pl.col("dlybid")) / (pl.col("dlyask") + pl.col("dlybid")))
            .otherwise(pl.lit(None, dtype=pl.Float64))
            .alias("__q_half_daily__")
        )
        q_flag_expr = valid_q.fill_null(False).alias("has_valid_quote")
    else:
        q_half_expr = pl.lit(None, dtype=pl.Float64).alias("__q_half_daily__")
        q_flag_expr = pl.lit(False, dtype=pl.Boolean).alias("has_valid_quote")

    active = active.with_columns(
        *ret_exprs,
        mom_expr,
        *vol_exprs,
        # Parkinson daily squared log-range: (ln(H/L))^2
        pl.when(valid_hl)
        .then((pl.col("dlyhigh") / pl.col("dlylow")).log().pow(2))
        .otherwise(pl.lit(None, dtype=pl.Float64))
        .alias("__hl_log_sq__"),
        # Trailing 20d adjusted ADV for rel_vol
        pl.col("adj_dollar_vol")
        .rolling_mean(window_size=ADV_WINDOW, min_samples=ADV_WINDOW)
        .over("permno")
        .alias("__adv_20_ts__"),
        # Trailing 20d adjusted share volume for Phase 1.5 Days-to-Cover (DTC)
        pl.col("adj_vol")
        .rolling_mean(window_size=ADV_WINDOW, min_samples=ADV_WINDOW)
        .over("permno")
        .alias("adv_20_shares"),
        # Daily Amihud ratio: |r_t| / ($vol_t in $M)
        pl.when(
            pl.col("dlyret_clean").is_not_null()
            & pl.col("adj_dollar_vol").is_not_null()
            & (pl.col("adj_dollar_vol") > 0.0)
        )
        .then(pl.col("dlyret_clean").abs() / (pl.col("adj_dollar_vol") / 1e6))
        .otherwise(pl.lit(None, dtype=pl.Float64))
        .alias("__amihud_daily__"),
        # Close-Location Value (CLV): ((C - L) - (H - C)) / (H - L)
        pl.when(valid_hl & pl.col("dlyclose").is_not_null() & (pl.col("dlyhigh") > pl.col("dlylow")))
        .then(
            ((pl.col("dlyclose") - pl.col("dlylow")) - (pl.col("dlyhigh") - pl.col("dlyclose")))
            / (pl.col("dlyhigh") - pl.col("dlylow"))
        )
        .when(valid_hl & pl.col("dlyclose").is_not_null() & (pl.col("dlyhigh") == pl.col("dlylow")))
        .then(pl.lit(0.0))
        .otherwise(pl.lit(None, dtype=pl.Float64))
        .alias("clv"),
        # Valid single-day H/L shifted to previous day for Corwin-Schultz (split-adjusted using dlyfacprc_t)
        pl.when(valid_hl)
        .then(pl.col("dlyhigh"))
        .otherwise(pl.lit(None, dtype=pl.Float64))
        .alias("__h_valid__"),
        pl.when(valid_hl)
        .then(pl.col("dlylow"))
        .otherwise(pl.lit(None, dtype=pl.Float64))
        .alias("__l_valid__"),
    )

    # Corwin-Schultz (2012) daily spread estimate S_t
    # Verified on US.parquet: prev_px / dlyfacprc puts day t-1 onto day t's split basis
    active = active.with_columns(
        (
            pl.col("__h_valid__").shift(1).over("permno")
            / pl.when(pl.col("dlyfacprc") > 0.0).then(pl.col("dlyfacprc")).otherwise(pl.lit(1.0))
        ).alias("__prev_h_adj__"),
        (
            pl.col("__l_valid__").shift(1).over("permno")
            / pl.when(pl.col("dlyfacprc") > 0.0).then(pl.col("dlyfacprc")).otherwise(pl.lit(1.0))
        ).alias("__prev_l_adj__"),
        pl.col("__hl_log_sq__").shift(1).over("permno").alias("__prev_hl_log_sq__"),
    )

    cs_valid = (
        pl.col("__hl_log_sq__").is_not_null()
        & pl.col("__prev_hl_log_sq__").is_not_null()
        & pl.col("__prev_h_adj__").is_not_null()
        & pl.col("__prev_l_adj__").is_not_null()
        & (pl.col("__prev_l_adj__") > 0.0)
    )
    h2_expr = pl.max_horizontal(pl.col("__h_valid__"), pl.col("__prev_h_adj__"))
    l2_expr = pl.min_horizontal(pl.col("__l_valid__"), pl.col("__prev_l_adj__"))
    beta_expr = pl.col("__hl_log_sq__") + pl.col("__prev_hl_log_sq__")
    gamma_expr = (h2_expr / l2_expr).log().pow(2)
    alpha_expr = (
        ((pl.lit(_SQRT_2) - pl.lit(1.0)) * beta_expr.sqrt() / pl.lit(_CS_K))
        - (gamma_expr / pl.lit(_CS_K)).sqrt()
    ).clip(lower_bound=-50.0, upper_bound=20.0)
    exp_alpha = alpha_expr.exp()
    cs_daily_expr = (
        pl.when(cs_valid & (l2_expr > 0.0) & (h2_expr >= l2_expr))
        .then((2.0 * (exp_alpha - 1.0) / (1.0 + exp_alpha)).clip(lower_bound=0.0))
        .otherwise(pl.lit(None, dtype=pl.Float64))
    )

    active = active.with_columns(
        cs_daily_expr.alias("__cs_daily__"),
        q_flag_expr,
        q_half_expr,
    ).with_columns(
        pl.col("__q_half_daily__")
        .rolling_median(window_size=CS_SPREAD_WINDOW, min_samples=1)
        .over("permno")
        .alias("q_half_20d"),
        (
            pl.col("__hl_log_sq__")
            .rolling_mean(window_size=PARKINSON_WINDOW, min_samples=PARKINSON_WINDOW)
            .over("permno")
            / _PARKINSON_DENOM
        )
        .sqrt()
        .mul(_ANN_FACTOR)
        .alias("parkinson_20d"),
        pl.when(pl.col("__adv_20_ts__").is_not_null() & (pl.col("__adv_20_ts__") > 0.0))
        .then(pl.col("adj_dollar_vol") / pl.col("__adv_20_ts__"))
        .otherwise(pl.lit(None, dtype=pl.Float64))
        .alias("rel_vol"),
        pl.col("__amihud_daily__")
        .rolling_mean(window_size=AMIHUD_WINDOW, min_samples=AMIHUD_WINDOW)
        .over("permno")
        .alias("amihud_20d"),
        pl.col("__cs_daily__")
        .rolling_mean(window_size=CS_SPREAD_WINDOW, min_samples=CS_SPREAD_WINDOW)
        .over("permno")
        .alias("cs_spread"),
    )

    keep_cols = [
        "permno",
        "dlycaldt",
        "siccd",
        "eff_primaryexch",
        "dlyret_clean",
        "mktcap",
        "prev_mktcap",
        "adv_20_shares",
        "has_valid_quote",
        "q_half_20d",
        *[f"ret_{w}d" for w in RETURN_WINDOWS],
        "mom_12_2",
        *[f"vol_{w}d" for w in VOL_WINDOWS],
        "parkinson_20d",
        "rel_vol",
        "amihud_20d",
        "clv",
        "cs_spread",
    ]
    if "shares_out" in active.columns:
        keep_cols.insert(8, "shares_out")
    return active.select(keep_cols)


def compute_features(
    df_clean: pl.DataFrame,
    df_univ: pl.DataFrame,
    ff48_path: str | Path,
) -> pl.DataFrame:
    """Build complete Section 3 feature table for universe rows (strictly causal <= t).

    Outputs:
      - All raw OHLCV + FF48 industry-relative & lagged features
      - Cross-sectionally ``GaussRank``-normalized features (``gr_<feat>``) evaluated on ``in_universe``
      - Volatility-scaled raw returns (``vscaled_<ret>`` = ret / (vol_20d_daily * sqrt(H)))
    """
    ts_df = compute_stock_time_series_features(df_clean)
    ts_df = map_sic_to_ff48(ts_df, ff48_path=ff48_path, sic_col="siccd", out_col="ff48")

    # Join universe membership onto time-series features
    univ_feat = df_univ.join(
        ts_df.drop(["mktcap"]),
        on=["permno", "dlycaldt"],
        how="left",
    ).sort(["dlycaldt", "permno"])

    # Equal-weighted FF48 industry returns computed strictly on active in_universe names at date t
    ind_daily = (
        univ_feat.filter(pl.col("in_universe"))
        .group_by(["dlycaldt", "ff48"])
        .agg(
            pl.col("ret_1d").mean().alias("ff48_ret_1d"),
            pl.col("ret_5d").mean().alias("ff48_ret_5d"),
            pl.col("ret_20d").mean().alias("ff48_ret_20d"),
        )
    )

    # Create full (trading_date x ff48 1..48) panel so shift(1)/shift(5) are strictly trading-day lags
    trading_dates = univ_feat.select("dlycaldt").unique().sort("dlycaldt")
    ff48_ids = pl.DataFrame({"ff48": np.arange(1, 49, dtype=np.int16)})
    ind_grid = (
        trading_dates.join(ff48_ids, how="cross")
        .join(ind_daily, on=["dlycaldt", "ff48"], how="left")
        .sort(["ff48", "dlycaldt"])
        .with_columns(
            pl.col("ff48_ret_1d").shift(1).over("ff48").alias("ff48_lag_1d"),
            pl.col("ff48_ret_5d").shift(5).over("ff48").alias("ff48_lag_5d"),
        )
    )

    univ_feat = (
        univ_feat.join(
            ind_grid.select(
                ["dlycaldt", "ff48", "ff48_ret_1d", "ff48_ret_5d", "ff48_ret_20d", "ff48_lag_1d", "ff48_lag_5d"]
            ),
            on=["dlycaldt", "ff48"],
            how="left",
        )
        .with_columns(
            (pl.col("ret_1d") - pl.col("ff48_ret_1d")).alias("ind_rel_1d"),
            (pl.col("ret_5d") - pl.col("ff48_ret_5d")).alias("ind_rel_5d"),
            (pl.col("ret_20d") - pl.col("ff48_ret_20d")).alias("ind_rel_20d"),
        )
    )

    # Volatility-scaled raw returns: ret / (daily_vol_20d * sqrt(H))
    daily_vol_expr = pl.col("vol_20d") / _ANN_FACTOR
    vscaled_exprs = [
        pl.when(daily_vol_expr.is_not_null() & (daily_vol_expr > 1e-8) & pl.col(c).is_not_null())
        .then(pl.col(c) / (daily_vol_expr * _SQRT_H))
        .otherwise(pl.lit(None, dtype=pl.Float64))
        .alias(f"vscaled_{c}")
        for c in VSCALED_RETURN_COLUMNS
    ]
    univ_feat = univ_feat.with_columns(vscaled_exprs)

    # Spec v3.2.1: ADV_20 decile median fallback for quoted_half_spread_20d (strictly <= t, within can_open)
    in_u_q = (
        univ_feat.filter(pl.col("in_universe"))
        .select(["dlycaldt", "permno", "adv_20", "q_half_20d"])
        .sort(["dlycaldt", "adv_20", "permno"], descending=[False, False, False])
        .with_columns(
            (
                ((pl.col("permno").cum_count().over("dlycaldt") - 1) * 10)
                // pl.len().over("dlycaldt").clip(lower_bound=1)
            )
            .cast(pl.Int8)
            .alias("__adv_decile__")
        )
    )
    dec_med = in_u_q.group_by(["dlycaldt", "__adv_decile__"]).agg(
        pl.col("q_half_20d").median().alias("__dec_q_med__")
    )
    dt_med = in_u_q.group_by("dlycaldt").agg(
        pl.col("q_half_20d").median().alias("__dt_q_med__")
    )
    q_filled = (
        in_u_q.join(dec_med, on=["dlycaldt", "__adv_decile__"], how="left")
        .join(dt_med, on="dlycaldt", how="left")
        .with_columns(
            pl.coalesce([pl.col("q_half_20d"), pl.col("__dec_q_med__"), pl.col("__dt_q_med__")]).alias(
                "quoted_half_spread_20d"
            )
        )
        .select(["permno", "dlycaldt", "quoted_half_spread_20d"])
    )
    univ_feat = univ_feat.join(q_filled, on=["permno", "dlycaldt"], how="left")

    # Cross-sectional GaussRank strictly on active in_universe rows
    in_u = compute_gauss_rank_cross_sectional(
        univ_feat.filter(pl.col("in_universe")),
        feature_cols=RAW_FEATURE_COLUMNS,
        date_col="dlycaldt",
        tie_col="permno",
        prefix="gr_",
    )
    gr_cols = ["permno", "dlycaldt", *[f"gr_{c}" for c in RAW_FEATURE_COLUMNS]]
    out = univ_feat.join(in_u.select(gr_cols), on=["permno", "dlycaldt"], how="left").sort(
        ["dlycaldt", "permno"]
    )
    return out
