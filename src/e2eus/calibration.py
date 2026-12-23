"""Phase 2 Step 3: Daily z standardization and strictly causal unit calibration."""

from __future__ import annotations

import numpy as np
import polars as pl


def standardize_z_daily(
    df: pl.DataFrame,
    z_col: str = "z_raw",
    out_col: str = "z_std",
    mask_col: str = "can_open",
) -> pl.DataFrame:
    """Cross-sectionally standardize ``z_col`` to mean 0, std 1 on ``mask_col`` rows per date."""
    valid_mask = pl.col(mask_col).fill_null(False) & pl.col(z_col).is_not_null() & pl.col(z_col).is_finite()
    stats = (
        df.filter(valid_mask)
        .group_by("dlycaldt")
        .agg(
            pl.col(z_col).mean().alias("__z_mu__"),
            pl.col(z_col).std(ddof=0).alias("__z_sd__"),
        )
    )
    return (
        df.join(stats, on="dlycaldt", how="left")
        .with_columns(
            pl.when(
                valid_mask
                & pl.col("__z_sd__").is_not_null()
                & (pl.col("__z_sd__") > 1e-12)
            )
            .then((pl.col(z_col) - pl.col("__z_mu__")) / pl.col("__z_sd__"))
            .otherwise(pl.lit(None, dtype=pl.Float64))
            .alias(out_col)
        )
        .drop(["__z_mu__", "__z_sd__"])
    )


def calibrate_mu_causal(
    df_z: pl.DataFrame,
    target_type: str = "y_rank",
    z_col: str = "z_std",
    window: int = 252,
    prior_window: int = 756,
    purge_days: int = 6,
    shrink: float = 0.5,
) -> pl.DataFrame:
    """Convert standardized OOS signal ``z_std`` to H=5 expected return units ``mu``.

    Strictly causal (Phase 2 Step 3, Fix #1 756d prior):
      - For each matured date ``s <= t - purge_days`` (default 6 trading days):
        compute cross-sectional OLS slope ``beta_s = cov(y_s, z_s) / var(z_s)`` where
        ``y_s = r_res`` (or ``r_res / sigma_h_res`` when ``target_type == 'y_vol'``).
      - ``mean_252d`` = trailing ``window`` matured slopes; ``mean_756d`` = trailing
        ``prior_window`` matured slopes (expanding history when < ``prior_window`` days exist).
      - ``beta_t = max(0, shrink * mean_252d + (1 - shrink) * mean_756d)``.
      - ``mu = beta_t * z_std`` (or ``beta_t * sigma_h_res * z_std`` for ``y_vol``).
    """
    ordered = df_z.sort(["dlycaldt", "permno"])
    n = len(ordered)
    if n == 0:
        return ordered.with_columns(
            pl.lit(0.0, dtype=pl.Float64).alias("cal_beta"),
            pl.lit(0.0, dtype=pl.Float64).alias("mu"),
        )

    dates_np = ordered["dlycaldt"].to_numpy()
    boundaries = [0]
    if n > 1:
        boundaries.extend((np.flatnonzero(dates_np[1:] != dates_np[:-1]) + 1).tolist())
    boundaries.append(n)
    n_dates = len(boundaries) - 1

    can_open = ordered["can_open"].fill_null(False).to_numpy()
    z_arr = np.asarray(ordered[z_col].fill_null(np.nan).to_numpy(), dtype=np.float64)
    r_res = np.asarray(ordered["r_res"].fill_null(np.nan).to_numpy(), dtype=np.float64)
    sig_h = np.asarray(ordered["sigma_h_res"].fill_null(np.nan).to_numpy(), dtype=np.float64)
    is_y_vol = target_type == "y_vol"

    # Compute daily cross-sectional OLS slope beta_s
    daily_beta = np.full(n_dates, np.nan, dtype=np.float64)
    for di in range(n_dates):
        s, e = boundaries[di], boundaries[di + 1]
        m = can_open[s:e] & np.isfinite(z_arr[s:e]) & np.isfinite(r_res[s:e])
        if is_y_vol:
            m = m & np.isfinite(sig_h[s:e]) & (sig_h[s:e] > 1e-8)
        if np.sum(m) < 20:
            continue
        zv = z_arr[s:e][m]
        yv = r_res[s:e][m] / sig_h[s:e][m] if is_y_vol else r_res[s:e][m]
        zc = zv - np.mean(zv)
        denom = float(np.dot(zc, zc))
        if denom > 1e-12:
            daily_beta[di] = float(np.dot(zc, yv - np.mean(yv)) / denom)

    # Strictly causal trailing mean of last `window` matured slopes shrunk toward `prior_window` prior
    cal_beta_per_day = np.zeros(n_dates, dtype=np.float64)
    max_hist = max(int(window), int(prior_window))
    valid_history: list[float] = []
    for di in range(n_dates):
        mature_idx = di - purge_days
        if mature_idx >= 0 and np.isfinite(daily_beta[mature_idx]):
            valid_history.append(float(daily_beta[mature_idx]))
            if len(valid_history) > max_hist:
                valid_history.pop(0)
        if valid_history:
            mean_short = float(np.mean(valid_history[-int(window) :]))
            mean_prior = float(np.mean(valid_history[-int(prior_window) :]))
            cal_beta_per_day[di] = max(0.0, shrink * mean_short + (1.0 - shrink) * mean_prior)

    cal_beta_all = np.zeros(n, dtype=np.float64)
    for di in range(n_dates):
        s, e = boundaries[di], boundaries[di + 1]
        cal_beta_all[s:e] = cal_beta_per_day[di]

    z_safe = np.where(np.isfinite(z_arr), z_arr, 0.0)
    if is_y_vol:
        sig_safe = np.where(np.isfinite(sig_h) & (sig_h > 0.0), sig_h, 0.0)
        mu_all = cal_beta_all * sig_safe * z_safe
    else:
        mu_all = cal_beta_all * z_safe

    return ordered.with_columns(
        pl.Series("cal_beta", cal_beta_all, dtype=pl.Float64),
        pl.Series("mu", mu_all, dtype=pl.Float64),
    )
