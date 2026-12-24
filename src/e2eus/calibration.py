"""Phase 2 Step 3: Daily z standardization and strictly causal unit calibration."""

from __future__ import annotations

import numpy as np
import polars as pl
from scipy.stats import spearmanr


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


def standardize_z_clipped_daily(
    df: pl.DataFrame,
    z_col: str = "z_raw",
    out_col: str = "z_std",
    mask_col: str = "can_open",
    clip: float = 3.5,
) -> pl.DataFrame:
    """Cross-sectionally standardize ``z_col``, clip at ``[-clip, +clip]``, and re-standardize to mean 0, std 1."""
    valid_mask = pl.col(mask_col).fill_null(False) & pl.col(z_col).is_not_null() & pl.col(z_col).is_finite()
    pass1 = (
        df.filter(valid_mask)
        .group_by("dlycaldt")
        .agg(
            pl.col(z_col).mean().alias("__z1_mu__"),
            pl.col(z_col).std(ddof=0).alias("__z1_sd__"),
        )
    )
    clipped = (
        df.join(pass1, on="dlycaldt", how="left")
        .with_columns(
            pl.when(
                valid_mask
                & pl.col("__z1_sd__").is_not_null()
                & (pl.col("__z1_sd__") > 1e-12)
            )
            .then(((pl.col(z_col) - pl.col("__z1_mu__")) / pl.col("__z1_sd__")).clip(-float(clip), float(clip)))
            .otherwise(pl.lit(None, dtype=pl.Float64))
            .alias("__z_clip__")
        )
        .drop(["__z1_mu__", "__z1_sd__"])
    )
    clip_valid = pl.col(mask_col).fill_null(False) & pl.col("__z_clip__").is_not_null() & pl.col("__z_clip__").is_finite()
    pass2 = (
        clipped.filter(clip_valid)
        .group_by("dlycaldt")
        .agg(
            pl.col("__z_clip__").mean().alias("__z2_mu__"),
            pl.col("__z_clip__").std(ddof=0).alias("__z2_sd__"),
        )
    )
    return (
        clipped.join(pass2, on="dlycaldt", how="left")
        .with_columns(
            pl.when(
                clip_valid
                & pl.col("__z2_sd__").is_not_null()
                & (pl.col("__z2_sd__") > 1e-12)
            )
            .then((pl.col("__z_clip__") - pl.col("__z2_mu__")) / pl.col("__z2_sd__"))
            .otherwise(pl.lit(None, dtype=pl.Float64))
            .alias(out_col)
        )
        .drop(["__z_clip__", "__z2_mu__", "__z2_sd__"])
    )


def _daily_robust_beta(zv: np.ndarray, uv: np.ndarray, min_cross_section: int = 20) -> float:
    if len(zv) < min_cross_section:
        return np.nan
    if float(np.std(zv)) <= 1e-12 or float(np.std(uv)) <= 1e-12:
        return np.nan
    rho = float(spearmanr(zv, uv).statistic)
    if not np.isfinite(rho):
        return np.nan
    med = float(np.median(uv))
    mad = 1.4826 * float(np.median(np.abs(uv - med)))
    if not np.isfinite(mad):
        return np.nan
    return rho * mad


def _daily_ols_beta(zv: np.ndarray, uv: np.ndarray, min_cross_section: int = 20) -> float:
    if len(zv) < min_cross_section:
        return np.nan
    zc = zv - np.mean(zv)
    denom = float(np.dot(zc, zc))
    if denom <= 1e-12:
        return np.nan
    return float(np.dot(zc, uv - np.mean(uv)) / denom)


def _calibrate_mu_strict_impl(
    df_z: pl.DataFrame,
    method: str,
    target_type: str = "y_rank",
    z_col: str = "z_std",
    r_res_col: str = "r_res_20",
    sigma_col: str = "sigma_res_20",
    exit_date_col: str = "exit_date_20",
    window: int = 252,
    prior_window: int = 756,
    purge_days: int = 21,
    shrink: float = 0.5,
    clip_z: float | None = 3.5,
    min_cross_section: int = 20,
    enforce_exit_date: bool = True,
) -> pl.DataFrame:
    """Internal strictly causal calibrator enforcing BOTH ``s <= t - purge_days`` and ``exit_date <= t``.

    Maintains finalized daily slopes once ``max(exit_date_s) <= t`` and recomputes only pending
    matured dates that still contain rolled-forward exits with ``exit_date > t``.
    """
    ordered = df_z.sort(["dlycaldt", "permno"])
    n = len(ordered)
    if n == 0:
        return ordered.with_columns(
            pl.lit(0.0, dtype=pl.Float64).alias("cal_beta"),
            pl.lit(0.0, dtype=pl.Float64).alias("mu"),
        )

    if clip_z is not None:
        z_eff_df = standardize_z_clipped_daily(ordered, z_col=z_col, out_col="__z_eff__", mask_col="can_open", clip=clip_z)
        z_arr = np.asarray(z_eff_df["__z_eff__"].fill_null(np.nan).to_numpy(), dtype=np.float64)
    else:
        z_arr = np.asarray(ordered[z_col].fill_null(np.nan).to_numpy(), dtype=np.float64)

    dates_np = ordered["dlycaldt"].to_numpy()
    date_int = ordered["dlycaldt"].to_physical().to_numpy().astype(np.int32, copy=False)
    boundaries = [0]
    if n > 1:
        boundaries.extend((np.flatnonzero(dates_np[1:] != dates_np[:-1]) + 1).tolist())
    boundaries.append(n)
    n_dates = len(boundaries) - 1

    can_open = ordered["can_open"].fill_null(False).to_numpy().astype(bool, copy=False)
    r_res = np.asarray(ordered[r_res_col].fill_null(np.nan).to_numpy(), dtype=np.float64)
    sig_h = np.asarray(ordered[sigma_col].fill_null(np.nan).to_numpy(), dtype=np.float64)
    if exit_date_col in ordered.columns:
        exit_int = ordered[exit_date_col].to_physical().fill_null(np.iinfo(np.int32).max).to_numpy().astype(np.int32, copy=False)
        exit_valid = ordered[exit_date_col].is_not_null().to_numpy().astype(bool, copy=False)
    else:
        if enforce_exit_date:
            raise KeyError(f"exit_date_col={exit_date_col!r} required when enforce_exit_date=True")
        exit_int = np.full(n, np.iinfo(np.int32).min, dtype=np.int32)
        exit_valid = np.ones(n, dtype=bool)

    is_y_vol = target_type == "y_vol"
    slope_fn = _daily_robust_beta if method == "robust" else _daily_ols_beta

    # Pre-extract per-date valid arrays and max exit date
    day_cur_dt = np.empty(n_dates, dtype=np.int32)
    day_z: list[np.ndarray] = []
    day_u: list[np.ndarray] = []
    day_exit: list[np.ndarray] = []
    day_max_exit = np.full(n_dates, np.iinfo(np.int32).max, dtype=np.int32)

    for di in range(n_dates):
        s, e = boundaries[di], boundaries[di + 1]
        day_cur_dt[di] = date_int[s]
        m = can_open[s:e] & np.isfinite(z_arr[s:e]) & np.isfinite(r_res[s:e])
        if enforce_exit_date:
            m = m & exit_valid[s:e]
        if is_y_vol:
            m = m & np.isfinite(sig_h[s:e]) & (sig_h[s:e] > 1e-8)
        if np.sum(m) < min_cross_section:
            day_z.append(np.empty(0, dtype=np.float64))
            day_u.append(np.empty(0, dtype=np.float64))
            day_exit.append(np.empty(0, dtype=np.int32))
            day_max_exit[di] = np.iinfo(np.int32).min
            continue
        zv = z_arr[s:e][m]
        uv = (r_res[s:e][m] / sig_h[s:e][m]) if is_y_vol else r_res[s:e][m]
        ev = exit_int[s:e][m]
        day_z.append(zv)
        day_u.append(uv)
        day_exit.append(ev)
        day_max_exit[di] = int(np.max(ev)) if enforce_exit_date else np.iinfo(np.int32).min

    finalized = np.zeros(n_dates, dtype=bool)
    finalized_beta = np.full(n_dates, np.nan, dtype=np.float64)
    pending: list[int] = []
    cal_beta_per_day = np.zeros(n_dates, dtype=np.float64)
    max_win = max(int(window), int(prior_window))

    # Track per-day betas for matured indices s <= di - purge_days
    for di in range(n_dates):
        cur_dt = int(day_cur_dt[di])
        new_mature = di - int(purge_days)
        if new_mature >= 0:
            if (not enforce_exit_date) or (day_max_exit[new_mature] <= cur_dt):
                finalized_beta[new_mature] = slope_fn(day_z[new_mature], day_u[new_mature], min_cross_section)
                finalized[new_mature] = True
            else:
                pending.append(new_mature)

        # Promote any pending matured dates whose exits have all settled by cur_dt
        if pending:
            still_pending: list[int] = []
            for s_idx in pending:
                if day_max_exit[s_idx] <= cur_dt:
                    finalized_beta[s_idx] = slope_fn(day_z[s_idx], day_u[s_idx], min_cross_section)
                    finalized[s_idx] = True
                else:
                    still_pending.append(s_idx)
            pending = still_pending

        if new_mature < 0:
            continue

        # Collect up to max_win most recent finite matured daily betas (strictly s <= new_mature)
        recent: list[float] = []
        for s_idx in range(new_mature, -1, -1):
            if finalized[s_idx]:
                b_val = finalized_beta[s_idx]
            else:
                ev = day_exit[s_idx]
                mm = ev <= cur_dt
                b_val = slope_fn(day_z[s_idx][mm], day_u[s_idx][mm], min_cross_section)
            if np.isfinite(b_val):
                recent.append(float(b_val))
                if len(recent) >= max_win:
                    break

        if recent:
            mean_short = float(np.mean(recent[: int(window)]))
            mean_prior = float(np.mean(recent[: int(prior_window)]))
            cal_beta_per_day[di] = max(0.0, float(shrink) * mean_short + (1.0 - float(shrink)) * mean_prior)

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


def calibrate_mu_robust_causal(
    df_z: pl.DataFrame,
    target_type: str = "y_rank",
    z_col: str = "z_std",
    r_res_col: str = "r_res_20",
    sigma_col: str = "sigma_res_20",
    exit_date_col: str = "exit_date_20",
    window: int = 252,
    prior_window: int = 756,
    purge_days: int = 21,
    shrink: float = 0.5,
    clip_z: float | None = 3.5,
    min_cross_section: int = 20,
) -> pl.DataFrame:
    """v4.0 strictly causal robust ``Rank-IC x MAD`` calibration for ``H = 20`` returns.

    Selects matured rows satisfying BOTH ``s <= t - purge_days`` AND ``exit_date <= t``.
    """
    return _calibrate_mu_strict_impl(
        df_z=df_z,
        method="robust",
        target_type=target_type,
        z_col=z_col,
        r_res_col=r_res_col,
        sigma_col=sigma_col,
        exit_date_col=exit_date_col,
        window=window,
        prior_window=prior_window,
        purge_days=purge_days,
        shrink=shrink,
        clip_z=clip_z,
        min_cross_section=min_cross_section,
        enforce_exit_date=True,
    )


def calibrate_mu_ols_causal_strict(
    df_z: pl.DataFrame,
    target_type: str = "y_rank",
    z_col: str = "z_std",
    r_res_col: str = "r_res_20",
    sigma_col: str = "sigma_res_20",
    exit_date_col: str = "exit_date_20",
    window: int = 252,
    prior_window: int = 756,
    purge_days: int = 21,
    shrink: float = 0.5,
    clip_z: float | None = 3.5,
    min_cross_section: int = 20,
) -> pl.DataFrame:
    """Legacy OLS Fix #1 slope calibration with strict ``s <= t - purge_days`` AND ``exit_date <= t`` filter."""
    return _calibrate_mu_strict_impl(
        df_z=df_z,
        method="ols",
        target_type=target_type,
        z_col=z_col,
        r_res_col=r_res_col,
        sigma_col=sigma_col,
        exit_date_col=exit_date_col,
        window=window,
        prior_window=prior_window,
        purge_days=purge_days,
        shrink=shrink,
        clip_z=clip_z,
        min_cross_section=min_cross_section,
        enforce_exit_date=True,
    )


def smooth_signal_ema_causal(
    df: pl.DataFrame,
    z_col: str = "z_std",
    out_col: str = "z_ema",
    mask_col: str = "can_open",
    span: int = 5,
    max_gap_days: int = 5,
    clip: float | None = 3.5,
) -> pl.DataFrame:
    """Apply strictly causal per-permno EMA smoothing to a cross-sectional signal.

    - ``alpha = 2 / (span + 1)``.
    - Resets EMA state to current ``z`` whenever the stock has a missing/out-of-universe
      gap strictly greater than ``max_gap_days`` trading days (so re-entries never inherit
      stale scores).
    - Non-``mask_col`` or non-finite rows output ``null`` and do not update EMA state.
    - When ``clip`` is not None, clips cross-sectionally at ``[-clip, +clip]`` and
      re-standardizes to mean 0, std 1 per date on ``mask_col`` rows; otherwise runs
      unclipped daily cross-sectional standardization.
    """
    if len(df) == 0:
        return df.with_columns(pl.lit(None, dtype=pl.Float64).alias(out_col))

    # Map sorted unique calendar dates in df to 0-based trading-day indices (prefix-invariant)
    unique_dates = df["dlycaldt"].unique().sort()
    date_map = pl.DataFrame(
        {"dlycaldt": unique_dates, "__td_idx__": np.arange(len(unique_dates), dtype=np.int32)}
    )
    ordered = df.join(date_map, on="dlycaldt", how="left").sort(["permno", "dlycaldt"])

    permno_arr = ordered["permno"].to_numpy()
    td_arr = ordered["__td_idx__"].to_numpy().astype(np.int32, copy=False)
    mask_arr = ordered[mask_col].fill_null(False).to_numpy().astype(bool, copy=False)
    z_arr = np.asarray(ordered[z_col].fill_null(np.nan).to_numpy(), dtype=np.float64)

    n = len(ordered)
    ema_raw = np.full(n, np.nan, dtype=np.float64)
    alpha = 2.0 / (float(span) + 1.0)
    one_minus_alpha = 1.0 - alpha
    gap_lim = int(max_gap_days)

    prev_pno = -1
    has_state = False
    prev_ema = 0.0
    prev_td = -1

    for i in range(n):
        p = int(permno_arr[i])
        if p != prev_pno:
            prev_pno = p
            has_state = False
            prev_ema = 0.0
            prev_td = -1
        if not mask_arr[i]:
            continue
        zv = z_arr[i]
        if not np.isfinite(zv):
            continue
        td = int(td_arr[i])
        if (not has_state) or ((td - prev_td) > gap_lim):
            cur_ema = zv
            has_state = True
        else:
            cur_ema = alpha * zv + one_minus_alpha * prev_ema
        ema_raw[i] = cur_ema
        prev_ema = cur_ema
        prev_td = td

    with_ema = ordered.drop("__td_idx__").with_columns(
        pl.Series("__ema_raw__", ema_raw, dtype=pl.Float64).fill_nan(None)
    )
    if clip is not None:
        out_df = standardize_z_clipped_daily(
            with_ema, z_col="__ema_raw__", out_col=out_col, mask_col=mask_col, clip=clip
        )
    else:
        out_df = standardize_z_daily(
            with_ema, z_col="__ema_raw__", out_col=out_col, mask_col=mask_col
        )
    return out_df.drop("__ema_raw__").sort(["dlycaldt", "permno"])
