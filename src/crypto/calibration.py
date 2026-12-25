"""Strictly causal signal smoothing & tail-aware Huber/winsorized linear slope calibration."""

from __future__ import annotations

import numpy as np
import polars as pl
from scipy.stats import spearmanr


def standardize_z_clipped_bar(
    df: pl.DataFrame,
    z_col: str = "z_raw",
    out_col: str = "z_std",
    mask_col: str = "can_open",
    clip: float = 3.5,
) -> pl.DataFrame:
    """Cross-sectionally standardize, clip at [-clip, +clip], and re-standardize per bar on ``mask_col``."""
    valid = pl.col(mask_col).fill_null(False) & pl.col(z_col).is_not_null() & pl.col(z_col).is_finite()
    s1 = df.filter(valid).group_by("bar_open_ts").agg(
        pl.col(z_col).mean().alias("__m1__"),
        pl.col(z_col).std(ddof=0).alias("__s1__"),
    )
    c1 = (
        df.join(s1, on="bar_open_ts", how="left")
        .with_columns(
            pl.when(valid & pl.col("__s1__").is_not_null() & (pl.col("__s1__") > 1e-12))
            .then(((pl.col(z_col) - pl.col("__m1__")) / pl.col("__s1__")).clip(-float(clip), float(clip)))
            .otherwise(pl.lit(None, dtype=pl.Float64))
            .alias("__zc__")
        )
        .drop(["__m1__", "__s1__"])
    )
    v2 = pl.col(mask_col).fill_null(False) & pl.col("__zc__").is_not_null() & pl.col("__zc__").is_finite()
    s2 = c1.filter(v2).group_by("bar_open_ts").agg(
        pl.col("__zc__").mean().alias("__m2__"),
        pl.col("__zc__").std(ddof=0).alias("__s2__"),
    )
    return (
        c1.join(s2, on="bar_open_ts", how="left")
        .with_columns(
            pl.when(v2 & pl.col("__s2__").is_not_null() & (pl.col("__s2__") > 1e-12))
            .then((pl.col("__zc__") - pl.col("__m2__")) / pl.col("__s2__"))
            .otherwise(pl.lit(None, dtype=pl.Float64))
            .alias(out_col)
        )
        .drop(["__zc__", "__m2__", "__s2__"])
        .sort(["bar_open_ts", "symbol"])
    )


def smooth_signal_ema_causal(
    df: pl.DataFrame,
    z_col: str = "z_std",
    out_col: str = "z_ema",
    mask_col: str = "can_open",
    span: int = 3,
    max_gap_bars: int = 3,
    clip: float | None = 3.5,
) -> pl.DataFrame:
    """Strictly causal per-symbol EMA smoothing (reset when missing gap > max_gap_bars)."""
    if len(df) == 0:
        return df.with_columns(pl.lit(None, dtype=pl.Float64).alias(out_col))

    unique_ts = df["bar_open_ts"].unique().sort()
    ts_map = pl.DataFrame({"bar_open_ts": unique_ts, "__bi__": np.arange(len(unique_ts), dtype=np.int32)})
    ordered = df.join(ts_map, on="bar_open_ts", how="left").sort(["symbol", "bar_open_ts"])

    sym_arr = ordered["symbol"].to_numpy()
    bi_arr = ordered["__bi__"].to_numpy().astype(np.int32, copy=False)
    mask_arr = ordered[mask_col].fill_null(False).to_numpy().astype(bool, copy=False)
    z_arr = np.asarray(ordered[z_col].fill_null(np.nan).to_numpy(), dtype=np.float64)

    n = len(ordered)
    ema = np.full(n, np.nan, dtype=np.float64)
    alpha = 2.0 / (float(span) + 1.0)
    omp = 1.0 - alpha
    gap_lim = int(max_gap_bars)

    prev_sym = ""
    has_state = False
    prev_ema = 0.0
    prev_bi = -1

    for i in range(n):
        sym = str(sym_arr[i])
        if sym != prev_sym:
            prev_sym = sym
            has_state = False
            prev_ema = 0.0
            prev_bi = -1
        if not mask_arr[i]:
            continue
        zv = z_arr[i]
        if not np.isfinite(zv):
            continue
        bi = int(bi_arr[i])
        if (not has_state) or ((bi - prev_bi) > gap_lim):
            cur = zv
            has_state = True
        else:
            cur = alpha * zv + omp * prev_ema
        ema[i] = cur
        prev_ema = cur
        prev_bi = bi

    tmp = ordered.drop("__bi__").with_columns(pl.Series("__ema__", ema, dtype=pl.Float64).fill_nan(None))
    if clip is not None:
        return standardize_z_clipped_bar(tmp, "__ema__", out_col, mask_col, clip=clip).drop("__ema__")
    return tmp.rename({"__ema__": out_col}).sort(["bar_open_ts", "symbol"])


def _winsorized_ols_slope(zv: np.ndarray, rv: np.ndarray, q: float = 0.01, min_cs: int = 15) -> float:
    if len(zv) < min_cs:
        return np.nan
    zc = zv - np.mean(zv)
    denom = float(np.dot(zc, zc))
    if denom <= 1e-12:
        return np.nan
    lo, hi = np.quantile(rv, [q, 1.0 - q])
    rw = np.clip(rv, lo, hi)
    return float(np.dot(zc, rw - np.mean(rw)) / denom)


def _rank_mad_slope(zv: np.ndarray, rv: np.ndarray, min_cs: int = 15) -> float:
    if len(zv) < min_cs or float(np.std(zv)) <= 1e-12 or float(np.std(rv)) <= 1e-12:
        return np.nan
    rho = float(spearmanr(zv, rv).statistic)
    if not np.isfinite(rho):
        return np.nan
    med = float(np.median(rv))
    mad = 1.4826 * float(np.median(np.abs(rv - med)))
    return float(rho * mad) if np.isfinite(mad) else np.nan


def _rank_wstd_slope(zv: np.ndarray, rv: np.ndarray, q: float = 0.01, min_cs: int = 15) -> float:
    if len(zv) < min_cs or float(np.std(zv)) <= 1e-12 or float(np.std(rv)) <= 1e-12:
        return np.nan
    rho = float(spearmanr(zv, rv).statistic)
    if not np.isfinite(rho):
        return np.nan
    lo, hi = np.quantile(rv, [q, 1.0 - q])
    wstd = float(np.std(np.clip(rv, lo, hi), ddof=0))
    return float(rho * wstd) if np.isfinite(wstd) else np.nan


def calibrate_mu_huber_causal(
    df_z: pl.DataFrame,
    z_col: str = "z_std",
    r_res_col: str = "r_res",
    exit_col: str = "exit_ts",
    window_bars: int = 270,       # 90 days
    prior_window_bars: int = 810, # 270 days
    purge_bars: int = 4,          # H + 1
    shrink: float = 0.5,
    method: str = "winsor_ols",   # "winsor_ols" (primary v1.0) or "rank_mad" (ablation)
    scale_mode: str = "mad",      # "mad" (default legacy) or "wstd" (1%/99% winsorized std)
    winsor_q: float = 0.01,
    min_cs: int = 15,
    enforce_exit_ts: bool = True,
) -> pl.DataFrame:
    """Strictly causal linear slope calibration enforcing BOTH s <= t - purge_bars AND exit_ts <= t."""
    ordered = df_z.sort(["bar_open_ts", "symbol"])
    n = len(ordered)
    if n == 0:
        return ordered.with_columns(
            pl.lit(0.0, dtype=pl.Float64).alias("cal_beta"),
            pl.lit(0.0, dtype=pl.Float64).alias("mu"),
        )

    ts_int = ordered["bar_open_ts"].to_physical().to_numpy().astype(np.int64, copy=False)
    can_open = ordered["can_open"].fill_null(False).to_numpy().astype(bool, copy=False)
    z_arr = np.asarray(ordered[z_col].fill_null(np.nan).to_numpy(), dtype=np.float64)
    r_arr = np.asarray(ordered[r_res_col].fill_null(np.nan).to_numpy(), dtype=np.float64)
    if enforce_exit_ts:
        if exit_col not in ordered.columns:
            raise KeyError(f"{exit_col!r} required when enforce_exit_ts=True")
        ex_int = ordered[exit_col].to_physical().fill_null(np.iinfo(np.int64).max).to_numpy().astype(np.int64, copy=False)
        ex_ok = ordered[exit_col].is_not_null().to_numpy().astype(bool, copy=False)
    else:
        ex_int = np.full(n, np.iinfo(np.int64).min, dtype=np.int64)
        ex_ok = np.ones(n, dtype=bool)

    bounds = [0]
    if n > 1:
        bounds.extend((np.flatnonzero(ts_int[1:] != ts_int[:-1]) + 1).tolist())
    bounds.append(n)
    n_bars = len(bounds) - 1

    bar_ts = np.empty(n_bars, dtype=np.int64)
    b_z: list[np.ndarray] = []
    b_r: list[np.ndarray] = []
    b_ex: list[np.ndarray] = []
    b_max_ex = np.full(n_bars, np.iinfo(np.int64).max, dtype=np.int64)

    for bi in range(n_bars):
        s, e = bounds[bi], bounds[bi + 1]
        bar_ts[bi] = ts_int[s]
        m = can_open[s:e] & np.isfinite(z_arr[s:e]) & np.isfinite(r_arr[s:e])
        if enforce_exit_ts:
            m = m & ex_ok[s:e]
        if int(np.sum(m)) < min_cs:
            b_z.append(np.empty(0, dtype=np.float64))
            b_r.append(np.empty(0, dtype=np.float64))
            b_ex.append(np.empty(0, dtype=np.int64))
            b_max_ex[bi] = np.iinfo(np.int64).min
        else:
            b_z.append(z_arr[s:e][m])
            b_r.append(r_arr[s:e][m])
            ev = ex_int[s:e][m]
            b_ex.append(ev)
            b_max_ex[bi] = int(np.max(ev)) if enforce_exit_ts else np.iinfo(np.int64).min

    if method == "winsor_ols":
        slope_fn = lambda zv, rv: _winsorized_ols_slope(zv, rv, q=winsor_q, min_cs=min_cs)
    elif scale_mode == "wstd":
        slope_fn = lambda zv, rv: _rank_wstd_slope(zv, rv, q=winsor_q, min_cs=min_cs)
    else:
        slope_fn = lambda zv, rv: _rank_mad_slope(zv, rv, min_cs=min_cs)

    fin = np.zeros(n_bars, dtype=bool)
    fin_beta = np.full(n_bars, np.nan, dtype=np.float64)
    pending: list[int] = []
    cal_beta_bar = np.zeros(n_bars, dtype=np.float64)
    max_win = max(int(window_bars), int(prior_window_bars))

    for bi in range(n_bars):
        cur_t = int(bar_ts[bi])
        nm = bi - int(purge_bars)
        if nm >= 0:
            if (not enforce_exit_ts) or (b_max_ex[nm] <= cur_t):
                fin_beta[nm] = slope_fn(b_z[nm], b_r[nm])
                fin[nm] = True
            else:
                pending.append(nm)
        if pending:
            still: list[int] = []
            for si in pending:
                if b_max_ex[si] <= cur_t:
                    fin_beta[si] = slope_fn(b_z[si], b_r[si])
                    fin[si] = True
                else:
                    still.append(si)
            pending = still
        if nm < 0:
            continue

        rec: list[float] = []
        for si in range(nm, -1, -1):
            if fin[si]:
                bv = fin_beta[si]
            else:
                mm = b_ex[si] <= cur_t
                bv = slope_fn(b_z[si][mm], b_r[si][mm])
            if np.isfinite(bv):
                rec.append(float(bv))
                if len(rec) >= max_win:
                    break
        if rec:
            ms = float(np.mean(rec[: int(window_bars)]))
            mp = float(np.mean(rec[: int(prior_window_bars)]))
            cal_beta_bar[bi] = max(0.0, float(shrink) * ms + (1.0 - float(shrink)) * mp)

    cal_all = np.zeros(n, dtype=np.float64)
    for bi in range(n_bars):
        s, e = bounds[bi], bounds[bi + 1]
        cal_all[s:e] = cal_beta_bar[bi]

    z_safe = np.where(np.isfinite(z_arr), z_arr, 0.0)
    mu_all = cal_all * z_safe
    return ordered.with_columns(
        pl.Series("cal_beta", cal_all, dtype=pl.Float64),
        pl.Series("mu", mu_all, dtype=pl.Float64),
    )
