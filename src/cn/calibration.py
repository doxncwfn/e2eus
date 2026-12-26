"""Strictly causal signal smoothing & robust Rank-IC calibration for src/cn."""

from __future__ import annotations

import numpy as np
import polars as pl
from scipy.stats import spearmanr

from cn.config import DEFAULT_HORIZON


def standardize_z_clipped_day(
    df: pl.DataFrame,
    z_col: str = "z_raw",
    out_col: str = "z_std",
    mask_col: str = "can_buy",
    clip: float = 3.5,
) -> pl.DataFrame:
    """Cross-sectionally standardize, clip at [-clip, +clip], and re-standardize per day on ``mask_col``."""
    valid = pl.col(mask_col).fill_null(False) & pl.col(z_col).is_not_null() & pl.col(z_col).is_finite()
    s1 = df.filter(valid).group_by("trade_date").agg(
        pl.col(z_col).mean().alias("__m1__"),
        pl.col(z_col).std(ddof=0).alias("__s1__"),
    )
    c1 = (
        df.join(s1, on="trade_date", how="left")
        .with_columns(
            pl.when(valid & pl.col("__s1__").is_not_null() & (pl.col("__s1__") > 1e-12))
            .then(((pl.col(z_col) - pl.col("__m1__")) / pl.col("__s1__")).clip(-float(clip), float(clip)))
            .otherwise(pl.lit(None, dtype=pl.Float64))
            .alias("__zc__")
        )
        .drop(["__m1__", "__s1__"])
    )
    v2 = pl.col(mask_col).fill_null(False) & pl.col("__zc__").is_not_null() & pl.col("__zc__").is_finite()
    s2 = c1.filter(v2).group_by("trade_date").agg(
        pl.col("__zc__").mean().alias("__m2__"),
        pl.col("__zc__").std(ddof=0).alias("__s2__"),
    )
    return (
        c1.join(s2, on="trade_date", how="left")
        .with_columns(
            pl.when(v2 & pl.col("__s2__").is_not_null() & (pl.col("__s2__") > 1e-12))
            .then((pl.col("__zc__") - pl.col("__m2__")) / pl.col("__s2__"))
            .otherwise(pl.lit(None, dtype=pl.Float64))
            .alias(out_col)
        )
        .drop(["__zc__", "__m2__", "__s2__"])
        .sort(["trade_date", "symbol"])
    )


def smooth_signal_ema_causal(
    df: pl.DataFrame,
    z_col: str = "z_std",
    out_col: str = "z_ema",
    mask_col: str = "can_buy",
    span: int = 3,
    max_gap_days: int = 5,
    clip: float | None = 3.5,
) -> pl.DataFrame:
    """Strictly causal per-symbol EMA smoothing (reset when trading-day gap > max_gap_days)."""
    if len(df) == 0:
        return df.with_columns(pl.lit(None, dtype=pl.Float64).alias(out_col))

    if int(span) <= 1:
        if clip is not None:
            return standardize_z_clipped_day(df, z_col=z_col, out_col=out_col, mask_col=mask_col, clip=clip)
        return df.with_columns(pl.col(z_col).cast(pl.Float64).alias(out_col)).sort(["trade_date", "symbol"])

    unique_dt = df["trade_date"].unique().sort()
    dt_map = pl.DataFrame({"trade_date": unique_dt, "__di__": np.arange(len(unique_dt), dtype=np.int32)})
    ordered = df.join(dt_map, on="trade_date", how="left").sort(["symbol", "trade_date"])

    sym_arr = ordered["symbol"].to_numpy()
    di_arr = ordered["__di__"].to_numpy().astype(np.int32, copy=False)
    mask_arr = ordered[mask_col].fill_null(False).to_numpy().astype(bool, copy=False)
    z_arr = np.asarray(ordered[z_col].fill_null(np.nan).to_numpy(), dtype=np.float64)

    n = len(ordered)
    ema = np.full(n, np.nan, dtype=np.float64)
    alpha = 2.0 / (float(span) + 1.0)
    omp = 1.0 - alpha
    gap_lim = int(max_gap_days)

    prev_sym = ""
    has_state = False
    prev_ema = 0.0
    prev_di = -1

    for i in range(n):
        sym = str(sym_arr[i])
        if sym != prev_sym:
            prev_sym = sym
            has_state = False
            prev_ema = 0.0
            prev_di = -1
        if not mask_arr[i]:
            continue
        zv = z_arr[i]
        if not np.isfinite(zv):
            continue
        di = int(di_arr[i])
        if (not has_state) or ((di - prev_di) > gap_lim):
            cur = zv
            has_state = True
        else:
            cur = alpha * zv + omp * prev_ema
        ema[i] = cur
        prev_ema = cur
        prev_di = di

    tmp = ordered.drop("__di__").with_columns(pl.Series("__ema__", ema, dtype=pl.Float64).fill_nan(None))
    if clip is not None:
        return standardize_z_clipped_day(tmp, "__ema__", out_col, mask_col, clip=clip).drop("__ema__")
    return tmp.rename({"__ema__": out_col}).sort(["trade_date", "symbol"])


def _rank_wstd_slope(zv: np.ndarray, uv: np.ndarray, q: float = 0.01, min_cs: int = 30) -> float:
    if len(zv) < min_cs or float(np.std(zv)) <= 1e-12 or float(np.std(uv)) <= 1e-12:
        return np.nan
    rho = float(spearmanr(zv, uv).statistic)
    if not np.isfinite(rho):
        return np.nan
    lo, hi = np.quantile(uv, [q, 1.0 - q])
    wstd = float(np.std(np.clip(uv, lo, hi), ddof=0))
    return float(rho * wstd) if np.isfinite(wstd) else np.nan


def _rank_mad_slope(zv: np.ndarray, uv: np.ndarray, min_cs: int = 30) -> float:
    if len(zv) < min_cs or float(np.std(zv)) <= 1e-12 or float(np.std(uv)) <= 1e-12:
        return np.nan
    rho = float(spearmanr(zv, uv).statistic)
    if not np.isfinite(rho):
        return np.nan
    med = float(np.median(uv))
    mad = 1.4826 * float(np.median(np.abs(uv - med)))
    return float(rho * mad) if np.isfinite(mad) else np.nan


def calibrate_mu_robust_causal(
    df_z: pl.DataFrame,
    z_col: str = "z_ema",
    r_res_col: str = "r_res",
    sigma_col: str = "sigma_res_20d",
    exit_col: str = "exit_date",
    target_type: str = "y_huber",
    horizon: int = DEFAULT_HORIZON,
    window_days: int = 242,
    prior_window_days: int = 726,
    purge_days: int | None = None,
    shrink: float = 0.5,
    scale_mode: str = "wstd",
    winsor_q: float = 0.01,
    min_cs: int = 30,
    enforce_exit_date: bool = True,
) -> pl.DataFrame:
    """Strictly causal robust Rank-IC calibration enforcing BOTH s <= t - (H+1) AND exit_date <= t.

    - ``scale_mode="wstd"`` (Primary): ``Rank-IC * Std(clip(u, 1%, 99%))``
    - ``scale_mode="mad"`` (Ablation): ``Rank-IC * 1.4826 * MAD(u)``
    - ``target_type="y_huber"``: ``u = r_res / (max(sigma_res_20d, 1e-4) * sqrt(H))``
    - ``target_type="y_rank"``: ``u = r_res``
    """
    if target_type not in ("y_huber", "y_rank"):
        raise ValueError(f"Unknown target_type: {target_type!r}")
    if scale_mode not in ("wstd", "mad"):
        raise ValueError(f"Unknown scale_mode: {scale_mode!r}")

    ordered = df_z.sort(["trade_date", "symbol"])
    n = len(ordered)
    if n == 0:
        return ordered.with_columns(
            pl.lit(0.0, dtype=pl.Float64).alias("cal_beta"),
            pl.lit(0.0, dtype=pl.Float64).alias("mu"),
        )

    eff_purge = int(horizon) + 1 if purge_days is None else int(purge_days)
    sqrt_h = float(np.sqrt(max(1, int(horizon))))

    dt_int = ordered["trade_date"].to_physical().to_numpy().astype(np.int32, copy=False)
    can_buy = ordered["can_buy"].fill_null(False).to_numpy().astype(bool, copy=False)
    z_arr = np.asarray(ordered[z_col].fill_null(np.nan).to_numpy(), dtype=np.float64)
    r_arr = np.asarray(ordered[r_res_col].fill_null(np.nan).to_numpy(), dtype=np.float64)

    if target_type == "y_huber":
        if sigma_col not in ordered.columns:
            raise KeyError(f"{sigma_col!r} required for target_type='y_huber'")
        sig_raw = np.asarray(ordered[sigma_col].fill_null(np.nan).to_numpy(), dtype=np.float64)
        sig_h = np.where(np.isfinite(sig_raw), np.maximum(sig_raw, 1e-4), np.nan) * sqrt_h
        u_arr = np.where(np.isfinite(r_arr) & np.isfinite(sig_h), r_arr / sig_h, np.nan)
    else:
        sig_h = np.ones(n, dtype=np.float64)
        u_arr = r_arr

    if enforce_exit_date:
        if exit_col not in ordered.columns:
            raise KeyError(f"{exit_col!r} required when enforce_exit_date=True")
        ex_int = ordered[exit_col].to_physical().fill_null(np.iinfo(np.int32).max).to_numpy().astype(np.int32, copy=False)
        ex_ok = ordered[exit_col].is_not_null().to_numpy().astype(bool, copy=False)
    else:
        ex_int = np.full(n, np.iinfo(np.int32).min, dtype=np.int32)
        ex_ok = np.ones(n, dtype=bool)

    bounds = [0]
    if n > 1:
        bounds.extend((np.flatnonzero(dt_int[1:] != dt_int[:-1]) + 1).tolist())
    bounds.append(n)
    n_bars = len(bounds) - 1

    bar_dt = np.empty(n_bars, dtype=np.int32)
    b_z: list[np.ndarray] = []
    b_u: list[np.ndarray] = []
    b_ex: list[np.ndarray] = []
    b_max_ex = np.full(n_bars, np.iinfo(np.int32).max, dtype=np.int32)

    for bi in range(n_bars):
        s, e = bounds[bi], bounds[bi + 1]
        bar_dt[bi] = dt_int[s]
        m = can_buy[s:e] & np.isfinite(z_arr[s:e]) & np.isfinite(u_arr[s:e])
        if enforce_exit_date:
            m = m & ex_ok[s:e]
        if int(np.sum(m)) < min_cs:
            b_z.append(np.empty(0, dtype=np.float64))
            b_u.append(np.empty(0, dtype=np.float64))
            b_ex.append(np.empty(0, dtype=np.int32))
            b_max_ex[bi] = np.iinfo(np.int32).min
        else:
            b_z.append(z_arr[s:e][m])
            b_u.append(u_arr[s:e][m])
            ev = ex_int[s:e][m]
            b_ex.append(ev)
            b_max_ex[bi] = int(np.max(ev)) if enforce_exit_date else np.iinfo(np.int32).min

    if scale_mode == "wstd":
        slope_fn = lambda zv, uv: _rank_wstd_slope(zv, uv, q=winsor_q, min_cs=min_cs)
    else:
        slope_fn = lambda zv, uv: _rank_mad_slope(zv, uv, min_cs=min_cs)

    fin = np.zeros(n_bars, dtype=bool)
    fin_beta = np.full(n_bars, np.nan, dtype=np.float64)
    pending: list[int] = []
    cal_beta_bar = np.zeros(n_bars, dtype=np.float64)
    max_win = max(int(window_days), int(prior_window_days))

    for bi in range(n_bars):
        cur_d = int(bar_dt[bi])
        nm = bi - eff_purge
        if nm >= 0:
            if (not enforce_exit_date) or (b_max_ex[nm] <= cur_d):
                fin_beta[nm] = slope_fn(b_z[nm], b_u[nm])
                fin[nm] = True
            else:
                pending.append(nm)
        if pending:
            still: list[int] = []
            for si in pending:
                if b_max_ex[si] <= cur_d:
                    fin_beta[si] = slope_fn(b_z[si], b_u[si])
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
                mm = b_ex[si] <= cur_d
                bv = slope_fn(b_z[si][mm], b_u[si][mm])
            if np.isfinite(bv):
                rec.append(float(bv))
                if len(rec) >= max_win:
                    break
        if rec:
            ms = float(np.mean(rec[: int(window_days)]))
            mp = float(np.mean(rec[: int(prior_window_days)]))
            cal_beta_bar[bi] = max(0.0, float(shrink) * ms + (1.0 - float(shrink)) * mp)

    cal_all = np.zeros(n, dtype=np.float64)
    for bi in range(n_bars):
        s, e = bounds[bi], bounds[bi + 1]
        cal_all[s:e] = cal_beta_bar[bi]

    z_safe = np.where(np.isfinite(z_arr), z_arr, 0.0)
    if target_type == "y_huber":
        sig_safe = np.where(np.isfinite(sig_h), sig_h, 0.0)
        mu_all = cal_all * sig_safe * z_safe
    else:
        mu_all = cal_all * z_safe

    return ordered.with_columns(
        pl.Series("cal_beta", cal_all, dtype=pl.Float64),
        pl.Series("mu", mu_all, dtype=pl.Float64),
    )
