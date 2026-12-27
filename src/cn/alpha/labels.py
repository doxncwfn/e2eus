"""Open-to-open A-share forward labels with limit-up/down roll-forward & QR residualization."""

from __future__ import annotations

import numpy as np
import polars as pl
from scipy.stats import norm, rankdata

from cn.config import (
    BETA_MIN_OBS,
    BETA_WINDOW_DAYS,
    DEFAULT_HORIZON,
    DELIST_STRESS_PENALTY,
    HUBER_CLIP,
    VOL_20_WINDOW,
    VOL_60_WINDOW,
)


def compute_cn_exposures(
    df_univ: pl.DataFrame,
    df_bench: pl.DataFrame | None = None,
    beta_window: int = BETA_WINDOW_DAYS,
    beta_min_obs: int = BETA_MIN_OBS,
    vol_60_window: int = VOL_60_WINDOW,
    vol_20_window: int = VOL_20_WINDOW,
) -> pl.DataFrame:
    """Compute strictly causal exposures: beta_252d, vol_60d, vol_20d, sigma_res_20d, log_float_mktcap."""
    ordered = df_univ.sort(["symbol", "trade_date"])

    # Daily stock return strictly between active consecutive days (prevents halt-jump explosions)
    ordered = ordered.with_columns(
        pl.col("is_suspended").shift(1).over("symbol").fill_null(True).alias("__prev_susp__"),
        pl.col("adj_close").shift(1).over("symbol").alias("__prev_adj_c__"),
    ).with_columns(
        pl.when(
            (~pl.col("is_suspended"))
            & (~pl.col("__prev_susp__"))
            & pl.col("adj_close").is_not_null()
            & (pl.col("adj_close") > 0.0)
            & pl.col("__prev_adj_c__").is_not_null()
            & (pl.col("__prev_adj_c__") > 0.0)
        )
        .then(pl.col("adj_close") / pl.col("__prev_adj_c__") - 1.0)
        .otherwise(pl.lit(None, dtype=pl.Float64))
        .alias("__ret_1d_active__")
    )

    # Attach causal benchmark return
    if df_bench is not None and len(df_bench) > 0:
        b = df_bench.select(["trade_date", "bench_ret"]).sort("trade_date")
        ordered = ordered.join(b, on="trade_date", how="left")
    elif "bench_ret" not in ordered.columns:
        # Cross-sectional mean active return fallback (for synthetic tests without external index)
        bm = ordered.group_by("trade_date").agg(pl.col("__ret_1d_active__").mean().alias("bench_ret"))
        ordered = ordered.join(bm, on="trade_date", how="left")

    ordered = ordered.sort(["symbol", "trade_date"])

    # Vectorized causal rolling beta_252d via numpy prefix sums per symbol
    n = len(ordered)
    beta_arr = np.full(n, np.nan, dtype=np.float64)
    if n > 0:
        sym_arr = ordered["symbol"].to_numpy()
        r_arr = np.asarray(ordered["__ret_1d_active__"].fill_null(np.nan).to_numpy(), dtype=np.float64)
        b_arr = np.asarray(ordered["bench_ret"].fill_null(np.nan).to_numpy(), dtype=np.float64)

        starts = [0]
        if n > 1:
            starts.extend((np.flatnonzero(sym_arr[1:] != sym_arr[:-1]) + 1).tolist())
        ends = starts[1:] + [n]

        w = int(beta_window)
        m_req = int(beta_min_obs)
        for s0, s1 in zip(starts, ends):
            rs = r_arr[s0:s1]
            bs = b_arr[s0:s1]
            ok = np.isfinite(rs) & np.isfinite(bs)
            if int(np.sum(ok)) < m_req:
                continue
            r0 = np.where(ok, rs, 0.0)
            b0 = np.where(ok, bs, 0.0)
            c_n = np.concatenate(([0.0], np.cumsum(ok.astype(np.float64))))
            c_r = np.concatenate(([0.0], np.cumsum(r0)))
            c_b = np.concatenate(([0.0], np.cumsum(b0)))
            c_rb = np.concatenate(([0.0], np.cumsum(r0 * b0)))
            c_b2 = np.concatenate(([0.0], np.cumsum(b0 * b0)))

            idx = np.arange(1, len(rs) + 1)
            lo = np.maximum(0, idx - w)
            cnt = c_n[idx] - c_n[lo]
            sr = c_r[idx] - c_r[lo]
            sb = c_b[idx] - c_b[lo]
            srb = c_rb[idx] - c_rb[lo]
            sb2 = c_b2[idx] - c_b2[lo]

            valid = cnt >= m_req
            denom = np.where(valid, sb2 - (sb * sb) / np.where(valid, cnt, 1.0), 0.0)
            num = srb - (sr * sb) / np.where(valid, cnt, 1.0)
            ok_d = valid & (denom > 1e-12)
            out_b = np.full(len(rs), np.nan, dtype=np.float64)
            out_b[ok_d] = np.clip(num[ok_d] / denom[ok_d], -3.0, 5.0)
            beta_arr[s0:s1] = out_b

    has_fmcap = "float_mktcap" in ordered.columns
    fmcap_expr = (
        pl.when(pl.col("float_mktcap").is_not_null() & pl.col("float_mktcap").is_finite() & (pl.col("float_mktcap") > 0.0))
        .then(pl.col("float_mktcap").log())
        .otherwise(pl.lit(None, dtype=pl.Float64))
        if has_fmcap
        else pl.lit(None, dtype=pl.Float64)
    )

    out = (
        ordered.with_columns(
            pl.Series("beta_252d", beta_arr, dtype=pl.Float64).fill_nan(None),
            fmcap_expr.alias("log_float_mktcap"),
            pl.col("__ret_1d_active__").rolling_std(window_size=vol_60_window, min_samples=20).over("symbol").alias("vol_60d"),
            pl.col("__ret_1d_active__").rolling_std(window_size=vol_20_window, min_samples=10).over("symbol").alias("vol_20d"),
        )
        .with_columns(
            (
                pl.col("__ret_1d_active__")
                - pl.col("beta_252d").fill_null(1.0) * pl.col("bench_ret").fill_null(0.0)
            ).alias("__res_1d__")
        )
        .with_columns(
            pl.col("__res_1d__")
            .rolling_std(window_size=vol_20_window, min_samples=10)
            .over("symbol")
            .clip(lower_bound=1e-4)
            .alias("sigma_res_20d")
        )
        .drop(["__prev_susp__", "__prev_adj_c__", "__ret_1d_active__", "__res_1d__"])
        .sort(["trade_date", "symbol"])
    )
    return out


def compute_cn_forward_returns(
    df_exp: pl.DataFrame,
    horizon: int = DEFAULT_HORIZON,
    delist_penalty: float = DELIST_STRESS_PENALTY,
) -> pl.DataFrame:
    """Compute exact adjusted open-to-open forward return with limit-up/down & delist handling.

    Timeline for signal observed at close of day ``t``:
      - Enter at ``adj_open[t+1]``; block if suspended or ``is_open_limit_up[t+1]`` -> ``unfilled``.
      - Nominal exit at ``tau0 = t + H + 1``; roll forward if suspended or ``is_open_limit_down[tau]``.
      - Delisting inside window: truncate at last active trading day close with ``-delist_penalty``.
      - Always record exact realized ``exit_date`` for strict causal calibration & Vault censoring.
    """
    ordered = df_exp.sort(["symbol", "trade_date"])
    n = len(ordered)
    fwd_ret = np.full(n, np.nan, dtype=np.float64)
    unfilled = np.zeros(n, dtype=bool)
    rolled_fwd = np.zeros(n, dtype=bool)
    delist_trunc = np.zeros(n, dtype=bool)
    censored = np.zeros(n, dtype=bool)
    status_list = ["skipped"] * n
    exit_ord = np.full(n, -1, dtype=np.int32)

    if n == 0:
        return ordered.with_columns(
            pl.lit(None, dtype=pl.Float64).alias("fwd_ret"),
            pl.lit(False).alias("label_unfilled"),
            pl.lit(False).alias("label_rolled_forward"),
            pl.lit(False).alias("label_delist_truncated"),
            pl.lit(False).alias("label_censored"),
            pl.lit("skipped").alias("label_status"),
            pl.lit(None, dtype=pl.Date).alias("exit_date"),
        )

    sym_arr = ordered["symbol"].to_numpy()
    adj_o = np.asarray(ordered["adj_open"].fill_null(np.nan).to_numpy(), dtype=np.float64)
    adj_c = np.asarray(ordered["adj_close"].fill_null(np.nan).to_numpy(), dtype=np.float64)
    is_susp = ordered["is_suspended"].fill_null(False).to_numpy().astype(bool, copy=False)
    op_up = ordered["is_open_limit_up"].fill_null(False).to_numpy().astype(bool, copy=False)
    op_dn = ordered["is_open_limit_down"].fill_null(False).to_numpy().astype(bool, copy=False)
    is_term = (
        ordered["is_terminal_day"].fill_null(False).to_numpy().astype(bool, copy=False)
        if "is_terminal_day" in ordered.columns
        else np.zeros(n, dtype=bool)
    )
    dt_int = ordered["trade_date"].to_physical().to_numpy().astype(np.int32, copy=False)

    starts = [0]
    if n > 1:
        starts.extend((np.flatnonzero(sym_arr[1:] != sym_arr[:-1]) + 1).tolist())
    ends = starts[1:] + [n]

    h = int(horizon)
    pen = float(delist_penalty)

    for s0, s1 in zip(starts, ends):
        m = s1 - s0
        o = adj_o[s0:s1]
        c = adj_c[s0:s1]
        su = is_susp[s0:s1]
        up = op_up[s0:s1]
        dn = op_dn[s0:s1]
        tm = is_term[s0:s1]
        di = dt_int[s0:s1]

        seg_is_delist = bool(tm[-1])
        active = (~su) & np.isfinite(c) & (c > 0.0)
        can_exit_open = (~su) & (~dn) & np.isfinite(o) & (o > 0.0)
        can_enter_open = (~su) & (~up) & np.isfinite(o) & (o > 0.0)

        for i in range(m):
            g = s0 + i
            ent = i + 1
            if ent >= m:
                censored[g] = True
                status_list[g] = "censored"
                continue
            if not can_enter_open[ent]:
                unfilled[g] = True
                status_list[g] = "unfilled"
                continue

            entry_px = o[ent]
            tau0 = i + h + 1

            # Normal & roll-forward exit search
            found_tau = -1
            if tau0 < m:
                for tau in range(tau0, m):
                    if can_exit_open[tau]:
                        found_tau = tau
                        break
            if found_tau >= 0:
                fwd_ret[g] = o[found_tau] / entry_px - 1.0
                exit_ord[g] = di[found_tau]
                if found_tau > tau0:
                    rolled_fwd[g] = True
                    status_list[g] = "rolled_forward"
                else:
                    status_list[g] = "valid"
            elif seg_is_delist:
                # Truncate at last active trading day >= ent with liquidation penalty
                last_act = -1
                for k in range(m - 1, ent - 1, -1):
                    if active[k]:
                        last_act = k
                        break
                if last_act >= ent:
                    fwd_ret[g] = (c[last_act] * (1.0 - pen)) / entry_px - 1.0
                    exit_ord[g] = di[last_act]
                    delist_trunc[g] = True
                    status_list[g] = "delist_truncated"
                else:
                    unfilled[g] = True
                    status_list[g] = "unfilled"
            else:
                censored[g] = True
                status_list[g] = "censored"

    exit_date_s = (
        pl.Series("__ex__", exit_ord, dtype=pl.Int32)
        .cast(pl.Date)
    )
    exit_date_s = pl.DataFrame({"e": exit_date_s, "m": pl.Series("m", exit_ord >= 0)}).select(
        pl.when(pl.col("m")).then(pl.col("e")).otherwise(pl.lit(None, dtype=pl.Date)).alias("exit_date")
    )["exit_date"]

    return ordered.with_columns(
        pl.Series("fwd_ret", fwd_ret, dtype=pl.Float64).fill_nan(None),
        pl.Series("label_unfilled", unfilled, dtype=pl.Boolean),
        pl.Series("label_rolled_forward", rolled_fwd, dtype=pl.Boolean),
        pl.Series("label_delist_truncated", delist_trunc, dtype=pl.Boolean),
        pl.Series("label_censored", censored, dtype=pl.Boolean),
        pl.Series("label_status", status_list, dtype=pl.String),
        exit_date_s,
    ).sort(["trade_date", "symbol"])


def _gauss_rank_1d(vals: np.ndarray) -> np.ndarray:
    n = len(vals)
    if n < 3:
        return np.full(n, np.nan, dtype=np.float64)
    ranks = rankdata(vals, method="average")
    u = np.clip(ranks / (float(n) + 1.0), 1e-6, 1.0 - 1e-6)
    return norm.ppf(u)


def residualize_cn_targets(
    df_lbl: pl.DataFrame,
    horizon: int = DEFAULT_HORIZON,
    huber_clip: float = HUBER_CLIP,
    min_cs: int = 15,
    orth_tol: float = 1e-8,
    as_of_date: date | None = None,
    exclude_rolled_forward_from_fit: bool = True,
) -> pl.DataFrame:
    """Non-singular QR/lstsq cross-sectional residualization against [beta, size, vol, CSRC-L1 dummies].

    Strictly causal when ``exclude_rolled_forward_from_fit=True``: OLS betas and GaussRank
    distributions are computed exclusively on non-rolled-forward matured rows so future
    halts/limit-downs extending ``exit_date > T`` never contaminate matured dates ``<= T-(H+1)``.
    """
    ordered = df_lbl.sort(["trade_date", "symbol"])
    n = len(ordered)
    r_res = np.full(n, np.nan, dtype=np.float64)
    y_huber = np.full(n, np.nan, dtype=np.float64)
    y_rank = np.full(n, np.nan, dtype=np.float64)

    if n == 0:
        return ordered.with_columns(
            pl.lit(None, dtype=pl.Float64).alias("r_res"),
            pl.lit(None, dtype=pl.Float64).alias("y_huber"),
            pl.lit(None, dtype=pl.Float64).alias("y_rank"),
        )

    dt_int = ordered["trade_date"].to_physical().to_numpy().astype(np.int32, copy=False)
    can_buy = ordered["can_buy"].fill_null(False).to_numpy().astype(bool, copy=False)
    fwd = np.asarray(ordered["fwd_ret"].fill_null(np.nan).to_numpy(), dtype=np.float64)
    beta = np.asarray(ordered["beta_252d"].fill_null(np.nan).to_numpy(), dtype=np.float64)
    lsize = np.asarray(ordered["log_float_mktcap"].fill_null(np.nan).to_numpy(), dtype=np.float64)
    vol60 = np.asarray(ordered["vol_60d"].fill_null(np.nan).to_numpy(), dtype=np.float64)
    sig20 = np.asarray(ordered["sigma_res_20d"].fill_null(np.nan).to_numpy(), dtype=np.float64)
    ind_col = (
        ordered["industry_l1"].fill_null("UNKNOWN").to_numpy()
        if "industry_l1" in ordered.columns
        else np.full(n, "UNKNOWN", dtype=object)
    )
    rolled_fwd = (
        ordered["label_rolled_forward"].fill_null(False).to_numpy().astype(bool, copy=False)
        if "label_rolled_forward" in ordered.columns
        else np.zeros(n, dtype=bool)
    )
    delist_trunc = (
        ordered["label_delist_truncated"].fill_null(False).to_numpy().astype(bool, copy=False)
        if "label_delist_truncated" in ordered.columns
        else np.zeros(n, dtype=bool)
    )
    if as_of_date is not None and "exit_date" in ordered.columns:
        ex_ok = (
            ordered.select(
                (pl.col("exit_date").is_not_null() & (pl.col("exit_date") <= pl.lit(as_of_date))).alias("__ok__")
            )["__ok__"]
            .to_numpy()
            .astype(bool, copy=False)
        )
    else:
        ex_ok = np.ones(n, dtype=bool)

    bounds = [0]
    if n > 1:
        bounds.extend((np.flatnonzero(dt_int[1:] != dt_int[:-1]) + 1).tolist())
    bounds.append(n)

    sqrt_h = float(np.sqrt(max(1, int(horizon))))
    max_orth_seen = 0.0

    for bi in range(len(bounds) - 1):
        s, e = bounds[bi], bounds[bi + 1]
        base_m = can_buy[s:e] & np.isfinite(fwd[s:e]) & ex_ok[s:e]
        if exclude_rolled_forward_from_fit:
            fit_m = base_m & (~rolled_fwd[s:e]) & (~delist_trunc[s:e])
        else:
            fit_m = base_m
        fit_idx = np.flatnonzero(fit_m)
        all_idx = np.flatnonzero(base_m)
        if len(fit_idx) < min_cs:
            continue

        # Map fit indices inside all_idx for exact projection on all valid rows without pooling into OLS/GaussRank
        fit_in_all = ~rolled_fwd[s:e][all_idx] & ~delist_trunc[s:e][all_idx] if exclude_rolled_forward_from_fit else np.ones(len(all_idx), dtype=bool)

        y_all = fwd[s:e][all_idx]
        y_fit = y_all[fit_in_all]
        cols_all: list[np.ndarray] = []
        for raw in (beta[s:e][all_idx], lsize[s:e][all_idx], vol60[s:e][all_idx]):
            raw_fit = raw[fit_in_all]
            fin_fit = np.isfinite(raw_fit)
            if int(np.sum(fin_fit)) >= 2:
                med = float(np.median(raw_fit[fin_fit]))
                filled_fit = np.where(fin_fit, raw_fit, med)
                mu_f = float(np.mean(filled_fit))
                sd_f = float(np.std(filled_fit, ddof=0))
                if sd_f > 1e-12:
                    filled_all = np.where(np.isfinite(raw), raw, med)
                    cols_all.append(np.clip((filled_all - mu_f) / sd_f, -5.0, 5.0))

        # Present CSRC-L1 industry dummies fitted on fit rows (no separate intercept -> avoids rank deficiency)
        inds_all = ind_col[s:e][all_idx]
        inds_fit = inds_all[fit_in_all]
        uniq_inds = sorted(set(str(x) for x in inds_fit))
        for code in uniq_inds:
            d_all = (inds_all == code).astype(np.float64)
            if np.any(d_all[fit_in_all] > 0.0):
                cols_all.append(d_all)

        x_all = np.column_stack(cols_all)
        x_fit = x_all[fit_in_all]
        coef, *_ = np.linalg.lstsq(x_fit, y_fit, rcond=None)
        res_fit = y_fit - x_fit @ coef
        res_all = y_all - x_all @ coef

        orth = float(np.max(np.abs(x_fit.T @ res_fit)))
        if orth > max_orth_seen:
            max_orth_seen = orth
        if orth >= orth_tol:
            raise AssertionError(f"QR residualization orthogonality violated: max|X^T r_res|={orth:.3e} >= {orth_tol:.1e}")

        # Populate r_res and y_huber using strictly fit-row median sigma
        sig_all = sig20[s:e][all_idx]
        sig_fit = sig_all[fit_in_all]
        sig_fit_safe = np.where(np.isfinite(sig_fit) & (sig_fit > 1e-4), sig_fit, np.nan)
        med_sig = float(np.nanmedian(sig_fit_safe)) if np.any(np.isfinite(sig_fit_safe)) else 0.02
        sig_all_safe = np.where(np.isfinite(sig_all) & (sig_all > 1e-4), sig_all, max(med_sig, 1e-4)) * sqrt_h

        r_res[s + all_idx] = res_all
        y_huber[s + all_idx] = np.clip(res_all / sig_all_safe, -float(huber_clip), float(huber_clip))
        if exclude_rolled_forward_from_fit:
            y_rank[s + all_idx[fit_in_all]] = _gauss_rank_1d(res_fit)
        else:
            y_rank[s + all_idx] = _gauss_rank_1d(res_all)

    return ordered.with_columns(
        pl.Series("r_res", r_res, dtype=pl.Float64).fill_nan(None),
        pl.Series("y_huber", y_huber, dtype=pl.Float64).fill_nan(None),
        pl.Series("y_rank", y_rank, dtype=pl.Float64).fill_nan(None),
    )
