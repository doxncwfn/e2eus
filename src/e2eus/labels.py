"""Section 4: Tradable H=5 open-to-open labels (with gap-spanning & exit dates), exposures & QR residualization."""

from __future__ import annotations

import numpy as np
import polars as pl

from e2eus.config import (
    BETA_MIN_OBS,
    BETA_WINDOW,
    HORIZON,
    SIGMA_RES_WINDOW,
    WINSOR_LOWER_Q,
    WINSOR_UPPER_Q,
)
from e2eus.features import compute_gauss_rank_cross_sectional

_SQRT_H = float(np.sqrt(HORIZON))

# Mutually exclusive label_status codes (Pre-Phase 2 Item 5 reconciliation)
STATUS_VALID = 0
STATUS_UNFILLED = 1
STATUS_CENSORED = 2
STATUS_OTHER_DELIST_NULL_RET = 3
STATUS_OTHER_MID_NULL_RET = 4
STATUS_OTHER_EXIT_NULL_RET = 5
STATUS_OTHER_DELIST_ROW = 6
STATUS_SKIPPED = 127

LABEL_STATUS_NAMES: dict[int, str] = {
    STATUS_VALID: "valid",
    STATUS_UNFILLED: "unfilled",
    STATUS_CENSORED: "censored",
    STATUS_OTHER_DELIST_NULL_RET: "other_delist_null_ret",
    STATUS_OTHER_MID_NULL_RET: "other_mid_null_ret",
    STATUS_OTHER_EXIT_NULL_RET: "other_exit_null_ret",
    STATUS_OTHER_DELIST_ROW: "other_delist_row",
}


def _compute_fwd_returns_kernel(
    permno_arr: np.ndarray,
    open_arr: np.ndarray,
    close_arr: np.ndarray,
    ret_arr: np.ndarray,
    is_delist: np.ndarray,
    is_ba: np.ndarray,
    horizon: int,
    compute_mask: np.ndarray | None = None,
    date_int: np.ndarray | None = None,
    prev_date_int: np.ndarray | None = None,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Compute exact Section 4.1 forward open-to-open returns on arrays sorted by (permno, date).

    Step 0.3 (gap-spanning mid-window returns):
      When ``date_int`` and ``prev_date_int`` (epoch days from ``dlycaldt`` / ``dlyprevdt``)
      are supplied, a missing mid-window return does NOT drop the label if the next valid
      return explicitly spans the gap (``dlyprevdt[u] == last_valid_dt``).

    Returns eight arrays aligned with input rows:
      - ``fwd_ret`` (float64, NaN when invalid/unfilled/censored/other)
      - ``label_unfilled`` (bool)
      - ``label_delist_truncated`` (bool)
      - ``label_rolled_forward`` (bool)
      - ``label_censored`` (bool)
      - ``label_status_code`` (int8)
      - ``label_exit_date_int`` (int32, ``-1`` when no valid exit date)
      - ``label_gap_spanned`` (bool)
    """
    n = len(permno_arr)
    fwd_ret = np.full(n, np.nan, dtype=np.float64)
    label_unfilled = np.zeros(n, dtype=bool)
    label_delist_truncated = np.zeros(n, dtype=bool)
    label_rolled_forward = np.zeros(n, dtype=bool)
    label_censored = np.zeros(n, dtype=bool)
    status_code = np.full(n, STATUS_SKIPPED, dtype=np.int8)
    exit_date_int = np.full(n, -1, dtype=np.int32)
    label_gap_spanned = np.zeros(n, dtype=bool)

    if n == 0:
        return (
            fwd_ret,
            label_unfilled,
            label_delist_truncated,
            label_rolled_forward,
            label_censored,
            status_code,
            exit_date_int,
            label_gap_spanned,
        )

    use_gap_check = date_int is not None and prev_date_int is not None

    tradable = (
        np.isfinite(open_arr)
        & (open_arr > 0.0)
        & np.isfinite(close_arr)
        & (close_arr > 0.0)
        & (~is_ba)
        & (~is_delist)
    )
    valid_ret = np.isfinite(ret_arr)

    starts = np.empty(1, dtype=np.int64)
    starts[0] = 0
    if n > 1:
        changes = np.flatnonzero(permno_arr[1:] != permno_arr[:-1]) + 1
        starts = np.concatenate((starts, changes))
    ends = np.empty_like(starts)
    ends[:-1] = starts[1:]
    ends[-1] = n

    for seg_i in range(len(starts)):
        s0 = int(starts[seg_i])
        s1 = int(ends[seg_i])
        seg_len = s1 - s0

        if compute_mask is not None and not np.any(compute_mask[s0:s1]):
            continue

        o = open_arr[s0:s1]
        c = close_arr[s0:s1]
        r = ret_arr[s0:s1]
        dl = is_delist[s0:s1]
        tr = tradable[s0:s1]
        vr = valid_ret[s0:s1]
        cm = compute_mask[s0:s1] if compute_mask is not None else None
        dt_s = date_int[s0:s1] if use_gap_check else None
        pdt_s = prev_date_int[s0:s1] if use_gap_check else None

        for t in range(seg_len):
            if cm is not None and not cm[t]:
                continue
            g = s0 + t
            if dl[t]:
                status_code[g] = STATUS_OTHER_DELIST_ROW
                continue
            entry = t + 1
            if entry >= seg_len:
                label_censored[g] = True
                status_code[g] = STATUS_CENSORED
                continue
            if not tr[entry]:
                label_unfilled[g] = True
                status_code[g] = STATUS_UNFILLED
                continue

            entry_intraday = c[entry] / o[entry]
            target_exit = t + horizon + 1

            prod = entry_intraday
            has_open_gap = False
            spanned_gap = False
            last_valid_dt = int(dt_s[entry]) if dt_s is not None else -1
            fail_status = -1
            delisted_at = -1
            upper = min(target_exit, seg_len - 1)

            for s in range(t + 2, upper + 1):
                if dl[s]:
                    delisted_at = s
                    if not vr[s]:
                        fail_status = STATUS_OTHER_DELIST_NULL_RET
                    elif has_open_gap and (pdt_s is None or int(pdt_s[s]) != last_valid_dt):
                        fail_status = STATUS_OTHER_DELIST_NULL_RET
                    else:
                        if has_open_gap:
                            spanned_gap = True
                            has_open_gap = False
                        prod *= 1.0 + r[s]
                        if dt_s is not None:
                            last_valid_dt = int(dt_s[s])
                    break
                if s < target_exit:
                    if not vr[s]:
                        if use_gap_check:
                            has_open_gap = True
                            continue
                        fail_status = STATUS_OTHER_MID_NULL_RET
                        break
                    if has_open_gap:
                        if int(pdt_s[s]) == last_valid_dt:
                            spanned_gap = True
                            has_open_gap = False
                        else:
                            fail_status = STATUS_OTHER_MID_NULL_RET
                            break
                    prod *= 1.0 + r[s]
                    if dt_s is not None:
                        last_valid_dt = int(dt_s[s])

            if delisted_at != -1:
                label_delist_truncated[g] = True
                if fail_status != -1:
                    status_code[g] = fail_status
                else:
                    fwd_ret[g] = prod - 1.0
                    status_code[g] = STATUS_VALID
                    label_gap_spanned[g] = spanned_gap
                    if dt_s is not None:
                        exit_date_int[g] = int(dt_s[delisted_at])
                continue

            if fail_status != -1:
                status_code[g] = fail_status
                continue

            if target_exit >= seg_len:
                label_censored[g] = True
                status_code[g] = STATUS_CENSORED
                continue

            if tr[target_exit]:
                if not vr[target_exit]:
                    status_code[g] = STATUS_OTHER_EXIT_NULL_RET
                elif has_open_gap and (pdt_s is None or int(pdt_s[target_exit]) != last_valid_dt):
                    status_code[g] = STATUS_OTHER_MID_NULL_RET
                else:
                    if has_open_gap:
                        spanned_gap = True
                    exit_overnight = (1.0 + r[target_exit]) / (c[target_exit] / o[target_exit])
                    fwd_ret[g] = prod * exit_overnight - 1.0
                    status_code[g] = STATUS_VALID
                    label_gap_spanned[g] = spanned_gap
                    if dt_s is not None:
                        exit_date_int[g] = int(dt_s[target_exit])
                continue

            # Roll forward past missing/halted/BA exit open
            label_rolled_forward[g] = True
            found_exit = False
            for e in range(target_exit, seg_len):
                if dl[e]:
                    label_delist_truncated[g] = True
                    if not vr[e]:
                        status_code[g] = STATUS_OTHER_DELIST_NULL_RET
                    elif has_open_gap and (pdt_s is None or int(pdt_s[e]) != last_valid_dt):
                        status_code[g] = STATUS_OTHER_DELIST_NULL_RET
                    else:
                        if has_open_gap:
                            spanned_gap = True
                        prod *= 1.0 + r[e]
                        fwd_ret[g] = prod - 1.0
                        status_code[g] = STATUS_VALID
                        label_gap_spanned[g] = spanned_gap
                        if dt_s is not None:
                            exit_date_int[g] = int(dt_s[e])
                    found_exit = True
                    break
                if tr[e]:
                    if not vr[e]:
                        status_code[g] = STATUS_OTHER_EXIT_NULL_RET
                    elif has_open_gap and (pdt_s is None or int(pdt_s[e]) != last_valid_dt):
                        status_code[g] = STATUS_OTHER_MID_NULL_RET
                    else:
                        if has_open_gap:
                            spanned_gap = True
                        exit_overnight = (1.0 + r[e]) / (c[e] / o[e])
                        fwd_ret[g] = prod * exit_overnight - 1.0
                        status_code[g] = STATUS_VALID
                        label_gap_spanned[g] = spanned_gap
                        if dt_s is not None:
                            exit_date_int[g] = int(dt_s[e])
                    found_exit = True
                    break
                if not vr[e]:
                    if use_gap_check:
                        has_open_gap = True
                        continue
                    status_code[g] = STATUS_OTHER_MID_NULL_RET
                    found_exit = True
                    break
                if has_open_gap:
                    if int(pdt_s[e]) == last_valid_dt:
                        spanned_gap = True
                        has_open_gap = False
                    else:
                        status_code[g] = STATUS_OTHER_MID_NULL_RET
                        found_exit = True
                        break
                prod *= 1.0 + r[e]
                if dt_s is not None:
                    last_valid_dt = int(dt_s[e])

            if not found_exit:
                label_censored[g] = True
                status_code[g] = STATUS_CENSORED

    return (
        fwd_ret,
        label_unfilled,
        label_delist_truncated,
        label_rolled_forward,
        label_censored,
        status_code,
        exit_date_int,
        label_gap_spanned,
    )


def compute_forward_returns(
    df_clean: pl.DataFrame,
    horizon: int = HORIZON,
    target_keys: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Compute Section 4.1 tradable open-to-open forward returns (H=5 days) with gap-spanning & exit dates."""
    has_prevdt = "dlyprevdt" in df_clean.columns
    sel_cols = [
        "permno",
        "dlycaldt",
        "dlyopen",
        "dlyclose",
        "dlyret_clean",
        "dlydelflg",
        "dlyprcflg",
    ]
    if has_prevdt:
        sel_cols.append("dlyprevdt")

    ordered = df_clean.select(sel_cols).sort(["permno", "dlycaldt"])

    compute_mask: np.ndarray | None = None
    if target_keys is not None:
        key_flag = target_keys.select(["permno", "dlycaldt"]).unique().with_columns(
            pl.lit(True).alias("__need_lbl__")
        )
        ordered = ordered.join(key_flag, on=["permno", "dlycaldt"], how="left")
        compute_mask = ordered["__need_lbl__"].fill_null(False).to_numpy()
        ordered = ordered.drop("__need_lbl__")

    permno_arr = ordered["permno"].to_numpy()
    open_arr = np.asarray(ordered["dlyopen"].fill_null(np.nan).to_numpy(), dtype=np.float64)
    close_arr = np.asarray(ordered["dlyclose"].fill_null(np.nan).to_numpy(), dtype=np.float64)
    ret_arr = np.asarray(ordered["dlyret_clean"].fill_null(np.nan).to_numpy(), dtype=np.float64)
    is_delist = (ordered["dlydelflg"] == "Y").fill_null(False).to_numpy()
    is_ba = (ordered["dlyprcflg"] == "BA").fill_null(False).to_numpy()

    date_int = ordered["dlycaldt"].to_physical().to_numpy().astype(np.int32, copy=False)
    prev_date_int = (
        ordered["dlyprevdt"].to_physical().fill_null(-1).to_numpy().astype(np.int32, copy=False)
        if has_prevdt
        else None
    )

    (
        fwd_ret,
        unfilled,
        delist_trunc,
        rolled,
        censored,
        status_code,
        exit_dt_int,
        gap_spanned,
    ) = _compute_fwd_returns_kernel(
        permno_arr=permno_arr,
        open_arr=open_arr,
        close_arr=close_arr,
        ret_arr=ret_arr,
        is_delist=is_delist,
        is_ba=is_ba,
        horizon=horizon,
        compute_mask=compute_mask,
        date_int=date_int,
        prev_date_int=prev_date_int,
    )

    exit_dt_series = (
        pl.Series("__exit_dt_int__", exit_dt_int, dtype=pl.Int32)
    )
    out = (
        ordered.select(["permno", "dlycaldt"])
        .with_columns(
            pl.Series(f"fwd_ret_{horizon}d", fwd_ret, dtype=pl.Float64).fill_nan(None),
            pl.Series("label_unfilled", unfilled, dtype=pl.Boolean),
            pl.Series("label_delist_truncated", delist_trunc, dtype=pl.Boolean),
            pl.Series("label_rolled_forward", rolled, dtype=pl.Boolean),
            pl.Series("label_censored", censored, dtype=pl.Boolean),
            pl.Series("label_gap_spanned", gap_spanned, dtype=pl.Boolean),
            pl.Series("label_status_code", status_code, dtype=pl.Int8),
            exit_dt_series,
        )
        .with_columns(
            pl.when(pl.col("__exit_dt_int__") >= 0)
            .then(pl.col("__exit_dt_int__").cast(pl.Date))
            .otherwise(pl.lit(None, dtype=pl.Date))
            .alias("label_exit_date"),
            pl.col("label_status_code")
            .replace_strict(LABEL_STATUS_NAMES, default="skipped")
            .alias("label_status"),
        )
        .drop("__exit_dt_int__")
    )

    if target_keys is not None:
        out = target_keys.select(["permno", "dlycaldt"]).join(out, on=["permno", "dlycaldt"], how="left")
    return out


def compute_exposures(
    df_clean: pl.DataFrame,
    df_feat: pl.DataFrame,
    beta_window: int = BETA_WINDOW,
    beta_min_obs: int = BETA_MIN_OBS,
    sigma_res_window: int = SIGMA_RES_WINDOW,
) -> pl.DataFrame:
    """Compute strictly causal Section 4.2 exposure variables and ``sigma_h_res``."""
    mkt = (
        df_clean.filter(
            pl.col("eff_is_common")
            & pl.col("dlyret_clean").is_not_null()
            & pl.col("prev_mktcap").is_not_null()
            & (pl.col("prev_mktcap") > 0.0)
        )
        .group_by("dlycaldt")
        .agg(
            (
                (pl.col("dlyret_clean") * pl.col("prev_mktcap")).sum()
                / pl.col("prev_mktcap").sum()
            ).alias("mkt_ret")
        )
        .sort("dlycaldt")
    )

    active = (
        df_clean.filter(pl.col("dlydelflg") == "N")
        .select(["permno", "dlycaldt", "dlyret_clean"])
        .join(mkt, on="dlycaldt", how="left")
        .sort(["permno", "dlycaldt"])
    )

    both_valid = pl.col("dlyret_clean").is_not_null() & pl.col("mkt_ret").is_not_null()
    active = active.with_columns(
        pl.when(both_valid).then(pl.col("dlyret_clean")).otherwise(pl.lit(None, dtype=pl.Float64)).alias("__ri__"),
        pl.when(both_valid).then(pl.col("mkt_ret")).otherwise(pl.lit(None, dtype=pl.Float64)).alias("__rm__"),
    ).with_columns(
        pl.rolling_cov("__ri__", "__rm__", window_size=beta_window, min_samples=beta_min_obs)
        .over("permno")
        .alias("__cov_im__"),
        pl.col("__rm__")
        .rolling_var(window_size=beta_window, min_samples=beta_min_obs)
        .over("permno")
        .alias("__var_m__"),
    ).with_columns(
        pl.when(pl.col("__var_m__").is_not_null() & (pl.col("__var_m__") > 1e-12))
        .then(pl.col("__cov_im__") / pl.col("__var_m__"))
        .otherwise(pl.lit(None, dtype=pl.Float64))
        .alias("beta_252d"),
    ).select(["permno", "dlycaldt", "beta_252d"])

    out = (
        df_feat.join(active, on=["permno", "dlycaldt"], how="left")
        .sort(["permno", "dlycaldt"])
        .with_columns(
            pl.when(pl.col("mktcap").is_not_null() & (pl.col("mktcap") > 0.0))
            .then(pl.col("mktcap").log())
            .otherwise(pl.lit(None, dtype=pl.Float64))
            .alias("log_mktcap"),
            (
                pl.col("ind_rel_1d")
                .rolling_std(window_size=sigma_res_window, min_samples=max(20, sigma_res_window // 2))
                .over("permno")
                * _SQRT_H
            ).alias("sigma_h_res"),
        )
        .sort(["dlycaldt", "permno"])
    )
    return out


def build_exposure_matrix(
    beta: np.ndarray,
    log_mktcap: np.ndarray,
    vol_60d: np.ndarray,
    ff48: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Build Section 4.2 exposure matrix ``X_t`` with NO intercept, dropping empty FF48 industries."""
    n = len(beta)
    present_ff48 = np.unique(ff48)
    k_ind = len(present_ff48)
    x = np.zeros((n, 3 + k_ind), dtype=np.float64)
    x[:, 0] = beta
    x[:, 1] = log_mktcap
    x[:, 2] = vol_60d

    col_idx = np.searchsorted(present_ff48, ff48)
    x[np.arange(n), 3 + col_idx] = 1.0
    return x, present_ff48


def qr_residualize_cross_section(
    x: np.ndarray,
    y: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Residualize ``y`` against ``x`` via rank-revealing least-squares (no normal-equation inverse)."""
    theta, _, _, _ = np.linalg.lstsq(x, y, rcond=None)
    r_res = y - x @ theta
    orth_inf_err = float(np.max(np.abs(x.T @ r_res))) if x.size > 0 else 0.0
    dollar_err = float(np.abs(np.sum(r_res)))
    return r_res, theta, orth_inf_err, dollar_err


def _winsorize_1d(values: np.ndarray, lower_q: float = WINSOR_LOWER_Q, upper_q: float = WINSOR_UPPER_Q) -> np.ndarray:
    out = np.full(len(values), np.nan, dtype=np.float64)
    valid = np.isfinite(values)
    if not np.any(valid):
        return out
    lo, hi = np.quantile(values[valid], [lower_q, upper_q])
    out[valid] = np.clip(values[valid], lo, hi)
    return out


def residualize_and_build_targets(
    df_panel: pl.DataFrame,
    horizon: int = HORIZON,
    lower_q: float = WINSOR_LOWER_Q,
    upper_q: float = WINSOR_UPPER_Q,
    as_of_date: date | None = None,
    exclude_rolled_forward_from_fit: bool = True,
) -> tuple[pl.DataFrame, dict[str, float]]:
    """Run date-by-date non-singular QR residualization and build all 3 target variants.

    Strictly causal when ``exclude_rolled_forward_from_fit=True``: OLS betas, winsor quantiles,
    and GaussRank distributions are fitted exclusively on non-rolled-forward, non-delist-truncated
    matured rows so future halts/delistings never contaminate earlier cross-sections.
    """
    ret_col = f"fwd_ret_{horizon}d"
    ordered = df_panel.sort(["dlycaldt", "permno"])
    n = len(ordered)

    r_res_all = np.full(n, np.nan, dtype=np.float64)
    y_win_all = np.full(n, np.nan, dtype=np.float64)
    y_vol_all = np.full(n, np.nan, dtype=np.float64)

    if n == 0:
        empty = ordered.with_columns(
            pl.lit(None, dtype=pl.Float64).alias("r_res"),
            pl.lit(None, dtype=pl.Float64).alias("y_rank"),
            pl.lit(None, dtype=pl.Float64).alias("y_win"),
            pl.lit(None, dtype=pl.Float64).alias("y_vol"),
        )
        return empty, {
            "max_orth_err": 0.0,
            "max_dollar_err": 0.0,
            "n_dates_residualized": 0,
            "n_rows_residualized": 0,
        }

    dates = ordered["dlycaldt"].to_numpy()
    in_univ = ordered["in_universe"].fill_null(False).to_numpy()
    y_raw = np.asarray(ordered[ret_col].fill_null(np.nan).to_numpy(), dtype=np.float64)
    beta = np.asarray(ordered["beta_252d"].fill_null(np.nan).to_numpy(), dtype=np.float64)
    log_mc = np.asarray(ordered["log_mktcap"].fill_null(np.nan).to_numpy(), dtype=np.float64)
    vol60 = np.asarray(ordered["vol_60d"].fill_null(np.nan).to_numpy(), dtype=np.float64)
    ff48 = ordered["ff48"].cast(pl.Int16).to_numpy()
    sigma_h = np.asarray(ordered["sigma_h_res"].fill_null(np.nan).to_numpy(), dtype=np.float64)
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
    if as_of_date is not None and "label_exit_date" in ordered.columns:
        ex_ok = (
            ordered.select(
                (pl.col("label_exit_date").is_not_null() & (pl.col("label_exit_date") <= pl.lit(as_of_date))).alias("__ok__")
            )["__ok__"]
            .to_numpy()
            .astype(bool, copy=False)
        )
    else:
        ex_ok = np.ones(n, dtype=bool)

    boundaries = [0]
    if n > 1:
        boundaries.extend((np.flatnonzero(dates[1:] != dates[:-1]) + 1).tolist())
    boundaries.append(n)

    max_orth_err = 0.0
    max_dollar_err = 0.0
    n_dates_res = 0
    n_rows_res = 0

    for i in range(len(boundaries) - 1):
        s = boundaries[i]
        e = boundaries[i + 1]
        base_mask = (
            in_univ[s:e]
            & np.isfinite(y_raw[s:e])
            & np.isfinite(beta[s:e])
            & np.isfinite(log_mc[s:e])
            & np.isfinite(vol60[s:e])
            & ex_ok[s:e]
        )
        local_idx = np.flatnonzero(base_mask)
        if len(local_idx) == 0:
            continue

        if exclude_rolled_forward_from_fit:
            fit_rel = (~rolled_fwd[s + local_idx]) & (~delist_trunc[s + local_idx])
        else:
            fit_rel = np.ones(len(local_idx), dtype=bool)
        if int(np.sum(fit_rel)) == 0:
            continue

        x_t, _ = build_exposure_matrix(
            beta=beta[s + local_idx],
            log_mktcap=log_mc[s + local_idx],
            vol_60d=vol60[s + local_idx],
            ff48=ff48[s + local_idx],
        )
        y_t = y_raw[s + local_idx]
        x_fit = x_t[fit_rel]
        y_fit = y_t[fit_rel]
        if len(y_fit) <= x_fit.shape[1]:
            continue

        res_fit, coef_t, orth_err, dol_err = qr_residualize_cross_section(x_fit, y_fit)
        res_t = y_t - x_t @ coef_t
        r_res_all[s + local_idx] = res_t

        # Winsorize strictly using fit-row quantiles
        lo_w, hi_w = np.quantile(res_fit, [lower_q, upper_q])
        y_win_all[s + local_idx] = np.clip(res_t, lo_w, hi_w)

        sig_t = sigma_h[s + local_idx]
        scaled_t = np.full(len(res_t), np.nan, dtype=np.float64)
        valid_sig = np.isfinite(sig_t) & (sig_t > 1e-8)
        scaled_t[valid_sig] = res_t[valid_sig] / sig_t[valid_sig]
        valid_sig_fit = fit_rel & valid_sig & np.isfinite(scaled_t)
        if np.any(valid_sig_fit):
            lo_v, hi_v = np.quantile(scaled_t[valid_sig_fit], [lower_q, upper_q])
            out_v = np.full(len(res_t), np.nan, dtype=np.float64)
            out_v[valid_sig] = np.clip(scaled_t[valid_sig], lo_v, hi_v)
            y_vol_all[s + local_idx] = out_v

        max_orth_err = max(max_orth_err, orth_err)
        max_dollar_err = max(max_dollar_err, dol_err)
        n_dates_res += 1
        n_rows_res += int(np.sum(fit_rel))

    with_res = ordered.with_columns(
        pl.Series("r_res", r_res_all, dtype=pl.Float64).fill_nan(None),
        pl.Series("y_win", y_win_all, dtype=pl.Float64).fill_nan(None),
        pl.Series("y_vol", y_vol_all, dtype=pl.Float64).fill_nan(None),
    )

    if exclude_rolled_forward_from_fit and (
        "label_rolled_forward" in with_res.columns or "label_delist_truncated" in with_res.columns
    ):
        rf_expr = pl.col("label_rolled_forward").fill_null(False) if "label_rolled_forward" in with_res.columns else pl.lit(False)
        dt_expr = pl.col("label_delist_truncated").fill_null(False) if "label_delist_truncated" in with_res.columns else pl.lit(False)
        with_res = with_res.with_columns(
            pl.when(~rf_expr & ~dt_expr).then(pl.col("r_res")).otherwise(pl.lit(None, dtype=pl.Float64)).alias("__r_res_fit__")
        )
        ranked = compute_gauss_rank_cross_sectional(
            with_res,
            feature_cols=("__r_res_fit__",),
            date_col="dlycaldt",
            tie_col="permno",
            prefix="tmp_",
        ).rename({"tmp___r_res_fit__": "y_rank"}).drop("__r_res_fit__")
    else:
        ranked = compute_gauss_rank_cross_sectional(
            with_res,
            feature_cols=("r_res",),
            date_col="dlycaldt",
            tie_col="permno",
            prefix="tmp_",
        ).rename({"tmp_r_res": "y_rank"})

    stats = {
        "max_orth_err": max_orth_err,
        "max_dollar_err": max_dollar_err,
        "n_dates_residualized": n_dates_res,
        "n_rows_residualized": n_rows_res,
    }
    return ranked, stats
