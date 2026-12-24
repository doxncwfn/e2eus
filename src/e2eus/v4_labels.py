"""v4.0: Horizon-matched H=20 open-to-open labels & QR residualization (Vault >= 2024 strictly locked)."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from e2eus.labels import (
    LABEL_STATUS_NAMES,
    STATUS_CENSORED,
    STATUS_OTHER_DELIST_NULL_RET,
    STATUS_OTHER_DELIST_ROW,
    STATUS_OTHER_EXIT_NULL_RET,
    STATUS_OTHER_MID_NULL_RET,
    STATUS_SKIPPED,
    STATUS_UNFILLED,
    STATUS_VALID,
    residualize_and_build_targets,
)

VAULT_START = date(2024, 1, 1)
V4_HORIZON = 20
DEFAULT_MAX_DT = date(2023, 12, 31)
DEFAULT_PANEL_PATH = Path("data/cache/phase4_locked/panel_1992_2023.parquet")
DEFAULT_CLEAN_AUX_PATH = Path("data/cache/phase4_locked/clean_aux_1992_2023_univ.parquet")
DEFAULT_V4_LABELS_CACHE = Path("data/cache/v4_labels_h20_1992_2023.parquet")

_BASE_HORIZON = 5.0


def _assert_vault_locked(df: pl.DataFrame, max_dt: date, name: str) -> None:
    if len(df) == 0:
        return
    dt_max = df["dlycaldt"].max()
    if dt_max is not None and (dt_max >= VAULT_START or dt_max > max_dt):
        raise ValueError(f"VAULT VIOLATION in {name}: max(dlycaldt)={dt_max} > {max_dt}")


def _compute_fwd_returns_with_exit_date_kernel(
    permno_arr: np.ndarray,
    open_arr: np.ndarray,
    close_arr: np.ndarray,
    ret_arr: np.ndarray,
    is_delist: np.ndarray,
    is_ba: np.ndarray,
    horizon: int,
    date_int: np.ndarray,
    compute_mask: np.ndarray | None = None,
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
    """Exact v3.1 open-to-open forward return kernel that ALWAYS records ``exit_date`` even without ``dlyprevdt``."""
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

    use_gap_check = prev_date_int is not None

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
        dt_s = date_int[s0:s1]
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
            last_valid_dt = int(dt_s[entry])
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
                        if pdt_s is not None and int(pdt_s[s]) == last_valid_dt:
                            spanned_gap = True
                            has_open_gap = False
                        else:
                            fail_status = STATUS_OTHER_MID_NULL_RET
                            break
                    prod *= 1.0 + r[s]
                    last_valid_dt = int(dt_s[s])

            if delisted_at != -1:
                label_delist_truncated[g] = True
                if fail_status != -1:
                    status_code[g] = fail_status
                else:
                    fwd_ret[g] = prod - 1.0
                    status_code[g] = STATUS_VALID
                    label_gap_spanned[g] = spanned_gap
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
                    if pdt_s is not None and int(pdt_s[e]) == last_valid_dt:
                        spanned_gap = True
                        has_open_gap = False
                    else:
                        status_code[g] = STATUS_OTHER_MID_NULL_RET
                        found_exit = True
                        break
                prod *= 1.0 + r[e]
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


def compute_v4_forward_returns(
    df_clean: pl.DataFrame,
    horizon: int = V4_HORIZON,
    target_keys: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Compute v4 open-to-open forward returns with guaranteed ``label_exit_date`` tracking."""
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
    ) = _compute_fwd_returns_with_exit_date_kernel(
        permno_arr=permno_arr,
        open_arr=open_arr,
        close_arr=close_arr,
        ret_arr=ret_arr,
        is_delist=is_delist,
        is_ba=is_ba,
        horizon=horizon,
        date_int=date_int,
        compute_mask=compute_mask,
        prev_date_int=prev_date_int,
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
            pl.Series("__exit_dt_int__", exit_dt_int, dtype=pl.Int32),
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


def build_v4_h20_labels(
    df_panel: pl.DataFrame,
    df_clean_aux: pl.DataFrame,
    horizon: int = V4_HORIZON,
    max_dt: date = DEFAULT_MAX_DT,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Build tradable open-to-open H=20 labels & QR-residualized targets without modifying v3.1 files.

    Reuses ``e2eus.labels.residualize_and_build_targets`` parameterized to ``horizon`` (default 20),
    scaling ``sigma_h_res`` from the cached H=5 panel to ``sigma_res_20 = sigma_h_res * sqrt(horizon / 5.0)``.
    """
    _assert_vault_locked(df_panel, max_dt, "df_panel")
    _assert_vault_locked(df_clean_aux, max_dt, "df_clean_aux")

    target_keys = df_panel.select(["permno", "dlycaldt"])
    df_fwd = compute_v4_forward_returns(df_clean_aux, horizon=horizon, target_keys=target_keys)

    ret_col = f"fwd_ret_{horizon}d"
    scale_sig = float(np.sqrt(float(horizon) / _BASE_HORIZON))

    df_panel_sub = df_panel.select(
        [
            "permno",
            "dlycaldt",
            "in_universe",
            "beta_252d",
            "log_mktcap",
            "vol_60d",
            "ff48",
            "sigma_h_res",
        ]
    ).with_columns((pl.col("sigma_h_res") * scale_sig).alias("sigma_h_res"))

    df_j = df_panel_sub.join(df_fwd, on=["permno", "dlycaldt"], how="left")
    del df_panel_sub, df_fwd

    df_res, stats = residualize_and_build_targets(df_j, horizon=horizon)
    del df_j

    max_orth = float(stats["max_orth_err"])
    max_dol = float(stats["max_dollar_err"])
    if max_orth >= 1e-8:
        raise AssertionError(f"QR orthogonality check failed: max_orth_err={max_orth:.3e} >= 1e-8")
    if max_dol >= 1e-9:
        raise AssertionError(f"Dollar neutrality check failed: max_dollar_err={max_dol:.3e} >= 1e-9")

    # Vault lock: mask any label whose exit_date exceeds max_dt (or reaches >= 2024-01-01)
    exit_ok = pl.col("label_exit_date").is_null() | (
        (pl.col("label_exit_date") <= max_dt) & (pl.col("label_exit_date") < VAULT_START)
    )
    out = (
        df_res.with_columns(
            pl.when(exit_ok).then(pl.col(ret_col)).otherwise(pl.lit(None, dtype=pl.Float64)).alias(ret_col),
            pl.when(exit_ok).then(pl.col("r_res")).otherwise(pl.lit(None, dtype=pl.Float64)).alias("r_res_20"),
            pl.when(exit_ok).then(pl.col("y_rank")).otherwise(pl.lit(None, dtype=pl.Float64)).alias("y_rank_20"),
            pl.when(exit_ok).then(pl.col("y_vol")).otherwise(pl.lit(None, dtype=pl.Float64)).alias("y_vol_20"),
            pl.when(exit_ok).then(pl.col("y_win")).otherwise(pl.lit(None, dtype=pl.Float64)).alias("y_win_20"),
            pl.when(exit_ok).then(pl.col("label_exit_date")).otherwise(pl.lit(None, dtype=pl.Date)).alias("exit_date_20"),
            pl.when(exit_ok).then(pl.col("label_censored")).otherwise(pl.lit(True)).alias("label_censored"),
            pl.col("sigma_h_res").alias("sigma_res_20"),
        )
        .select(
            [
                "permno",
                "dlycaldt",
                ret_col,
                "r_res_20",
                "sigma_res_20",
                "y_rank_20",
                "y_vol_20",
                "y_win_20",
                "exit_date_20",
                "label_unfilled",
                "label_delist_truncated",
                "label_rolled_forward",
                "label_censored",
                "label_status_code",
                "label_status",
            ]
        )
        .sort(["dlycaldt", "permno"])
    )

    _assert_vault_locked(out, max_dt, "v4_h20_labels")
    max_exit = out.filter(pl.col("exit_date_20").is_not_null())["exit_date_20"].max()
    if max_exit is not None and (max_exit >= VAULT_START or max_exit > max_dt):
        raise ValueError(f"VAULT VIOLATION in v4_h20_labels: max(exit_date_20)={max_exit} > {max_dt}")

    out_stats: dict[str, Any] = {
        **stats,
        "max_dt": str(out["dlycaldt"].max()) if len(out) > 0 else None,
        "max_exit_date": str(max_exit) if max_exit is not None else None,
        "n_rows": len(out),
        "n_valid_r_res": int(out["r_res_20"].is_not_null().sum()),
    }
    return out, out_stats


def load_or_build_v4_h20_labels(
    panel_path: str | Path = DEFAULT_PANEL_PATH,
    clean_path: str | Path = DEFAULT_CLEAN_AUX_PATH,
    cache_path: str | Path = DEFAULT_V4_LABELS_CACHE,
    horizon: int = V4_HORIZON,
    max_dt: date = DEFAULT_MAX_DT,
) -> pl.DataFrame:
    """Load cached H=20 labels if present (with strict vault assertions), else build and cache."""
    cp = Path(cache_path)
    if cp.exists():
        df_lbl = pl.read_parquet(str(cp))
        _assert_vault_locked(df_lbl, max_dt, str(cp))
        max_exit = df_lbl.filter(pl.col("exit_date_20").is_not_null())["exit_date_20"].max()
        if max_exit is not None and (max_exit >= VAULT_START or max_exit > max_dt):
            raise ValueError(f"VAULT VIOLATION in {cp}: max(exit_date_20)={max_exit} > {max_dt}")
        return df_lbl

    df_panel = pl.read_parquet(
        str(panel_path),
        columns=[
            "permno",
            "dlycaldt",
            "in_universe",
            "beta_252d",
            "log_mktcap",
            "vol_60d",
            "ff48",
            "sigma_h_res",
        ],
    )
    df_clean = pl.read_parquet(str(clean_path))
    df_lbl, stats = build_v4_h20_labels(df_panel, df_clean, horizon=horizon, max_dt=max_dt)
    cp.parent.mkdir(parents=True, exist_ok=True)
    df_lbl.write_parquet(str(cp))
    print(f"Cached v4 H={horizon} labels to {cp}: {stats}", flush=True)
    return df_lbl
