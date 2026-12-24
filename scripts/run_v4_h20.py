"""v4.0 Walk-Forward Pipeline: H=20, Robust Rank-IC x MAD Calibration, htb_shortint, opt_c=1.0x.

Vault (>= 2024-01-01) STRICTLY LOCKED.
2005-2017 labeled Dev; 2018-2023 labeled Contaminated Dev / Post-Mortem Window (NOT untouched OOS).
"""

from __future__ import annotations

import gc
import json
import math
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from scipy.stats import kurtosis, norm, skew

from e2eus.backtest import summarize_backtest
from e2eus.calibration import (
    calibrate_mu_ols_causal_strict,
    calibrate_mu_robust_causal,
    standardize_z_clipped_daily,
)
from e2eus.config import DEFAULT_AUM
from e2eus.gates import moving_block_bootstrap_sharpe_delta_ci, newey_west_t_stat
from e2eus.optimizer import DailyReturnMatrix, run_optimized_backtest
from e2eus.signals import (
    FEATURE_SETS,
    RIDGE_ALPHAS,
    TrialLogger,
    build_walk_forward_folds,
    compute_daily_rank_ic,
    fit_and_predict_model,
    get_feature_matrix,
)

# Exact Phase 2 ablation & Phase 4 frozen LGBM grid (4 configs x 2 targets = 8 cfgs/fold)
FROZEN_LGBM_GRID: tuple[dict[str, Any], ...] = (
    {"max_depth": 5, "learning_rate": 0.05, "min_child_samples": 200},
    {"max_depth": 5, "learning_rate": 0.05, "min_child_samples": 500},
    {"max_depth": 5, "learning_rate": 0.03, "min_child_samples": 200},
    {"max_depth": 3, "learning_rate": 0.05, "min_child_samples": 200},
)
from e2eus.v4_labels import (
    DEFAULT_CLEAN_AUX_PATH,
    DEFAULT_MAX_DT,
    DEFAULT_PANEL_PATH,
    DEFAULT_V4_LABELS_CACHE,
    V4_HORIZON,
    VAULT_START,
    load_or_build_v4_h20_labels,
)

PURGE_DAYS = V4_HORIZON + 1  # 21 trading days
EVAL_START = date(2005, 1, 1)
EVAL_END = date(2023, 12, 31)
DEV_START = date(2005, 1, 1)
DEV_END = date(2017, 12, 31)
PM_START = date(2018, 1, 1)
PM_END = date(2023, 12, 31)
VAL_WARM_START = date(2003, 1, 1)
VAL_WARM_END = date(2022, 12, 31)

LAM_GRID: tuple[float, ...] = (0.25, 0.5, 1.0, 2.0, 4.0)
RHO = 1.0
DECAY = 1.0
OPT_C_MULT = 1.0
TARGET_VOL = 0.09
TARGETS: tuple[str, ...] = ("y_rank_20", "y_vol_20")
FROZEN_COLS = FEATURE_SETS["ohlcv_comp_si"]
assert "has_shortint" not in FROZEN_COLS

CACHE_DIR = Path("data/cache/v4_h20")
ART_DIR = Path("docs/reports/artifacts/v4_h20")
PRIOR_TRIALS_PATH = Path("docs/reports/phase2_trials.jsonl")
V4_TRIALS_PATH = Path("docs/reports/v4_trials.jsonl")
FF5_PATH = Path("/Users/doxncwfn/Quant/data/ff5.csv")
REPORT_MD_PATH = Path("docs/reports/v4_h20_report.md")
REPORT_JSON_PATH = Path("docs/reports/v4_h20_report.json")

EULER_GAMMA = 0.5772156649015329
SQRT_252 = math.sqrt(252.0)

_META_COLS = [
    "dlycaldt",
    "permno",
    "can_open",
    "adv_rank",
    "r_res_20",
    "sigma_res_20",
    "exit_date_20",
    "beta_252d",
    "log_mktcap",
    "vol_60d",
    "ff48",
    "adv_20",
    "vol_20_ann",
    "cs_spread",
    "quoted_half_spread_20d",
    "is_htb",
    "htb_shortint",
]

_W_CLEAN: pl.DataFrame | None = None
_W_RM: DailyReturnMatrix | None = None


def _guard_vault(df: pl.DataFrame, name: str = "df") -> pl.DataFrame:
    if len(df) == 0:
        return df
    max_dt = df["dlycaldt"].max()
    if max_dt is not None and (max_dt >= VAULT_START or max_dt > DEFAULT_MAX_DT):
        raise ValueError(f"VAULT VIOLATION in {name}: max(dlycaldt)={max_dt}")
    if "exit_date_20" in df.columns:
        max_ex = df.filter(pl.col("exit_date_20").is_not_null())["exit_date_20"].max()
        if max_ex is not None and (max_ex >= VAULT_START or max_ex > DEFAULT_MAX_DT):
            raise ValueError(f"VAULT VIOLATION in {name}: max(exit_date_20)={max_ex}")
    return df


def _purged_cutoff(all_dates: list[date], next_split_start: date, purge_days: int = PURGE_DAYS) -> date:
    prior = [d for d in all_dates if d < next_split_start]
    if len(prior) <= purge_days:
        return date(1900, 1, 1)
    return prior[-purge_days - 1]


def _sharpe_ann(r: np.ndarray) -> float:
    r = r[np.isfinite(r)]
    if len(r) < 2:
        return 0.0
    sd = float(np.std(r, ddof=1))
    return float(np.mean(r) / sd * SQRT_252) if sd > 1e-12 else 0.0


def _max_dd(r: np.ndarray) -> float:
    if len(r) == 0:
        return 0.0
    nav = np.cumprod(1.0 + r)
    peak = np.maximum.accumulate(nav)
    return float(np.min(nav / np.where(peak > 0.0, peak, 1.0) - 1.0))


def _init_bt_worker(clean_path: str) -> None:
    global _W_CLEAN, _W_RM
    warnings.filterwarnings("ignore")
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    df_c = _guard_vault(pl.read_parquet(clean_path), "worker_clean_aux")
    _W_CLEAN = df_c
    _W_RM = DailyReturnMatrix(_W_CLEAN)


def _worker_run_val_bt(task: dict[str, Any]) -> tuple[str, float, pl.DataFrame]:
    sig_df = _guard_vault(pl.read_parquet(task["sig_path"]), task["model"])
    assert _W_CLEAN is not None and _W_RM is not None
    daily_df, _, _ = run_optimized_backtest(
        df_sig=sig_df,
        df_clean_aux=_W_CLEAN,
        risk_matrix=_W_RM,
        lam=float(task["lam"]),
        rho=RHO,
        eval_start=VAL_WARM_START,
        eval_end=VAL_WARM_END,
        aum=DEFAULT_AUM,
        cost_mode="quoted",
        cost_mult=1.0,
        borrow_annual=0.005,
        spread_floor=0.0003,
        commission=0.0002,
        htb_col="htb_shortint",
        linear_cost_decay=DECAY,
        opt_linear_cost_mult=OPT_C_MULT,
        horizon=V4_HORIZON,
    )
    return task["model"], float(task["lam"]), daily_df


def _worker_run_chained_bt(task: dict[str, Any]) -> tuple[str, pl.DataFrame, dict[str, Any]]:
    sig_df = _guard_vault(pl.read_parquet(task["sig_path"]), task["key"])
    assert _W_CLEAN is not None and _W_RM is not None
    lam_by_year: dict[int, float] = {int(k): float(v) for k, v in task["lam_by_year"].items()}

    w_carry: dict[int, float] | None = None
    dfs: list[pl.DataFrame] = []
    tot_solves = 0
    tot_opt = 0
    tot_inacc = 0
    tot_infeas = 0
    tot_fail = 0
    ex_vols: list[float] = []
    max_exps: list[float] = []
    fail_recs: list[dict[str, Any]] = []

    for yr in range(2005, 2024):
        lam_y = lam_by_year[yr]
        y_start = date(yr, 1, 1)
        y_end = date(yr, 12, 31)
        daily_df, summ, extra = run_optimized_backtest(
            df_sig=sig_df,
            df_clean_aux=_W_CLEAN,
            risk_matrix=_W_RM,
            lam=lam_y,
            rho=RHO,
            eval_start=y_start,
            eval_end=y_end,
            aum=float(task.get("aum", DEFAULT_AUM)),
            cost_mode="quoted",
            cost_mult=float(task.get("cost_mult", 1.0)),
            borrow_annual=float(task.get("borrow_annual", 0.005)),
            spread_floor=float(task.get("spread_floor", 0.0003)),
            commission=float(task.get("commission", 0.0002)),
            htb_col=str(task["htb_col"]),
            initial_weights=w_carry,
            linear_cost_decay=DECAY,
            opt_linear_cost_mult=OPT_C_MULT,
            horizon=V4_HORIZON,
        )
        w_carry = extra["end_weights"]
        dfs.append(daily_df)
        d = summ["diagnostics"]
        tot_solves += d["n_solves"]
        tot_opt += d["n_optimal"]
        tot_inacc += d["n_optimal_inaccurate"]
        tot_infeas += d["n_infeasible"]
        tot_fail += d["n_failed"]
        if d["mean_ex_ante_vol"] > 0:
            ex_vols.append(float(d["mean_ex_ante_vol"]))
        max_exps.append(float(d["max_factor_exp"]))
        fail_recs.extend(d["failure_dates"])

    full_df = pl.concat(dfs).sort("dlycaldt")
    assert full_df["dlycaldt"].max() <= DEFAULT_MAX_DT
    full_summ = summarize_backtest(full_df)
    full_summ["diagnostics"] = {
        "n_solves": tot_solves,
        "n_optimal": tot_opt,
        "n_optimal_inaccurate": tot_inacc,
        "n_infeasible": tot_infeas,
        "n_failed": tot_fail,
        "mean_ex_ante_vol": float(np.mean(ex_vols)) if ex_vols else 0.0,
        "max_factor_exp": float(np.max(max_exps)) if max_exps else 0.0,
        "failure_dates": fail_recs[:50],
    }
    return task["key"], full_df, full_summ


def _select_lambda_causal(
    val_daily_by_lam: dict[float, pl.DataFrame],
) -> tuple[dict[int, float], list[dict[str, Any]]]:
    lam_by_year: dict[int, float] = {}
    records: list[dict[str, Any]] = []
    for ty in range(2005, 2024):
        vs = date(ty - 2, 1, 1)
        ve = date(ty - 1, 12, 31)
        stats: list[dict[str, Any]] = []
        for lam in LAM_GRID:
            sub = val_daily_by_lam[lam].filter(
                (pl.col("dlycaldt") >= vs) & (pl.col("dlycaldt") <= ve)
            )
            nr = sub["net_ret"].to_numpy()
            vol = float(np.std(nr, ddof=1) * SQRT_252) if len(nr) > 2 else 0.0
            ns = _sharpe_ann(nr)
            stats.append({"lam": float(lam), "val_vol": vol, "val_net_sharpe": ns})

        # Prefer vol in [0.06, 0.12] closest to 0.09 (targeting ~8-10% ann ex-ante vol per Spec v4.0 Sec 5)
        in_band = [s for s in stats if 0.06 <= s["val_vol"] <= 0.12]
        if in_band:
            best = min(in_band, key=lambda s: (abs(s["val_vol"] - TARGET_VOL), -s["val_net_sharpe"]))
        else:
            best = min(stats, key=lambda s: (abs(s["val_vol"] - TARGET_VOL), -s["val_net_sharpe"]))
        lam_by_year[ty] = float(best["lam"])
        records.append({"test_year": ty, "selected_lam": float(best["lam"]), "candidates": stats})
    return lam_by_year, records


def _run_wf_model(
    model_name: str,
    model_type: str,
    df_can: pl.DataFrame,
    all_dates: list[date],
    impute_for_linear: bool,
    param_grid: tuple[dict[str, Any], ...],
    logger: TrialLogger,
) -> tuple[pl.DataFrame, list[dict[str, Any]]]:
    oos_path = CACHE_DIR / f"raw_{model_name}_2003_2023.parquet"
    win_path = CACHE_DIR / f"winners_{model_name}_2005_2023.json"
    if oos_path.exists() and win_path.exists():
        print(f"Loaded cached {model_name} raw preds from {oos_path}", flush=True)
        return _guard_vault(pl.read_parquet(str(oos_path)), model_name), json.loads(
            win_path.read_text(encoding="utf-8")
        )

    print(
        f"\n=== Walk-Forward {model_name} (19 folds 2005-2023, {len(TARGETS)*len(param_grid)} cfgs/fold, purge={PURGE_DAYS}d) ===",
        flush=True,
    )
    t0 = time.perf_counter()
    df_wf = df_can.filter(pl.col("dlycaldt") >= date(1993, 1, 1))
    x_all = get_feature_matrix(df_wf, cols=FROZEN_COLS, impute_for_linear=impute_for_linear)
    if model_type == "lgbm":
        x_all = x_all.astype(np.float32, copy=False)
    dates_all = df_wf["dlycaldt"].cast(pl.Date).to_numpy()
    exit_all = df_wf["exit_date_20"].cast(pl.Date).to_numpy()
    exit_nn = df_wf["exit_date_20"].is_not_null().to_numpy()
    y_by_t = {t: np.asarray(df_wf[t].fill_null(np.nan).to_numpy(), dtype=np.float64) for t in TARGETS}
    y_ok_by_t = {t: np.isfinite(y_by_t[t]) for t in TARGETS}
    meta_df = df_wf.select(_META_COLS)

    configs = [(t, dict(p)) for t in TARGETS for p in param_grid]
    folds = build_walk_forward_folds(2005, 2023, allow_locked_test=True)

    oos_test_dfs: list[pl.DataFrame] = []
    val_warm_dfs: list[pl.DataFrame] = []
    winners: list[dict[str, Any]] = []

    for fold in folds:
        tf = time.perf_counter()
        train_cutoff = min(fold.train_end, _purged_cutoff(all_dates, fold.val_start, PURGE_DAYS))
        val_score_cutoff = min(fold.val_end, _purged_cutoff(all_dates, fold.test_start, PURGE_DAYS))

        tr_base = (
            (dates_all >= np.datetime64(fold.train_start))
            & (dates_all <= np.datetime64(train_cutoff))
            & exit_nn
            & (exit_all < np.datetime64(fold.val_start))
        )
        val_full_mask = (dates_all >= np.datetime64(fold.val_start)) & (dates_all <= np.datetime64(fold.val_end))
        val_score_local = (
            (dates_all[val_full_mask] <= np.datetime64(val_score_cutoff))
            & exit_nn[val_full_mask]
            & (exit_all[val_full_mask] < np.datetime64(fold.test_start))
        )
        test_mask = (dates_all >= np.datetime64(fold.test_start)) & (dates_all <= np.datetime64(fold.test_end))

        x_val = x_all[val_full_mask]
        x_test = x_all[test_mask]
        val_meta = meta_df.filter(pl.Series(val_full_mask))
        val_score_meta = val_meta.filter(pl.Series(val_score_local))
        test_meta = meta_df.filter(pl.Series(test_mask))

        cands: list[dict[str, Any]] = []
        raw_t: dict[int, np.ndarray] = {}
        raw_v: dict[int, np.ndarray] = {}
        for ci, (target, params) in enumerate(configs):
            tr_m = tr_base & y_ok_by_t[target]
            p_val, p_test = fit_and_predict_model(
                model_type, params, x_all[tr_m], y_by_t[target][tr_m], [x_val, x_test]
            )
            raw_v[ci] = p_val
            raw_t[ci] = p_test
            v_tmp = val_score_meta.select(["dlycaldt", "can_open", "r_res_20"]).with_columns(
                pl.Series("z_raw", p_val[val_score_local], dtype=pl.Float64)
            )
            _, val_ic = compute_daily_rank_ic(v_tmp, "z_raw", "r_res_20", "can_open")
            cands.append({"ci": ci, "target": target, "params": params, "val_ic": val_ic})

        win = max(cands, key=lambda c: (c["val_ic"], -c["ci"]))
        for c in cands:
            logger.log(
                {
                    "stage": f"v4_h20_wf_{model_name}",
                    "fold": fold.fold_id,
                    "test_year": fold.test_year,
                    "target": c["target"],
                    "params": c["params"],
                    "val_ic": c["val_ic"],
                    "selected": c["ci"] == win["ci"],
                }
            )

        test_std = standardize_z_clipped_daily(
            test_meta.with_columns(pl.Series("z_raw", raw_t[win["ci"]], dtype=pl.Float64)),
            "z_raw",
            "z_std",
            "can_open",
            clip=3.5,
        ).drop("z_raw")
        _, test_ic = compute_daily_rank_ic(test_std, "z_std", "r_res_20", "can_open")
        oos_test_dfs.append(test_std.with_columns(pl.lit("test").alias("split"), pl.lit(win["target"]).alias("sel_target")))

        # Save fold 0's 2003-2004 Val predictions strictly for calibration & lambda warmup (never overlaps 2005 Test)
        if fold.fold_id == 0:
            val_std = standardize_z_clipped_daily(
                val_meta.with_columns(pl.Series("z_raw", raw_v[win["ci"]], dtype=pl.Float64)),
                "z_raw",
                "z_std",
                "can_open",
                clip=3.5,
            ).drop("z_raw")
            val_warm_dfs.append(val_std.with_columns(pl.lit("val_warm").alias("split"), pl.lit(win["target"]).alias("sel_target")))

        winners.append(
            {
                "fold": fold.fold_id,
                "test_year": fold.test_year,
                "target": win["target"],
                "params": win["params"],
                "val_ic": win["val_ic"],
                "test_ic": test_ic,
            }
        )
        print(
            f"  [{model_name}] F{fold.fold_id:02d} ({fold.test_year}): win={win['target']} {win['params']} "
            f"val_IC={win['val_ic']:+.5f}, test_IC={test_ic:+.5f} ({time.perf_counter()-tf:.1f}s)",
            flush=True,
        )

    df_out = _guard_vault(pl.concat(val_warm_dfs + oos_test_dfs).sort(["dlycaldt", "permno"]), model_name)
    df_out.write_parquet(str(oos_path))
    win_path.write_text(json.dumps(winners, indent=2) + "\n", encoding="utf-8")
    del df_wf, x_all
    gc.collect()
    print(f"Finished {model_name} in {time.perf_counter()-t0:.1f}s", flush=True)
    return df_out, winners


def _calibrate_by_fold_target(
    df_raw: pl.DataFrame,
    winners: list[dict[str, Any]],
    method: str,
) -> pl.DataFrame:
    cal_fn = calibrate_mu_robust_causal if method == "robust" else calibrate_mu_ols_causal_strict
    y_vol_yrs = sorted({int(w["test_year"]) for w in winners if w["target"] == "y_vol_20"})
    if winners and winners[0]["target"] == "y_vol_20":
        y_vol_yrs.extend([2003, 2004])

    cal_r = cal_fn(
        df_raw,
        target_type="y_rank",
        z_col="z_std",
        r_res_col="r_res_20",
        sigma_col="sigma_res_20",
        exit_date_col="exit_date_20",
        window=252,
        prior_window=756,
        purge_days=PURGE_DAYS,
        shrink=0.5,
        clip_z=None,
    )
    cal_v = cal_fn(
        df_raw,
        target_type="y_vol",
        z_col="z_std",
        r_res_col="r_res_20",
        sigma_col="sigma_res_20",
        exit_date_col="exit_date_20",
        window=252,
        prior_window=756,
        purge_days=PURGE_DAYS,
        shrink=0.5,
        clip_z=None,
    )
    out = pl.concat(
        [
            cal_r.filter(~pl.col("dlycaldt").dt.year().is_in(y_vol_yrs)),
            cal_v.filter(pl.col("dlycaldt").dt.year().is_in(y_vol_yrs)),
        ]
    ).sort(["dlycaldt", "permno"])
    return _guard_vault(out, f"cal_{method}")


def _ols_nw_regression(y: np.ndarray, ff_df: pl.DataFrame, lags: int = 20) -> dict[str, Any]:
    cols = ["mktrf", "smb", "hml", "rmw", "cma", "umd"]
    x_raw = np.column_stack([ff_df[c].to_numpy().astype(np.float64) for c in cols])
    n = len(y)
    k = len(cols) + 1
    if n <= k + 2:
        return {"n_obs": int(n), "alpha_ann": 0.0, "alpha_t_nw": 0.0, "r2": 0.0, "betas": {}, "t_stats_nw": {}}
    x = np.column_stack([np.ones(n, dtype=np.float64), x_raw])
    beta, _, _, _ = np.linalg.lstsq(x, y, rcond=None)
    resid = y - x @ beta
    y_dm = y - np.mean(y)
    r2 = float(1.0 - np.dot(resid, resid) / np.dot(y_dm, y_dm)) if np.dot(y_dm, y_dm) > 1e-18 else 0.0
    xe = x * resid[:, None]
    s_mat = xe.T @ xe
    max_lag = min(lags, n - 1)
    for lag in range(1, max_lag + 1):
        w = 1.0 - float(lag) / float(max_lag + 1)
        g_l = xe[lag:].T @ xe[:-lag]
        s_mat += w * (g_l + g_l.T)
    xtx_inv = np.linalg.inv(x.T @ x)
    cov_nw = xtx_inv @ s_mat @ xtx_inv
    se_nw = np.sqrt(np.maximum(np.diag(cov_nw), 1e-24))
    t_nw = beta / se_nw
    return {
        "n_obs": int(n),
        "alpha_ann": float(beta[0] * 252.0),
        "alpha_t_nw": float(t_nw[0]),
        "r2": r2,
        "resid_vol_ann": float(np.std(resid, ddof=k) * SQRT_252),
        "betas": {c: float(beta[i + 1]) for i, c in enumerate(cols)},
        "t_stats_nw": {c: float(t_nw[i + 1]) for i, c in enumerate(cols)},
    }


def _compute_dsr(r: np.ndarray, n_trials: int, var_daily: float) -> dict[str, Any]:
    r = r[np.isfinite(r)]
    t = len(r)
    sd = float(np.std(r, ddof=1)) if t > 1 else 0.0
    sr_d = float(np.mean(r) / sd) if sd > 1e-12 else 0.0
    g3 = float(skew(r, bias=False)) if t > 2 else 0.0
    k4 = float(kurtosis(r, fisher=False, bias=False)) if t > 3 else 3.0
    n = max(2, int(n_trials))
    sr0_d = math.sqrt(max(var_daily, 0.0)) * (
        (1.0 - EULER_GAMMA) * float(norm.ppf(1.0 - 1.0 / n))
        + EULER_GAMMA * float(norm.ppf(1.0 - 1.0 / (n * math.e)))
    )
    denom = math.sqrt(max(1.0 - g3 * sr_d + ((k4 - 1.0) / 4.0) * (sr_d ** 2), 1e-12))
    z = (sr_d - sr0_d) * math.sqrt(max(t - 1, 1)) / denom
    return {
        "n_obs": int(t),
        "n_trials": int(n_trials),
        "sr_ann": sr_d * SQRT_252,
        "skewness": g3,
        "kurtosis_raw": k4,
        "sr0_ann": sr0_d * SQRT_252,
        "z_stat": float(z),
        "dsr": float(norm.cdf(z)),
    }


def _compute_spreads(df: pl.DataFrame, start: date, end: date) -> dict[str, float]:
    sub = (
        df.filter(
            (pl.col("dlycaldt") >= start)
            & (pl.col("dlycaldt") <= end)
            & pl.col("can_open")
            & pl.col("z_std").is_not_null()
            & pl.col("r_res_20").is_not_null()
        )
        .select(["dlycaldt", "z_std", "r_res_20"])
        .sort(["dlycaldt", "z_std"])
    )
    if len(sub) == 0:
        return {"d10_d1_ann_ret": 0.0, "d10_d1_sharpe": 0.0, "d10_d1_nw_t": 0.0, "q5_q1_ann_ret": 0.0, "q5_q1_sharpe": 0.0, "q5_q1_nw_t": 0.0}
    dts = sub["dlycaldt"].to_numpy()
    r = sub["r_res_20"].to_numpy()
    bounds = [0]
    if len(sub) > 1:
        bounds.extend((np.flatnonzero(dts[1:] != dts[:-1]) + 1).tolist())
    bounds.append(len(sub))
    d_vals: list[float] = []
    q_vals: list[float] = []
    for i in range(len(bounds) - 1):
        s, e = bounds[i], bounds[i + 1]
        n = e - s
        if n < 50:
            continue
        rv = r[s:e]
        k10 = max(1, n // 10)
        k5 = max(1, n // 5)
        d_vals.append((float(np.mean(rv[-k10:])) - float(np.mean(rv[:k10]))) / float(V4_HORIZON))
        q_vals.append((float(np.mean(rv[-k5:])) - float(np.mean(rv[:k5]))) / float(V4_HORIZON))
    da = np.asarray(d_vals, dtype=np.float64)
    qa = np.asarray(q_vals, dtype=np.float64)
    return {
        "d10_d1_ann_ret": float(np.mean(da) * 252.0),
        "d10_d1_sharpe": _sharpe_ann(da),
        "d10_d1_nw_t": newey_west_t_stat(da, lags=19),
        "q5_q1_ann_ret": float(np.mean(qa) * 252.0),
        "q5_q1_sharpe": _sharpe_ann(qa),
        "q5_q1_nw_t": newey_west_t_stat(qa, lags=19),
    }


def _signal_autocorr(df: pl.DataFrame, start: date, end: date, lags: tuple[int, ...] = (5, 20, 60)) -> dict[int, float]:
    sub = (
        df.filter((pl.col("dlycaldt") >= start) & (pl.col("dlycaldt") <= end) & pl.col("can_open") & pl.col("z_std").is_not_null())
        .select(["dlycaldt", "permno", "z_std"])
        .sort(["dlycaldt", "permno"])
    )
    all_d = sorted(sub["dlycaldt"].unique().to_list())
    by_d: dict[date, dict[int, float]] = {}
    for d, g in sub.group_by("dlycaldt", maintain_order=False):
        dt = d[0]
        p = g["permno"].to_numpy()
        z = g["z_std"].to_numpy()
        by_d[dt] = {int(p[i]): float(z[i]) for i in range(len(p))}
    out: dict[int, float] = {}
    for lag in lags:
        corrs: list[float] = []
        # sample every 5th date for speed
        for i in range(0, len(all_d) - lag, 5):
            a = by_d[all_d[i]]
            b = by_d[all_d[i + lag]]
            common = set(a.keys()) & set(b.keys())
            if len(common) < 50:
                continue
            va = np.array([a[p] for p in common], dtype=np.float64)
            vb = np.array([b[p] for p in common], dtype=np.float64)
            if np.std(va) > 1e-12 and np.std(vb) > 1e-12:
                corrs.append(float(np.corrcoef(va, vb)[0, 1]))
        out[lag] = float(np.mean(corrs)) if corrs else 0.0
    return out


def _cal_zero_stats(cal_df: pl.DataFrame) -> pl.DataFrame:
    return (
        cal_df.filter((pl.col("dlycaldt") >= EVAL_START) & (pl.col("dlycaldt") <= EVAL_END))
        .group_by("dlycaldt")
        .agg(pl.col("cal_beta").first().alias("cal_beta"))
        .sort("dlycaldt")
    )


def _window_cal_zero(day_df: pl.DataFrame, start: date, end: date) -> dict[str, float]:
    sub = day_df.filter((pl.col("dlycaldt") >= start) & (pl.col("dlycaldt") <= end))
    b = sub["cal_beta"].to_numpy()
    if len(b) == 0:
        return {"n_days": 0, "zero_pct": 0.0, "median": 0.0, "p10": 0.0, "p90": 0.0}
    return {
        "n_days": int(len(b)),
        "zero_pct": float(np.mean(b <= 0.0) * 100.0),
        "median": float(np.median(b)),
        "p10": float(np.percentile(b, 10)),
        "p90": float(np.percentile(b, 90)),
    }


def _slice_bt_stats(daily_df: pl.DataFrame, start: date, end: date) -> dict[str, Any]:
    sub = daily_df.filter((pl.col("dlycaldt") >= start) & (pl.col("dlycaldt") <= end))
    s = summarize_backtest(sub)
    cov = (
        float(s["gross_per_unit_traded"] / s["cost_per_unit_traded"])
        if s.get("cost_per_unit_traded", 0.0) > 1e-12
        else 0.0
    )
    s["cost_coverage"] = cov
    return s


def _signal_summary_window(
    df_sig: pl.DataFrame,
    ic_full: pl.DataFrame,
    ic_top500: pl.DataFrame,
    start: date,
    end: date,
) -> dict[str, Any]:
    sub_ic = ic_full.filter((pl.col("dlycaldt") >= start) & (pl.col("dlycaldt") <= end))
    sub_500 = ic_top500.filter((pl.col("dlycaldt") >= start) & (pl.col("dlycaldt") <= end))
    ics = sub_ic["rank_ic"].to_numpy()
    mean_ic = float(np.mean(ics)) if len(ics) > 0 else 0.0
    nw_t = newey_west_t_stat(ics, lags=19)
    mean_500 = float(np.mean(sub_500["rank_ic"].to_numpy())) if len(sub_500) > 0 else 0.0
    ret_500 = (mean_500 / mean_ic) if mean_ic > 1e-12 else 0.0
    yr_ic = sub_ic.with_columns(pl.col("dlycaldt").dt.year().alias("yr")).group_by("yr").agg(pl.col("rank_ic").mean().alias("m"))
    pos_frac = float((yr_ic["m"] > 0.0).mean()) if len(yr_ic) > 0 else 0.0
    spreads = _compute_spreads(df_sig, start, end)
    ac = _signal_autocorr(df_sig, start, end, lags=(5, 20, 60))
    return {
        "mean_ic": mean_ic,
        "nw_t_19": nw_t,
        "pos_year_frac": pos_frac,
        "n_years": int(len(yr_ic)),
        "top500_ic": mean_500,
        "top500_retention": ret_500,
        **spreads,
        "ac_5d": ac[5],
        "ac_20d": ac[20],
        "ac_60d": ac[60],
    }


def _format_daily_export(scenario: str, daily_df: pl.DataFrame, ic_df: pl.DataFrame) -> pl.DataFrame:
    j = daily_df.join(ic_df, on="dlycaldt", how="left").sort("dlycaldt")
    gr = j["gross_ret"].to_numpy()
    nr = j["net_ret"].to_numpy()
    cum_g = np.cumprod(1.0 + gr)
    cum_n = np.cumprod(1.0 + nr)
    peak_n = np.maximum.accumulate(cum_n)
    dd = cum_n / np.where(peak_n > 0.0, peak_n, 1.0) - 1.0
    return j.with_columns(
        pl.lit(scenario).alias("scenario"),
        pl.when(pl.col("dlycaldt") <= DEV_END)
        .then(pl.lit("Dev (2005-2017)"))
        .otherwise(pl.lit("Contaminated Dev / Post-Mortem (2018-2023)"))
        .alias("window_label"),
        pl.Series("cum_gross", cum_g, dtype=pl.Float64),
        pl.Series("cum_net", cum_n, dtype=pl.Float64),
        pl.Series("drawdown", dd, dtype=pl.Float64),
        (pl.col("turnover") * 252.0).alias("turnover_2w"),
        (pl.col("net_ret").rolling_std(window_size=20) * SQRT_252).alias("rolling_vol_20d"),
    ).select(
        [
            pl.col("dlycaldt").alias("date"),
            "scenario",
            "window_label",
            "gross_ret",
            "net_ret",
            "long_gross_ret",
            "short_gross_ret",
            "tc_cost",
            "borrow_cost",
            "cum_gross",
            "cum_net",
            "drawdown",
            "turnover_2w",
            pl.col("gross_leverage").alias("gross_lev"),
            pl.col("net_leverage").alias("net_lev"),
            "n_long",
            "n_short",
            "rolling_vol_20d",
            pl.col("rank_ic").alias("daily_rank_ic"),
        ]
    )


def main() -> None:
    t_start = time.perf_counter()
    warnings.filterwarnings("ignore")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    ART_DIR.mkdir(parents=True, exist_ok=True)

    # Prior trial count (read-only)
    n_prior = 0
    prior_strat_srs: list[float] = []
    all_trial_srs: list[float] = []
    with PRIOR_TRIALS_PATH.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            n_prior += 1
            rec = json.loads(line)
            st = rec.get("stage", "")
            for kk in ("net_sharpe", "val_net_sharpe", "stress_2x_net_sharpe"):
                v = rec.get(kk)
                if isinstance(v, (int, float)) and math.isfinite(v):
                    all_trial_srs.append(float(v))
            if st in (
                "ablation_oos_summary",
                "spec_v3_3_linear_cost_decay",
                "phase2_freeze_to_control",
                "phase3_tcn_oos_backtest",
                "phase4_locked_test_2018_2023",
            ):
                v = rec.get("net_sharpe")
                if isinstance(v, (int, float)) and math.isfinite(v):
                    prior_strat_srs.append(float(v))

    logger = TrialLogger(V4_TRIALS_PATH, resume=False)
    print(f"=== v4.0 H=20 PIPELINE | N_prior={n_prior} | Vault >= {VAULT_START} STRICTLY LOCKED ===", flush=True)

    # Step 1: Load or build H=20 labels
    df_lbl = _guard_vault(
        load_or_build_v4_h20_labels(
            panel_path=DEFAULT_PANEL_PATH,
            clean_path=DEFAULT_CLEAN_AUX_PATH,
            cache_path=DEFAULT_V4_LABELS_CACHE,
            horizon=V4_HORIZON,
            max_dt=DEFAULT_MAX_DT,
        ),
        "v4_h20_labels",
    )

    # Load frozen 1992-2023 panel and join H=20 labels
    drop_h5 = [
        "fwd_ret_5d",
        "r_res",
        "y_win",
        "y_vol",
        "y_rank",
        "label_unfilled",
        "label_delist_truncated",
        "label_rolled_forward",
        "label_censored",
        "label_gap_spanned",
        "label_status_code",
        "label_exit_date",
        "label_status",
    ]
    df_panel = pl.read_parquet(str(DEFAULT_PANEL_PATH))
    _guard_vault(df_panel, "panel_1992_2023")
    keep_cols = [c for c in df_panel.columns if c not in drop_h5]
    df_panel = df_panel.select(keep_cols).join(
        df_lbl.select(["permno", "dlycaldt", "r_res_20", "sigma_res_20", "y_rank_20", "y_vol_20", "exit_date_20"]),
        on=["permno", "dlycaldt"],
        how="left",
    )
    del df_lbl
    gc.collect()
    all_dates = sorted(df_panel["dlycaldt"].unique().to_list())
    df_can = df_panel.filter(pl.col("can_open")).sort(["dlycaldt", "permno"])
    del df_panel
    gc.collect()

    # Step 2: Walk-forward Ridge & LightGBM (19 folds 2005-2023, 21-day purge)
    lgbm_raw, lgbm_winners = _run_wf_model(
        "lgbm_h20", "lgbm", df_can, all_dates, False, FROZEN_LGBM_GRID, logger
    )
    ridge_raw, ridge_winners = _run_wf_model(
        "ridge_h20", "ridge", df_can, all_dates, True, tuple({"alpha": a} for a in RIDGE_ALPHAS), logger
    )

    # 12-to-2m momentum baseline (2003-2023)
    mom_raw_path = CACHE_DIR / "raw_mom12_2_2003_2023.parquet"
    if mom_raw_path.exists():
        mom_raw = _guard_vault(pl.read_parquet(str(mom_raw_path)), "mom_raw")
    else:
        mom_raw = standardize_z_clipped_daily(
            df_can.filter(pl.col("dlycaldt") >= VAL_WARM_START).select([*_META_COLS, "mom_12_2"]),
            "mom_12_2",
            "z_std",
            "can_open",
            clip=3.5,
        ).drop("mom_12_2")
        mom_raw.write_parquet(str(mom_raw_path))

    del df_can
    gc.collect()

    # Step 3: Robust & OLS Calibration (no retraining for OLS ablation)
    print("\n=== Running Causal Calibration (Robust Rank-IC x MAD vs. Legacy OLS, purge=21d) ===", flush=True)
    tc = time.perf_counter()
    lgbm_cal_rob = _calibrate_by_fold_target(lgbm_raw, lgbm_winners, method="robust")
    lgbm_cal_ols = _calibrate_by_fold_target(lgbm_raw, lgbm_winners, method="ols")
    ridge_cal_rob = _calibrate_by_fold_target(ridge_raw, ridge_winners, method="robust")
    mom_cal_rob = _guard_vault(
        calibrate_mu_robust_causal(
            mom_raw,
            target_type="y_rank",
            z_col="z_std",
            r_res_col="r_res_20",
            sigma_col="sigma_res_20",
            exit_date_col="exit_date_20",
            window=252,
            prior_window=756,
            purge_days=PURGE_DAYS,
            shrink=0.5,
            clip_z=None,
        ),
        "mom_cal_rob",
    )
    print(f"Calibration complete in {time.perf_counter()-tc:.1f}s", flush=True)

    p_lgbm_rob = CACHE_DIR / "cal_lgbm_h20_robust.parquet"
    p_lgbm_ols = CACHE_DIR / "cal_lgbm_h20_ols.parquet"
    p_ridge_rob = CACHE_DIR / "cal_ridge_h20_robust.parquet"
    p_mom_rob = CACHE_DIR / "cal_mom12_2_robust.parquet"
    lgbm_cal_rob.write_parquet(str(p_lgbm_rob))
    lgbm_cal_ols.write_parquet(str(p_lgbm_ols))
    ridge_cal_rob.write_parquet(str(p_ridge_rob))
    mom_cal_rob.write_parquet(str(p_mom_rob))

    # Calibration diagnostics CSV (2005-2017, 2018-2023, 2005-2023, and yearly 2018-2023)
    rob_days = _cal_zero_stats(lgbm_cal_rob)
    ols_days = _cal_zero_stats(lgbm_cal_ols)
    cal_diag_rows: list[dict[str, Any]] = []
    windows_diag = [
        ("2005-2017 (Dev)", DEV_START, DEV_END),
        ("2018-2023 (Contaminated Dev)", PM_START, PM_END),
        ("2005-2023 (Full)", EVAL_START, EVAL_END),
    ] + [(f"{yr}", date(yr, 1, 1), date(yr, 12, 31)) for yr in range(2018, 2024)]
    for lbl, ws, we in windows_diag:
        sr = _window_cal_zero(rob_days, ws, we)
        so = _window_cal_zero(ols_days, ws, we)
        cal_diag_rows.append(
            {
                "period": lbl,
                "n_days": sr["n_days"],
                "robust_zero_pct": sr["zero_pct"],
                "robust_median": sr["median"],
                "robust_p10": sr["p10"],
                "robust_p90": sr["p90"],
                "ols_zero_pct": so["zero_pct"],
                "ols_median": so["median"],
                "ols_p10": so["p10"],
                "ols_p90": so["p90"],
            }
        )
    cal_diag_df = pl.DataFrame(cal_diag_rows)
    cal_diag_df.write_csv(str(ART_DIR / "calibration_diagnostics.csv"))
    print("\nCalibration Diagnostics (Robust vs OLS):", flush=True)
    print(cal_diag_df, flush=True)

    # Step 4: Strictly causal Val lambda tuning on [0.25, 0.5, 1.0, 2.0, 4.0]
    val_tasks = [
        {"model": "lgbm_h20", "sig_path": str(p_lgbm_rob), "lam": lam} for lam in LAM_GRID
    ] + [
        {"model": "ridge_h20", "sig_path": str(p_ridge_rob), "lam": lam} for lam in LAM_GRID
    ] + [
        {"model": "mom12_2", "sig_path": str(p_mom_rob), "lam": lam} for lam in LAM_GRID
    ]
    print(f"\n=== Running {len(val_tasks)} Val Lambda Tuning Backtests (2003-2022, 8 workers) ===", flush=True)
    tv = time.perf_counter()
    val_by_model: dict[str, dict[float, pl.DataFrame]] = {"lgbm_h20": {}, "ridge_h20": {}, "mom12_2": {}}
    with ProcessPoolExecutor(max_workers=8, initializer=_init_bt_worker, initargs=(str(DEFAULT_CLEAN_AUX_PATH),)) as pool:
        for mdl, lam, df_v in pool.map(_worker_run_val_bt, val_tasks):
            val_by_model[mdl][lam] = df_v
    print(f"Val lambda tuning backtests done in {time.perf_counter()-tv:.1f}s", flush=True)

    lam_lgbm, lam_rec_lgbm = _select_lambda_causal(val_by_model["lgbm_h20"])
    lam_ridge, lam_rec_ridge = _select_lambda_causal(val_by_model["ridge_h20"])
    lam_mom, lam_rec_mom = _select_lambda_causal(val_by_model["mom12_2"])
    for mdl, recs in (("lgbm_h20", lam_rec_lgbm), ("ridge_h20", lam_rec_ridge), ("mom12_2", lam_rec_mom)):
        for r in recs:
            logger.log({"stage": f"v4_h20_val_lambda_{mdl}", **r})
    print(f"LGBM selected lam (2005-2023): {lam_lgbm}", flush=True)
    print(f"Ridge selected lam (2005-2023): {lam_ridge}", flush=True)
    print(f"Mom12-2 selected lam (2005-2023): {lam_mom}", flush=True)

    # Step 5: Chained Clarabel Backtests (2005-2023, opt_c=1.0x, decay=1.0)
    bt_tasks = [
        {"key": "lgbm_h20_primary", "sig_path": str(p_lgbm_rob), "lam_by_year": lam_lgbm, "htb_col": "htb_shortint", "spread_floor": 0.0003, "commission": 0.0002, "aum": DEFAULT_AUM, "cost_mult": 1.0, "borrow_annual": 0.005},
        {"key": "lgbm_h20_2x", "sig_path": str(p_lgbm_rob), "lam_by_year": lam_lgbm, "htb_col": "htb_shortint", "spread_floor": 0.0003, "commission": 0.0002, "aum": DEFAULT_AUM, "cost_mult": 2.0, "borrow_annual": 0.005},
        {"key": "lgbm_h20_bor150", "sig_path": str(p_lgbm_rob), "lam_by_year": lam_lgbm, "htb_col": "htb_shortint", "spread_floor": 0.0003, "commission": 0.0002, "aum": DEFAULT_AUM, "cost_mult": 1.0, "borrow_annual": 0.015},
        {"key": "lgbm_h20_aum100", "sig_path": str(p_lgbm_rob), "lam_by_year": lam_lgbm, "htb_col": "htb_shortint", "spread_floor": 0.0003, "commission": 0.0002, "aum": 100e6, "cost_mult": 1.0, "borrow_annual": 0.005},
        {"key": "lgbm_h20_aum250", "sig_path": str(p_lgbm_rob), "lam_by_year": lam_lgbm, "htb_col": "htb_shortint", "spread_floor": 0.0003, "commission": 0.0002, "aum": 250e6, "cost_mult": 1.0, "borrow_annual": 0.005},
        {"key": "lgbm_h20_raw_qhs", "sig_path": str(p_lgbm_rob), "lam_by_year": lam_lgbm, "htb_col": "htb_shortint", "spread_floor": 0.0, "commission": 0.00015, "aum": DEFAULT_AUM, "cost_mult": 1.0, "borrow_annual": 0.005},
        {"key": "lgbm_h20_is_htb", "sig_path": str(p_lgbm_rob), "lam_by_year": lam_lgbm, "htb_col": "is_htb", "spread_floor": 0.0003, "commission": 0.0002, "aum": DEFAULT_AUM, "cost_mult": 1.0, "borrow_annual": 0.005},
        {"key": "lgbm_h20_ols_cal", "sig_path": str(p_lgbm_ols), "lam_by_year": lam_lgbm, "htb_col": "htb_shortint", "spread_floor": 0.0003, "commission": 0.0002, "aum": DEFAULT_AUM, "cost_mult": 1.0, "borrow_annual": 0.005},
        {"key": "ridge_h20_primary", "sig_path": str(p_ridge_rob), "lam_by_year": lam_ridge, "htb_col": "htb_shortint", "spread_floor": 0.0003, "commission": 0.0002, "aum": DEFAULT_AUM, "cost_mult": 1.0, "borrow_annual": 0.005},
        {"key": "mom12_2_primary", "sig_path": str(p_mom_rob), "lam_by_year": lam_mom, "htb_col": "htb_shortint", "spread_floor": 0.0003, "commission": 0.0002, "aum": DEFAULT_AUM, "cost_mult": 1.0, "borrow_annual": 0.005},
    ]

    print(f"\n=== Running {len(bt_tasks)} Chained 2005-2023 Clarabel Backtests (8 workers) ===", flush=True)
    tb = time.perf_counter()
    bt_out: dict[str, tuple[pl.DataFrame, dict[str, Any]]] = {}
    with ProcessPoolExecutor(max_workers=8, initializer=_init_bt_worker, initargs=(str(DEFAULT_CLEAN_AUX_PATH),)) as pool:
        for k, d_df, s in pool.map(_worker_run_chained_bt, bt_tasks):
            bt_out[k] = (d_df, s)
    print(f"Chained backtests done in {time.perf_counter()-tb:.1f}s", flush=True)

    # Signal Quality Tables
    print("\n=== Computing Signal Quality, FF5+UMD, Bootstrap & DSR ===", flush=True)
    sig_eval_frames = {
        "lgbm_h20": lgbm_cal_rob.filter(pl.col("dlycaldt") >= EVAL_START),
        "ridge_h20": ridge_cal_rob.filter(pl.col("dlycaldt") >= EVAL_START),
        "mom12_2": mom_cal_rob.filter(pl.col("dlycaldt") >= EVAL_START),
    }
    ic_dfs: dict[str, pl.DataFrame] = {}
    ic_500_dfs: dict[str, pl.DataFrame] = {}
    sig_quality: dict[str, dict[str, Any]] = {}
    for m_key, m_df in sig_eval_frames.items():
        ic_f, _ = compute_daily_rank_ic(m_df, "z_std", "r_res_20", "can_open")
        ic_5, _ = compute_daily_rank_ic(m_df.filter(pl.col("adv_rank") <= 500), "z_std", "r_res_20", "can_open")
        ic_dfs[m_key] = ic_f
        ic_500_dfs[m_key] = ic_5
        sig_quality[m_key] = {
            "dev_2005_2017": _signal_summary_window(m_df, ic_f, ic_5, DEV_START, DEV_END),
            "pm_2018_2023": _signal_summary_window(m_df, ic_f, ic_5, PM_START, PM_END),
            "full_2005_2023": _signal_summary_window(m_df, ic_f, ic_5, EVAL_START, EVAL_END),
        }

    # FF5 + UMD (strictly <= 2023-12-31, NW lags=20)
    ff5 = (
        pl.read_csv(str(FF5_PATH))
        .with_columns(pl.col("date").str.to_date("%Y-%m-%d"))
        .filter((pl.col("date") >= EVAL_START) & (pl.col("date") <= DEFAULT_MAX_DT))
        .sort("date")
    )
    assert ff5["date"].max() <= DEFAULT_MAX_DT

    win_defs = (
        ("dev_2005_2017", DEV_START, DEV_END),
        ("pm_2018_2023", PM_START, PM_END),
        ("full_2005_2023", EVAL_START, EVAL_END),
    )
    ff5_res: dict[str, dict[str, Any]] = {}
    bt_window_stats: dict[str, dict[str, Any]] = {}
    for t in bt_tasks:
        k = t["key"]
        d_df, full_s = bt_out[k]
        ff5_res[k] = {}
        bt_window_stats[k] = {"solver_diagnostics": full_s["diagnostics"]}
        for wname, ws, we in win_defs:
            bt_window_stats[k][wname] = _slice_bt_stats(d_df, ws, we)
            jf = (
                d_df.filter((pl.col("dlycaldt") >= ws) & (pl.col("dlycaldt") <= we))
                .select([pl.col("dlycaldt").alias("date"), "net_ret"])
                .join(ff5, on="date", how="inner")
                .sort("date")
            )
            ff5_res[k][wname] = _ols_nw_regression(jf["net_ret"].to_numpy(), jf, lags=20)

        logger.log(
            {
                "stage": "v4_h20_backtest_summary",
                "scenario": k,
                "htb_col": t["htb_col"],
                "spread_floor": t["spread_floor"],
                "commission": t["commission"],
                "aum": t["aum"],
                "cost_mult": t["cost_mult"],
                "borrow_annual": t["borrow_annual"],
                "net_sharpe": bt_window_stats[k]["full_2005_2023"]["net_sharpe"],
                "dev_net_sharpe": bt_window_stats[k]["dev_2005_2017"]["net_sharpe"],
                "pm_net_sharpe": bt_window_stats[k]["pm_2018_2023"]["net_sharpe"],
                "ann_turnover": bt_window_stats[k]["full_2005_2023"]["ann_turnover"],
                "max_drawdown": bt_window_stats[k]["full_2005_2023"]["max_drawdown"],
                "n_infeasible": full_s["diagnostics"]["n_infeasible"],
                "n_failed": full_s["diagnostics"]["n_failed"],
            }
        )

    # DSR (cumulative N_total = N_prior + N_v4; strategy-level N_strat)
    n_v4 = logger.count
    n_total = n_prior + n_v4
    v4_strat_srs = [bt_window_stats[t["key"]]["full_2005_2023"]["net_sharpe"] for t in bt_tasks]
    comb_strat_srs = prior_strat_srs + v4_strat_srs
    comb_all_srs = all_trial_srs + v4_strat_srs
    var_raw = float(np.var(np.array(comb_all_srs) / SQRT_252, ddof=1))
    var_strat = float(np.var(np.array(comb_strat_srs) / SQRT_252, ddof=1))

    dsr_res: dict[str, Any] = {
        "meta": {
            "n_prior": n_prior,
            "n_v4": n_v4,
            "n_total": n_total,
            "n_strat_prior": len(prior_strat_srs),
            "n_strat_v4": len(v4_strat_srs),
            "n_strat_total": len(comb_strat_srs),
        },
        "full_2005_2023_raw": {},
        "full_2005_2023_strat": {},
        "pm_2018_2023_strat": {},
    }
    for k in ("lgbm_h20_primary", "lgbm_h20_raw_qhs", "lgbm_h20_is_htb", "ridge_h20_primary", "mom12_2_primary"):
        rf = bt_out[k][0]["net_ret"].to_numpy()
        rp = bt_out[k][0].filter(pl.col("dlycaldt") >= PM_START)["net_ret"].to_numpy()
        dsr_res["full_2005_2023_raw"][k] = _compute_dsr(rf, n_total, var_raw)
        dsr_res["full_2005_2023_strat"][k] = _compute_dsr(rf, len(comb_strat_srs), var_strat)
        dsr_res["pm_2018_2023_strat"][k] = _compute_dsr(rp, len(comb_strat_srs), var_strat)

    # Moving Block Bootstrap (block_len=40 = 2H, n_boot=2000)
    boot_vs_mom = {}
    boot_vs_ridge = {}
    for wname, ws, we in win_defs:
        lm = bt_out["lgbm_h20_primary"][0].filter((pl.col("dlycaldt") >= ws) & (pl.col("dlycaldt") <= we)).select(["dlycaldt", pl.col("net_ret").alias("r_l")])
        mm = bt_out["mom12_2_primary"][0].filter((pl.col("dlycaldt") >= ws) & (pl.col("dlycaldt") <= we)).select(["dlycaldt", pl.col("net_ret").alias("r_m")])
        rg = bt_out["ridge_h20_primary"][0].filter((pl.col("dlycaldt") >= ws) & (pl.col("dlycaldt") <= we)).select(["dlycaldt", pl.col("net_ret").alias("r_r")])
        jm = lm.join(mm, on="dlycaldt", how="inner").sort("dlycaldt")
        jr = lm.join(rg, on="dlycaldt", how="inner").sort("dlycaldt")
        boot_vs_mom[wname] = moving_block_bootstrap_sharpe_delta_ci(jm["r_l"].to_numpy(), jm["r_m"].to_numpy(), block_len=40, n_boot=2000, seed=42)
        boot_vs_ridge[wname] = moving_block_bootstrap_sharpe_delta_ci(jr["r_l"].to_numpy(), jr["r_r"].to_numpy(), block_len=40, n_boot=2000, seed=42)

    # Export artifacts
    def _ic_for_key(k: str) -> pl.DataFrame:
        if k.startswith("ridge"):
            return ic_dfs["ridge_h20"]
        if k.startswith("mom"):
            return ic_dfs["mom12_2"]
        return ic_dfs["lgbm_h20"]

    daily_long = pl.concat([_format_daily_export(t["key"], bt_out[t["key"]][0], _ic_for_key(t["key"])) for t in bt_tasks]).sort(["scenario", "date"])
    assert daily_long["date"].max() <= DEFAULT_MAX_DT
    daily_long.write_parquet(str(ART_DIR / "daily_pnl.parquet"))

    yearly_rows: list[dict[str, Any]] = []
    for t in bt_tasks:
        k = t["key"]
        j = bt_out[k][0].join(_ic_for_key(k), on="dlycaldt", how="left").sort("dlycaldt")
        for yr in range(2005, 2024):
            sub = j.filter(pl.col("dlycaldt").dt.year() == yr)
            gr = sub["gross_ret"].to_numpy()
            nr = sub["net_ret"].to_numpy()
            ics = sub["rank_ic"].drop_nulls().to_numpy()
            s_yr = summarize_backtest(sub)
            cov_yr = float(s_yr["gross_per_unit_traded"] / s_yr["cost_per_unit_traded"]) if s_yr.get("cost_per_unit_traded", 0.0) > 1e-12 else 0.0
            yearly_rows.append(
                {
                    "scenario": k,
                    "year": yr,
                    "window_label": "Dev" if yr <= 2017 else "Contaminated Dev / Post-Mortem",
                    "rank_ic": float(np.mean(ics)) if len(ics) > 0 else 0.0,
                    "gross_sharpe": _sharpe_ann(gr),
                    "net_sharpe": _sharpe_ann(nr),
                    "ann_net_ret": float(np.prod(1.0 + nr) - 1.0),
                    "realized_vol": float(np.std(nr, ddof=1) * SQRT_252),
                    "max_dd": _max_dd(nr),
                    "turnover_2w": float(sub["turnover"].mean() * 252.0),
                    "cost_coverage": cov_yr,
                }
            )
    pl.DataFrame(yearly_rows).sort(["scenario", "year"]).write_csv(str(ART_DIR / "yearly_summary.csv"))
    (ART_DIR / "ff5_regression.json").write_text(json.dumps(ff5_res, indent=2) + "\n", encoding="utf-8")
    (ART_DIR / "dsr_summary.json").write_text(json.dumps(dsr_res, indent=2) + "\n", encoding="utf-8")

    # Pre-Vault Decision Criteria on 2018-2023 (Contaminated Dev), lgbm_h20_primary (htb_shortint + 5.0 bps floor, 1x, $25M)
    pm1 = bt_window_stats["lgbm_h20_primary"]["pm_2018_2023"]
    pm2 = bt_window_stats["lgbm_h20_2x"]["pm_2018_2023"]
    pm_ff = ff5_res["lgbm_h20_primary"]["pm_2018_2023"]
    pm_cal_rob = _window_cal_zero(rob_days, PM_START, PM_END)
    pm_cal_ols = _window_cal_zero(ols_days, PM_START, PM_END)

    criteria = {
        "net_sharpe_1x_ge_0_70": pm1["net_sharpe"] >= 0.70,
        "net_sharpe_2x_ge_0_35": pm2["net_sharpe"] >= 0.35,
        "turnover_2w_le_40x": pm1["ann_turnover"] <= 40.0,
        "max_dd_le_15pct": pm1["max_drawdown"] >= -0.15,
        "cost_coverage_ge_2_0x": pm1["cost_coverage"] >= 2.0,
        "cal_beta_zero_lt_5pct": pm_cal_rob["zero_pct"] < 5.0,
        "positive_ff5_alpha": pm_ff["alpha_ann"] > 0.0,
        "zero_solver_failures": (
            bt_window_stats["lgbm_h20_primary"]["solver_diagnostics"]["n_failed"] == 0
            and bt_window_stats["lgbm_h20_primary"]["solver_diagnostics"]["n_infeasible"] == 0
        ),
    }
    verdict_pass = all(criteria.values())

    # Write markdown report
    lines = [
        "# v4.0 Report — Horizon-Matched `H = 20`, Robust `Rank-IC × MAD` Calibration & `htb_shortint`",
        "",
        "> **VAULT STATUS:** `2024–2025` Vault **STRICTLY LOCKED** (`max_dt <= 2023-12-31`, `max_exit_date <= 2023-12-31`).",
        "> **CONTAMINATION DISCLOSURE:** `2005–2017` = *Dev*; `2018–2023` = *Contaminated Dev / Post-Mortem Window (NOT untouched OOS)*.",
        f"> **Cumulative Trials:** `N_prior = {n_prior}` + `N_v4 = {n_v4}` = **`N_total = {n_total}`** | Strategy-level `N_strat = {len(comb_strat_srs)}`.",
        f"> **Pre-Vault Verdict (`2018–2023` Contaminated Dev, `htb_shortint` + `5.0 bps` floor, `1x`, `$25M`):** **{'PASS — JUSTIFY ONE-SHOT 2024–2025 VAULT CHECK' if verdict_pass else 'FAIL — FREEZE PURE OHLCV+COMP+SI & PIVOT TO PATH B'}**",
        "",
        "## 1. Signal Quality Table (`H = 20`, NW `lags = 19`)",
        "",
        "| Model | Period | Label | Rank IC | NW t (19) | % Pos Yrs | Top-500 Ret | D10–D1 Ann (S) | Q5–Q1 Ann (S) | AC (5d / 20d / 60d) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    period_labels = [
        ("dev_2005_2017", "2005–2017", "*Dev*"),
        ("pm_2018_2023", "2018–2023", "*Contaminated Dev*"),
        ("full_2005_2023", "2005–2023", "*Full (Dev+Contam)*"),
    ]
    for m_key in ("lgbm_h20", "ridge_h20", "mom12_2"):
        for wk, wp, wl in period_labels:
            sq = sig_quality[m_key][wk]
            lines.append(
                f"| `{m_key}` | {wp} | {wl} | {sq['mean_ic']:+.5f} | {sq['nw_t_19']:+.2f} | {sq['pos_year_frac']*100:.1f}% "
                f"| {sq['top500_retention']*100:.1f}% | {sq['d10_d1_ann_ret']*100:+.2f}% ({sq['d10_d1_sharpe']:+.2f}) "
                f"| {sq['q5_q1_ann_ret']*100:+.2f}% ({sq['q5_q1_sharpe']:+.2f}) "
                f"| {sq['ac_5d']:+.3f} / {sq['ac_20d']:+.3f} / {sq['ac_60d']:+.3f} |"
            )

    lines.extend([
        "",
        "### Calibration Ablation (`LGBM H = 20`, no retraining): `Robust (Rank-IC × MAD)` vs. `OLS (Fix #1)`",
        "",
        "| Period | Days | Robust `beta==0%` | Robust med (p10–p90) | OLS `beta==0%` | OLS med (p10–p90) |",
        "|---|---:|---:|---|---:|---|",
    ])
    for r in cal_diag_rows:
        lines.append(
            f"| {r['period']} | {r['n_days']} | **{r['robust_zero_pct']:.1f}%** | {r['robust_median']:.5f} ({r['robust_p10']:.5f}–{r['robust_p90']:.5f}) "
            f"| **{r['ols_zero_pct']:.1f}%** | {r['ols_median']:.5f} ({r['ols_p10']:.5f}–{r['ols_p90']:.5f}) |"
        )

    lines.extend([
        "",
        "## 2. Portfolio & Stress Table (`$25M` unless noted, `H = 20`, `opt_c = 1.0x`, `decay = 1.0`)",
        "",
        "| Scenario | Period | Label | Net S | Grs S | 2W TO | Max DD | Vol | Cov | FF5 α (NW t) | R² | Solver (Opt/Inacc/Infeas/Fail) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|---|",
    ])
    for t in bt_tasks:
        k = t["key"]
        sd = bt_window_stats[k]["solver_diagnostics"]
        sstr = f"{sd['n_optimal']}/{sd['n_optimal_inaccurate']}/{sd['n_infeasible']}/{sd['n_failed']}"
        for wk, wp, wl in period_labels:
            ws = bt_window_stats[k][wk]
            ff = ff5_res[k][wk]
            lines.append(
                f"| `{k}` | {wp} | {wl} | {ws['net_sharpe']:+.3f} | {ws['gross_sharpe']:+.3f} | {ws['ann_turnover']:.1f}x "
                f"| {ws['max_drawdown']:.2%} | {ws['ann_vol']:.2%} | {ws['cost_coverage']:.2f}x "
                f"| {ff['alpha_ann']:+.2%} ({ff['alpha_t_nw']:+.2f}) | {ff['r2']:.4f} | {sstr} |"
            )

    lines.extend([
        "",
        "## 3. Year-by-Year Table (`2018–2023`, *Contaminated Dev / Post-Mortem Window*)",
        "",
        "| Yr | Rank IC | `primary` (5bps floor) Net S | Net Ret | Vol | DD | 2W TO | Cov | `raw_qhs` (no floor) Net S | Net Ret | 2W TO |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    yp = {r["year"]: r for r in yearly_rows if r["scenario"] == "lgbm_h20_primary"}
    yr_raw = {r["year"]: r for r in yearly_rows if r["scenario"] == "lgbm_h20_raw_qhs"}
    for yr in range(2018, 2024):
        a, b = yp[yr], yr_raw[yr]
        lines.append(
            f"| {yr} | {a['rank_ic']:+.5f} | {a['net_sharpe']:+.2f} | {a['ann_net_ret']:+.2%} | {a['realized_vol']:.2%} "
            f"| {a['max_dd']:.2%} | {a['turnover_2w']:.1f}x | {a['cost_coverage']:.2f}x "
            f"| {b['net_sharpe']:+.2f} | {b['ann_net_ret']:+.2%} | {b['turnover_2w']:.1f}x |"
        )

    lines.extend([
        "",
        "## 4. DSR & Paired Block Bootstrap (`block_len = 40`, `2,000` resamples)",
        "",
        f"- **Cumulative Trials:** `N_total = {n_total}` (`N_prior = {n_prior}`, `N_v4 = {n_v4}`), `N_strat = {len(comb_strat_srs)}`.",
        f"- **DSR `lgbm_h20_primary` (`2005–2023`):** raw `DSR = {dsr_res['full_2005_2023_raw']['lgbm_h20_primary']['dsr']:.4f}` (SR0={dsr_res['full_2005_2023_raw']['lgbm_h20_primary']['sr0_ann']:.2f}), strategy-level `DSR = {dsr_res['full_2005_2023_strat']['lgbm_h20_primary']['dsr']:.4f}` (SR0={dsr_res['full_2005_2023_strat']['lgbm_h20_primary']['sr0_ann']:.2f}).",
        f"- **DSR `lgbm_h20_primary` (`2018–2023` *Contaminated Dev*, strat):** `DSR = {dsr_res['pm_2018_2023_strat']['lgbm_h20_primary']['dsr']:.4f}`.",
        f"- **Bootstrap ΔSharpe vs `mom12_2_primary`:** Dev `{boot_vs_mom['dev_2005_2017']['point']:+.3f}` [{boot_vs_mom['dev_2005_2017']['ci_low']:+.3f}, {boot_vs_mom['dev_2005_2017']['ci_high']:+.3f}] | Contam Dev `{boot_vs_mom['pm_2018_2023']['point']:+.3f}` [{boot_vs_mom['pm_2018_2023']['ci_low']:+.3f}, {boot_vs_mom['pm_2018_2023']['ci_high']:+.3f}] | Full `{boot_vs_mom['full_2005_2023']['point']:+.3f}` [{boot_vs_mom['full_2005_2023']['ci_low']:+.3f}, {boot_vs_mom['full_2005_2023']['ci_high']:+.3f}].",
        f"- **Bootstrap ΔSharpe vs `ridge_h20_primary`:** Dev `{boot_vs_ridge['dev_2005_2017']['point']:+.3f}` [{boot_vs_ridge['dev_2005_2017']['ci_low']:+.3f}, {boot_vs_ridge['dev_2005_2017']['ci_high']:+.3f}] | Contam Dev `{boot_vs_ridge['pm_2018_2023']['point']:+.3f}` [{boot_vs_ridge['pm_2018_2023']['ci_low']:+.3f}, {boot_vs_ridge['pm_2018_2023']['ci_high']:+.3f}] | Full `{boot_vs_ridge['full_2005_2023']['point']:+.3f}` [{boot_vs_ridge['full_2005_2023']['ci_low']:+.3f}, {boot_vs_ridge['full_2005_2023']['ci_high']:+.3f}].",
        "",
        "## 5. Pre-Vault Decision Criteria Check (`2018–2023` *Contaminated Dev*, `lgbm_h20_primary`)",
        "",
    ])
    for ck, cv in criteria.items():
        lines.append(f"- `{ck}`: **{'PASS' if cv else 'FAIL'}**")
    lines.extend([
        "",
        f"*(Robust `cal_beta == 0` = `{pm_cal_rob['zero_pct']:.1f}%` vs OLS `{pm_cal_ols['zero_pct']:.1f}%`.)*",
        "",
        f"Artifacts: `{ART_DIR}/`. Elapsed: `{time.perf_counter()-t_start:.1f}s`.",
    ])
    REPORT_MD_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")

    payload = {
        "n_prior": n_prior,
        "n_v4": n_v4,
        "n_total": n_total,
        "verdict_pass": verdict_pass,
        "criteria": criteria,
        "sig_quality": sig_quality,
        "cal_diagnostics": cal_diag_rows,
        "bt_window_stats": bt_window_stats,
        "ff5": ff5_res,
        "dsr": dsr_res,
        "boot_vs_mom": boot_vs_mom,
        "boot_vs_ridge": boot_vs_ridge,
        "lgbm_winners": lgbm_winners,
        "ridge_winners": ridge_winners,
        "lam_lgbm": lam_lgbm,
        "lam_ridge": lam_ridge,
        "lam_mom": lam_mom,
        "elapsed_seconds": round(time.perf_counter() - t_start, 2),
    }
    REPORT_JSON_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(f"\n=== v4.0 COMPLETE in {payload['elapsed_seconds']}s ===", flush=True)
    print(f"Pre-Vault Verdict (2018-2023 Contaminated Dev): {'PASS' if verdict_pass else 'FAIL'}", flush=True)
    print(f"Criteria: {criteria}", flush=True)
    print(f"Report: {REPORT_MD_PATH}", flush=True)


if __name__ == "__main__":
    main()
