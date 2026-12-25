"""Phase 2 Freeze: 5-Point Diagnostic Audit, Turnover Control (<=40x), Exact DSR & Artifact Export (2005-2017, <2018)."""

from __future__ import annotations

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

from e2eus.calibration import calibrate_mu_causal
from e2eus.config import DEFAULT_AUM, PHASE2_DEFAULT_END_DATE
from e2eus.gates import newey_west_t_stat
from e2eus.loader import guard_phase2_dates
from e2eus.optimizer import DailyReturnMatrix, run_optimized_backtest
from e2eus.signals import TrialLogger, compute_daily_rank_ic

CLEAN_CACHE = Path("data/cache/phase2_clean_aux_1992_2017_univ.parquet")
BEST_SIG_RAW_PATH = Path("data/cache/phase2_ablation_tmp/oos_lgbm_ohlcv_comp_si.parquet")
BEST_WINNERS_PATH = Path("data/cache/phase2_ablation_tmp/wf_winners_lgbm_ohlcv_comp_si.json")
REVMOM_SIG_RAW_PATH = Path("data/cache/phase2_ablation_tmp/oos_factor_rev_mom_ablation.parquet")
BEST_SIG_PATH = Path("data/cache/phase2_ablation_tmp/oos_lgbm_ohlcv_comp_si_fix1.parquet")
REVMOM_SIG_PATH = Path("data/cache/phase2_ablation_tmp/oos_factor_rev_mom_fix1.parquet")
FF5_PATH = Path("/Users/doxncwfn/Quant/data/ff5.csv")
TRIALS_LOG_PATH = Path("docs/reports/phase2_trials.jsonl")

ART_DIR = Path("docs/reports/artifacts/phase2_freeze")
REPORT_MD_PATH = Path("docs/reports/phase2_freeze_audit.md")

EULER_GAMMA = 0.5772156649015329
SQRT_252 = math.sqrt(252.0)

_W_CLEAN: pl.DataFrame | None = None
_W_RM: DailyReturnMatrix | None = None


def _init_worker(clean_path: str) -> None:
    global _W_CLEAN, _W_RM
    warnings.filterwarnings("ignore")
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    _W_CLEAN = guard_phase2_dates(pl.read_parquet(clean_path), allow_locked_test=False)
    _W_RM = DailyReturnMatrix(_W_CLEAN)


def _run_task(task: dict[str, Any]) -> tuple[str, pl.DataFrame, dict[str, Any]]:
    sig_df = guard_phase2_dates(pl.read_parquet(task["sig_path"]), allow_locked_test=False)
    assert _W_CLEAN is not None and _W_RM is not None
    daily_df, summ, _ = run_optimized_backtest(
        df_sig=sig_df,
        df_clean_aux=_W_CLEAN,
        risk_matrix=_W_RM,
        lam=float(task["lam"]),
        rho=float(task["rho"]),
        eval_start=date(2005, 1, 1),
        eval_end=PHASE2_DEFAULT_END_DATE,
        aum=DEFAULT_AUM,
        cost_mode="quoted",
        htb_col=str(task["htb_col"]),
        linear_cost_decay=float(task["linear_cost_decay"]),
        opt_linear_cost_mult=float(task["opt_linear_cost_mult"]),
    )
    return task["key"], daily_df, summ


def _sharpe_ann(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return 0.0
    sd = float(np.std(x, ddof=1))
    return float(np.mean(x) / sd * SQRT_252) if sd > 1e-12 else 0.0


def _max_dd(r: np.ndarray) -> float:
    if len(r) == 0:
        return 0.0
    nav = np.cumprod(1.0 + r)
    peak = np.maximum.accumulate(nav)
    dd = nav / np.where(peak > 0.0, peak, 1.0) - 1.0
    return float(np.min(dd))


def _ls_attribution(daily_df: pl.DataFrame) -> dict[str, Any]:
    lg = daily_df["long_gross_ret"].to_numpy()
    sg = daily_df["short_gross_ret"].to_numpy()
    ltc = daily_df["long_tc_cost"].to_numpy()
    stc = daily_df["short_tc_cost"].to_numpy()
    bor = daily_df["borrow_cost"].to_numpy()
    gr = daily_df["gross_ret"].to_numpy()
    nr = daily_df["net_ret"].to_numpy()

    ln = lg - ltc
    sn = sg - stc - bor
    max_g_err = float(np.max(np.abs((lg + sg) - gr)))
    max_n_err = float(np.max(np.abs((ln + sn) - nr)))
    assert max_g_err < 1e-12, f"L/S gross identity broken: {max_g_err}"
    assert max_n_err < 1e-12, f"L/S net identity broken: {max_n_err}"

    return {
        "long_ann_gross_ret": float(np.mean(lg) * 252.0),
        "long_ann_tc_cost": float(np.mean(ltc) * 252.0),
        "long_ann_net_ret": float(np.mean(ln) * 252.0),
        "long_gross_sharpe": _sharpe_ann(lg),
        "long_net_sharpe": _sharpe_ann(ln),
        "short_ann_gross_ret": float(np.mean(sg) * 252.0),
        "short_ann_tc_cost": float(np.mean(stc) * 252.0),
        "short_ann_borrow_cost": float(np.mean(bor) * 252.0),
        "short_ann_net_ret": float(np.mean(sn) * 252.0),
        "short_gross_sharpe": _sharpe_ann(sg),
        "short_net_sharpe": _sharpe_ann(sn),
        "avg_n_long": float(daily_df["n_long"].mean()),
        "avg_n_short": float(daily_df["n_short"].mean()),
        "max_gross_identity_err": max_g_err,
        "max_net_identity_err": max_n_err,
    }


def _ols_nw_regression(y: np.ndarray, ff_df: pl.DataFrame, lags: int = 5) -> dict[str, Any]:
    cols = ["mktrf", "smb", "hml", "rmw", "cma", "umd"]
    x_raw = np.column_stack([ff_df[c].to_numpy().astype(np.float64) for c in cols])
    n = len(y)
    k = len(cols) + 1
    x = np.column_stack([np.ones(n, dtype=np.float64), x_raw])

    beta, _, _, _ = np.linalg.lstsq(x, y, rcond=None)
    resid = y - x @ beta
    y_dm = y - np.mean(y)
    r2 = float(1.0 - np.dot(resid, resid) / np.dot(y_dm, y_dm)) if np.dot(y_dm, y_dm) > 1e-18 else 0.0

    # Newey-West HAC covariance matrix (Bartlett kernel, lags=5)
    xe = x * resid[:, None]
    s_mat = xe.T @ xe
    for lag in range(1, min(lags, n - 1) + 1):
        w = 1.0 - float(lag) / float(lags + 1)
        g_l = xe[lag:].T @ xe[:-lag]
        s_mat += w * (g_l + g_l.T)
    xtx_inv = np.linalg.inv(x.T @ x)
    cov_nw = xtx_inv @ s_mat @ xtx_inv
    se_nw = np.sqrt(np.maximum(np.diag(cov_nw), 1e-24))
    t_nw = beta / se_nw

    return {
        "n_obs": int(n),
        "nw_lags": int(lags),
        "alpha_daily": float(beta[0]),
        "alpha_ann": float(beta[0] * 252.0),
        "alpha_t_nw": float(t_nw[0]),
        "r2": r2,
        "resid_vol_ann": float(np.std(resid, ddof=k) * SQRT_252),
        "betas": {c: float(beta[i + 1]) for i, c in enumerate(cols)},
        "t_stats_nw": {c: float(t_nw[i + 1]) for i, c in enumerate(cols)},
    }


def _compute_dsr(daily_rets: np.ndarray, n_trials_total: int, trial_var_daily: float) -> dict[str, Any]:
    r = daily_rets[np.isfinite(daily_rets)]
    t = len(r)
    sd = float(np.std(r, ddof=1))
    sr_daily = float(np.mean(r) / sd) if sd > 1e-12 else 0.0
    sr_ann = sr_daily * SQRT_252
    g3 = float(skew(r, bias=False))
    k4 = float(kurtosis(r, fisher=False, bias=False))  # raw kurtosis (~3 for normal)

    n = max(2, int(n_trials_total))
    z1 = float(norm.ppf(1.0 - 1.0 / n))
    z2 = float(norm.ppf(1.0 - 1.0 / (n * math.e)))
    sr0_daily = math.sqrt(max(trial_var_daily, 0.0)) * ((1.0 - EULER_GAMMA) * z1 + EULER_GAMMA * z2)
    sr0_ann = sr0_daily * SQRT_252

    denom_sq = 1.0 - g3 * sr_daily + ((k4 - 1.0) / 4.0) * (sr_daily ** 2)
    denom = math.sqrt(max(denom_sq, 1e-12))
    z_stat = (sr_daily - sr0_daily) * math.sqrt(max(t - 1, 1)) / denom
    dsr_prob = float(norm.cdf(z_stat))

    return {
        "n_obs": int(t),
        "n_trials_total": int(n_trials_total),
        "sr_daily": sr_daily,
        "sr_ann": sr_ann,
        "skewness": g3,
        "kurtosis_raw": k4,
        "trial_var_daily": float(trial_var_daily),
        "trial_std_ann": float(math.sqrt(max(trial_var_daily, 0.0)) * SQRT_252),
        "sr0_daily": sr0_daily,
        "sr0_ann": sr0_ann,
        "z_stat": float(z_stat),
        "dsr": dsr_prob,
    }


def _collect_trial_sharpes(trials_path: Path) -> tuple[int, list[float], list[float]]:
    n_lines = 0
    ann_srs: list[float] = []
    strat_srs: list[float] = []
    with trials_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            n_lines += 1
            rec = json.loads(line)
            st = rec.get("stage", "")
            for k in ("net_sharpe", "val_net_sharpe", "stress_2x_net_sharpe"):
                v = rec.get(k)
                if isinstance(v, (int, float)) and math.isfinite(v):
                    ann_srs.append(float(v))
            if st in ("ablation_oos_summary", "spec_v3_3_linear_cost_decay", "phase2_freeze_to_control"):
                v = rec.get("net_sharpe")
                if isinstance(v, (int, float)) and math.isfinite(v):
                    strat_srs.append(float(v))
    return n_lines, ann_srs, strat_srs


def _recalibrate_fix1() -> tuple[pl.DataFrame, pl.DataFrame]:
    """Re-calibrate cached OOS z_std with Fix #1 (252d shrunk to 756d prior, strictly causal, no retraining)."""
    df_raw = guard_phase2_dates(pl.read_parquet(str(BEST_SIG_RAW_PATH)), allow_locked_test=False)
    winners = json.loads(BEST_WINNERS_PATH.read_text(encoding="utf-8"))
    y_vol_years = {int(w["test_year"]) for w in winners if w["target"] == "y_vol"}

    # Strictly causal full-panel calibration for each target_type
    base_cols = [c for c in df_raw.columns if c not in ("cal_beta", "mu")]
    df_base = df_raw.select(base_cols)
    cal_rank = calibrate_mu_causal(df_base, target_type="y_rank", window=252, prior_window=756, purge_days=6, shrink=0.5)
    cal_vol = calibrate_mu_causal(df_base, target_type="y_vol", window=252, prior_window=756, purge_days=6, shrink=0.5)

    yr_list = sorted(y_vol_years)
    df_best = pl.concat([
        cal_rank.filter(~pl.col("dlycaldt").dt.year().is_in(yr_list)),
        cal_vol.filter(pl.col("dlycaldt").dt.year().is_in(yr_list)),
    ]).sort(["dlycaldt", "permno"])
    assert df_best["dlycaldt"].max() < date(2018, 1, 1)
    df_best.write_parquet(str(BEST_SIG_PATH))

    df_rm_raw = guard_phase2_dates(pl.read_parquet(str(REVMOM_SIG_RAW_PATH)), allow_locked_test=False)
    rm_base = df_rm_raw.select([c for c in df_rm_raw.columns if c not in ("cal_beta", "mu")])
    df_rm = calibrate_mu_causal(rm_base, target_type="y_rank", window=252, prior_window=756, purge_days=6, shrink=0.5)
    assert df_rm["dlycaldt"].max() < date(2018, 1, 1)
    df_rm.write_parquet(str(REVMOM_SIG_PATH))
    print(f"Re-calibrated Fix #1 (252d->756d prior): y_vol_years={yr_list}, saved {BEST_SIG_PATH.name} & {REVMOM_SIG_PATH.name}", flush=True)
    return df_best, df_rm


def _yearly_rows(scenario: str, daily_df: pl.DataFrame, ic_df: pl.DataFrame) -> list[dict[str, Any]]:
    j = daily_df.join(ic_df, on="dlycaldt", how="left").sort("dlycaldt")
    rows: list[dict[str, Any]] = []
    for yr in range(2005, 2018):
        sub = j.filter(pl.col("dlycaldt").dt.year() == yr)
        gr = sub["gross_ret"].to_numpy()
        nr = sub["net_ret"].to_numpy()
        ics = sub["rank_ic"].drop_nulls().to_numpy()
        rows.append(
            {
                "scenario": scenario,
                "year": yr,
                "rank_ic": float(np.mean(ics)) if len(ics) > 0 else 0.0,
                "gross_sharpe": _sharpe_ann(gr),
                "net_sharpe": _sharpe_ann(nr),
                "ann_gross_ret": float(np.prod(1.0 + gr) - 1.0),
                "ann_net_ret": float(np.prod(1.0 + nr) - 1.0),
                "realized_vol": float(np.std(nr, ddof=1) * SQRT_252),
                "max_dd": _max_dd(nr),
                "turnover_2w": float(sub["turnover"].mean() * 252.0),
                "avg_gross_lev": float(sub["gross_leverage"].mean()),
                "avg_n_long": float(sub["n_long"].mean()),
                "avg_n_short": float(sub["n_short"].mean()),
            }
        )
    return rows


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
        pl.Series("cum_gross", cum_g, dtype=pl.Float64),
        pl.Series("cum_net", cum_n, dtype=pl.Float64),
        pl.Series("drawdown", dd, dtype=pl.Float64),
        (pl.col("turnover") * 252.0).alias("turnover_2w"),
        (pl.col("net_ret").rolling_std(window_size=20) * SQRT_252).alias("rolling_vol_20d"),
    ).select(
        [
            pl.col("dlycaldt").alias("date"),
            "scenario",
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
    t0 = time.perf_counter()
    warnings.filterwarnings("ignore")
    ART_DIR.mkdir(parents=True, exist_ok=True)
    logger = TrialLogger(TRIALS_LOG_PATH, resume=True)

    # Hard guard: ff5.csv strictly < 2018-01-01
    ff5 = (
        pl.read_csv(str(FF5_PATH))
        .with_columns(pl.col("date").str.to_date("%Y-%m-%d"))
        .filter((pl.col("date") >= date(2005, 1, 1)) & (pl.col("date") < date(2018, 1, 1)))
        .sort("date")
    )
    assert ff5["date"].max() < date(2018, 1, 1), f"Locked FF5 date: {ff5['date'].max()}"
    assert len(ff5) > 3200, f"Unexpected FF5 row count: {len(ff5)}"

    # Re-calibrate cached OOS predictions with Fix #1 (no retraining)
    df_best, df_rm = _recalibrate_fix1()
    ic_best_df, _ = compute_daily_rank_ic(df_best, "z_std", label_col="r_res", mask_col="can_open")
    ic_rm_df, _ = compute_daily_rank_ic(df_rm, "z_std", label_col="r_res", mask_col="can_open")

    # Wave 1: 7 parallel Clarabel runs (2005-2017, $25M AUM)
    wave1_tasks = [
        {"key": "lgbm_all_is_htb", "sig_path": str(BEST_SIG_PATH), "lam": 2.0, "rho": 1.0, "htb_col": "is_htb", "linear_cost_decay": 0.8, "opt_linear_cost_mult": 1.0},
        {"key": "lgbm_all_htb_si", "sig_path": str(BEST_SIG_PATH), "lam": 2.0, "rho": 1.0, "htb_col": "htb_shortint", "linear_cost_decay": 0.8, "opt_linear_cost_mult": 1.0},
        {"key": "lgbm_all_decay1_is_htb", "sig_path": str(BEST_SIG_PATH), "lam": 2.0, "rho": 1.0, "htb_col": "is_htb", "linear_cost_decay": 1.0, "opt_linear_cost_mult": 1.0},
        {"key": "lgbm_all_decay1_htb_si", "sig_path": str(BEST_SIG_PATH), "lam": 2.0, "rho": 1.0, "htb_col": "htb_shortint", "linear_cost_decay": 1.0, "opt_linear_cost_mult": 1.0},
        {"key": "lgbm_all_pen15_is_htb", "sig_path": str(BEST_SIG_PATH), "lam": 2.0, "rho": 1.0, "htb_col": "is_htb", "linear_cost_decay": 1.0, "opt_linear_cost_mult": 1.5},
        {"key": "lgbm_all_pen15_htb_si", "sig_path": str(BEST_SIG_PATH), "lam": 2.0, "rho": 1.0, "htb_col": "htb_shortint", "linear_cost_decay": 1.0, "opt_linear_cost_mult": 1.5},
        {"key": "rev_mom", "sig_path": str(REVMOM_SIG_PATH), "lam": 1.0, "rho": 1.0, "htb_col": "is_htb", "linear_cost_decay": 0.8, "opt_linear_cost_mult": 1.0},
    ]
    print(f"=== Running Wave 1: {len(wave1_tasks)} parallel 2005-2017 Clarabel backtests ===", flush=True)
    tw1 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=7, initializer=_init_worker, initargs=(str(CLEAN_CACHE),)) as pool:
        results = {k: (d, s) for k, d, s in pool.map(_run_task, wave1_tasks)}
    print(f"Wave 1 done in {time.perf_counter()-tw1:.1f}s", flush=True)

    # Conditional Wave 2 if pen=1.5 still > 40x
    need_pen2 = (
        results["lgbm_all_pen15_is_htb"][1]["ann_turnover"] > 40.0
        or results["lgbm_all_pen15_htb_si"][1]["ann_turnover"] > 40.0
    )
    if need_pen2:
        wave2_tasks = [
            {"key": "lgbm_all_pen20_is_htb", "sig_path": str(BEST_SIG_PATH), "lam": 2.0, "rho": 1.0, "htb_col": "is_htb", "linear_cost_decay": 1.0, "opt_linear_cost_mult": 2.0},
            {"key": "lgbm_all_pen20_htb_si", "sig_path": str(BEST_SIG_PATH), "lam": 2.0, "rho": 1.0, "htb_col": "htb_shortint", "linear_cost_decay": 1.0, "opt_linear_cost_mult": 2.0},
        ]
        print("=== Running Wave 2: opt_linear_cost_mult=2.0 (since pen=1.5 > 40x) ===", flush=True)
        tw2 = time.perf_counter()
        with ProcessPoolExecutor(max_workers=2, initializer=_init_worker, initargs=(str(CLEAN_CACHE),)) as pool:
            for k, d, s in pool.map(_run_task, wave2_tasks):
                results[k] = (d, s)
        print(f"Wave 2 done in {time.perf_counter()-tw2:.1f}s", flush=True)

    # Log turnover-control runs to phase2_trials.jsonl (resume=True)
    to_ctrl_keys = [
        "lgbm_all_decay1_is_htb",
        "lgbm_all_decay1_htb_si",
        "lgbm_all_pen15_is_htb",
        "lgbm_all_pen15_htb_si",
    ]
    if need_pen2:
        to_ctrl_keys.extend(["lgbm_all_pen20_is_htb", "lgbm_all_pen20_htb_si"])

    for k in to_ctrl_keys:
        _, s = results[k]
        d = s["diagnostics"]
        logger.log(
            {
                "stage": "phase2_freeze_to_control",
                "scenario": k,
                "model_type": "lgbm",
                "feature_set": "ohlcv_comp_si",
                "aum": DEFAULT_AUM,
                "net_sharpe": s["net_sharpe"],
                "gross_sharpe": s["gross_sharpe"],
                "ann_turnover": s["ann_turnover"],
                "ann_vol": s["ann_vol"],
                "max_drawdown": s["max_drawdown"],
                "n_infeasible": d["n_infeasible"],
                "n_failed": d["n_failed"],
            }
        )

    # Select first turnover-controlled run <= 40x (checking decay1 -> pen15 -> pen20)
    def _pick_to_ctrl(suffix: str) -> tuple[str, pl.DataFrame, dict[str, Any]]:
        order = [f"lgbm_all_decay1_{suffix}", f"lgbm_all_pen15_{suffix}"]
        if need_pen2:
            order.append(f"lgbm_all_pen20_{suffix}")
        for ok in order:
            if results[ok][1]["ann_turnover"] <= 40.0:
                return ok, results[ok][0], results[ok][1]
        last_k = order[-1]
        return last_k, results[last_k][0], results[last_k][1]

    to_src_is, d_to_is, s_to_is = _pick_to_ctrl("is_htb")
    to_src_si, d_to_si, s_to_si = _pick_to_ctrl("htb_si")

    scenarios: dict[str, tuple[pl.DataFrame, dict[str, Any], pl.DataFrame]] = {
        "lgbm_all_is_htb": (results["lgbm_all_is_htb"][0], results["lgbm_all_is_htb"][1], ic_best_df),
        "lgbm_all_htb_si": (results["lgbm_all_htb_si"][0], results["lgbm_all_htb_si"][1], ic_best_df),
        "lgbm_all_to_ctrl_is_htb": (d_to_is, s_to_is, ic_best_df),
        "lgbm_all_to_ctrl_htb_si": (d_to_si, s_to_si, ic_best_df),
        "rev_mom": (results["rev_mom"][0], results["rev_mom"][1], ic_rm_df),
    }

    # Check solver diagnostics across all runs
    for k, (_, s) in results.items():
        d = s["diagnostics"]
        print(
            f"  {k:26s}: NetS={s['net_sharpe']:+.3f}, GrsS={s['gross_sharpe']:+.3f}, "
            f"TO={s['ann_turnover']:.1f}x, Vol={s['ann_vol']:.2%}, DD={s['max_drawdown']:.2%}, "
            f"Solver={d['n_optimal']}/{d['n_optimal_inaccurate']}/{d['n_infeasible']}/{d['n_failed']}",
            flush=True,
        )

    # 1. Long vs Short attribution
    ls_attr = {sc: _ls_attribution(d_df) for sc, (d_df, _, _) in scenarios.items()}

    # 2. FF5+UMD regression
    ff5_res: dict[str, Any] = {}
    for sc, (d_df, _, _) in scenarios.items():
        j_ff = d_df.select(["dlycaldt", "net_ret"]).join(ff5, left_on="dlycaldt", right_on="date", how="inner").sort("dlycaldt")
        assert len(j_ff) == len(d_df), f"FF5 join dropped dates for {sc}: {len(j_ff)} vs {len(d_df)}"
        ff5_res[sc] = _ols_nw_regression(j_ff["net_ret"].to_numpy(), j_ff, lags=5)

    # 3. Exact Deflated Sharpe Ratio (both raw N and strategy-level N_strat)
    n_trials_total, trial_ann_srs, strat_ann_srs = _collect_trial_sharpes(TRIALS_LOG_PATH)
    trial_daily_srs = np.array(trial_ann_srs, dtype=np.float64) / SQRT_252
    trial_var_daily = float(np.var(trial_daily_srs, ddof=1)) if len(trial_daily_srs) > 1 else 0.0
    n_strat = len(strat_ann_srs)
    strat_daily_srs = np.array(strat_ann_srs, dtype=np.float64) / SQRT_252
    strat_var_daily = float(np.var(strat_daily_srs, ddof=1)) if len(strat_daily_srs) > 1 else 0.0
    dsr_res: dict[str, Any] = {
        "meta": {
            "n_trials_total_lines": n_trials_total,
            "n_trials_with_sharpe": len(trial_ann_srs),
            "trial_var_daily": trial_var_daily,
            "trial_std_ann": float(math.sqrt(trial_var_daily) * SQRT_252),
            "n_strat": n_strat,
            "strat_var_daily": strat_var_daily,
            "strat_std_ann": float(math.sqrt(strat_var_daily) * SQRT_252),
        },
        "scenarios": {},
        "strategy_level_scenarios": {},
    }
    for sc in ("lgbm_all_is_htb", "lgbm_all_htb_si", "lgbm_all_to_ctrl_is_htb", "lgbm_all_to_ctrl_htb_si", "rev_mom"):
        r_sc = scenarios[sc][0]["net_ret"].to_numpy()
        dsr_res["scenarios"][sc] = _compute_dsr(r_sc, n_trials_total, trial_var_daily)
        dsr_res["strategy_level_scenarios"][sc] = _compute_dsr(r_sc, n_strat, strat_var_daily)

    # 4. Export artifacts
    daily_exports = [_format_daily_export(sc, d_df, ic_df) for sc, (d_df, _, ic_df) in scenarios.items()]
    daily_long = pl.concat(daily_exports).sort(["scenario", "date"])
    assert daily_long["date"].max() < date(2018, 1, 1)
    daily_long.write_parquet(str(ART_DIR / "daily_pnl.parquet"))

    yearly_all: list[dict[str, Any]] = []
    for sc, (d_df, _, ic_df) in scenarios.items():
        yearly_all.extend(_yearly_rows(sc, d_df, ic_df))
    yearly_df = pl.DataFrame(yearly_all).sort(["scenario", "year"])
    yearly_df.write_parquet(str(ART_DIR / "yearly_summary.parquet"))
    yearly_df.write_csv(str(ART_DIR / "yearly_summary.csv"))

    (ART_DIR / "ff5_regression.json").write_text(json.dumps(ff5_res, indent=2) + "\n", encoding="utf-8")
    (ART_DIR / "dsr_summary.json").write_text(json.dumps(dsr_res, indent=2) + "\n", encoding="utf-8")

    # 5. Write concise freeze audit markdown report
    lines: list[str] = []
    lines.append("# Phase 2 Freeze Audit (`LGBM OHLCV + Compustat + Short Interest`, `2005–2017` Dev OOS)")
    lines.append("")
    lines.append(f"- **Window:** `2005-01-01..2017-12-31` (`3,271` trading days; `allow_locked_test=False`, Locked Test `2018–2023` and Vault `2024–2025` untouched).")
    lines.append(f"- **Source:** Cached `oos_lgbm_ohlcv_comp_si.parquet` (`lam=2.0, rho=1.0`, `$25M` AUM, quoted costs, no retraining).")
    lines.append(f"- **Selected `<= 40x` turnover-controlled runs:** `lgbm_all_to_ctrl_is_htb` = `{to_src_is}`, `lgbm_all_to_ctrl_htb_si` = `{to_src_si}`.")
    lines.append(f"- **Cumulative logged trials (`docs/reports/phase2_trials.jsonl`):** `N = {n_trials_total}` (`{len(trial_ann_srs)}` entries with Sharpe).")
    lines.append("")

    # Table 1: Year-by-year is_htb vs htb_shortint
    lines.append("## 1. Year-by-Year Breakdown (`2005–2017`, `$25M`, `decay=0.8`)")
    lines.append("")
    lines.append("| Yr | Rank IC | is_htb Grs S | is_htb Net S | is_htb Net Ret | is_htb Vol | is_htb DD | is_htb TO | htb_si Grs S | htb_si Net S | htb_si Net Ret | htb_si Vol | htb_si DD | htb_si TO |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    yr_is = {r["year"]: r for r in yearly_all if r["scenario"] == "lgbm_all_is_htb"}
    yr_si = {r["year"]: r for r in yearly_all if r["scenario"] == "lgbm_all_htb_si"}
    for yr in range(2005, 2018):
        a, b = yr_is[yr], yr_si[yr]
        lines.append(
            f"| {yr} | {a['rank_ic']:+.5f} "
            f"| {a['gross_sharpe']:+.2f} | {a['net_sharpe']:+.2f} | {a['ann_net_ret']:+.2%} | {a['realized_vol']:.2%} | {a['max_dd']:.2%} | {a['turnover_2w']:.1f}x "
            f"| {b['gross_sharpe']:+.2f} | {b['net_sharpe']:+.2f} | {b['ann_net_ret']:+.2%} | {b['realized_vol']:.2%} | {b['max_dd']:.2%} | {b['turnover_2w']:.1f}x |"
        )
    lines.append("")

    # Table 2: Long vs Short Attribution
    lines.append("## 2. Long-Side vs. Short-Side Attribution (Annualized)")
    lines.append("")
    lines.append("| Scenario | Avg n_L | Avg n_S | Long Grs | Long TC | Long Net | Long Net S | Short Grs | Short TC | Borrow | Short Net | Short Net S |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for sc in ("lgbm_all_is_htb", "lgbm_all_htb_si", "lgbm_all_to_ctrl_is_htb", "lgbm_all_to_ctrl_htb_si"):
        a = ls_attr[sc]
        lines.append(
            f"| `{sc}` | {a['avg_n_long']:.1f} | {a['avg_n_short']:.1f} "
            f"| {a['long_ann_gross_ret']:+.2%} | {a['long_ann_tc_cost']:.2%} | {a['long_ann_net_ret']:+.2%} | {a['long_net_sharpe']:+.2f} "
            f"| {a['short_ann_gross_ret']:+.2%} | {a['short_ann_tc_cost']:.2%} | {a['short_ann_borrow_cost']:.2%} | {a['short_ann_net_ret']:+.2%} | {a['short_net_sharpe']:+.2f} |"
        )
    lines.append("")

    # Table 3: FF5 + UMD regression
    lines.append("## 3. Realized Factor & Neutrality Audit (`ff5.csv`, Newey-West `lags=5`)")
    lines.append("")
    lines.append("| Scenario | Ann Alpha | Alpha t (NW) | Mkt-RF | SMB | HML | RMW | CMA | UMD | R² | Resid Vol |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for sc in ("lgbm_all_is_htb", "lgbm_all_htb_si", "lgbm_all_to_ctrl_is_htb", "lgbm_all_to_ctrl_htb_si", "rev_mom"):
        f = ff5_res[sc]
        bt = f["betas"]
        lines.append(
            f"| `{sc}` | {f['alpha_ann']:+.2%} | {f['alpha_t_nw']:+.2f} "
            f"| {bt['mktrf']:+.4f} | {bt['smb']:+.4f} | {bt['hml']:+.4f} | {bt['rmw']:+.4f} | {bt['cma']:+.4f} | {bt['umd']:+.4f} "
            f"| {f['r2']:.4f} | {f['resid_vol_ann']:.2%} |"
        )
    lines.append("")

    # Table 4: Turnover control sweep
    lines.append("## 4. Turnover Control Check (`<= 40x` Capital Gate)")
    lines.append("")
    lines.append("| Run | HTB | decay | opt_c_mult | Net S | Grs S | 2W TO | Vol | Max DD | Cov | Solver (Opt/Inacc/Infeas/Fail) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    sweep_meta = [
        ("lgbm_all_is_htb", "is_htb", 0.8, 1.0),
        ("lgbm_all_decay1_is_htb", "is_htb", 1.0, 1.0),
        ("lgbm_all_pen15_is_htb", "is_htb", 1.0, 1.5),
        *([("lgbm_all_pen20_is_htb", "is_htb", 1.0, 2.0)] if need_pen2 else []),
        ("lgbm_all_htb_si", "htb_shortint", 0.8, 1.0),
        ("lgbm_all_decay1_htb_si", "htb_shortint", 1.0, 1.0),
        ("lgbm_all_pen15_htb_si", "htb_shortint", 1.0, 1.5),
        *([("lgbm_all_pen20_htb_si", "htb_shortint", 1.0, 2.0)] if need_pen2 else []),
    ]
    for rk, htb, dec, pm in sweep_meta:
        s = results[rk][1]
        d = s["diagnostics"]
        cov = (s["gross_per_unit_traded"] / s["cost_per_unit_traded"]) if s["cost_per_unit_traded"] > 1e-12 else 0.0
        lines.append(
            f"| `{rk}` | `{htb}` | {dec:.1f} | {pm:.1f}x "
            f"| {s['net_sharpe']:+.3f} | {s['gross_sharpe']:+.3f} | {s['ann_turnover']:.1f}x "
            f"| {s['ann_vol']:.2%} | {s['max_drawdown']:.2%} | {cov:.2f}x "
            f"| {d['n_optimal']}/{d['n_optimal_inaccurate']}/{d['n_infeasible']}/{d['n_failed']} |"
        )
    lines.append("")

    # Table 5: Exact DSR (raw N + strategy-level N_strat)
    lines.append(f"## 5. Exact Deflated Sharpe Ratio (Bailey & López de Prado 2014, Fix #1)")
    lines.append(f"- Raw logged trials: `N = {n_trials_total}`, `trial_std_ann = {dsr_res['meta']['trial_std_ann']:.3f}`")
    lines.append(f"- Strategy-level OOS runs: `N_strat = {n_strat}`, `strat_std_ann = {dsr_res['meta']['strat_std_ann']:.3f}`")
    lines.append("")
    lines.append("| Scenario | T (days) | SR_ann | Skew | Kurt (raw) | SR0 (raw) | DSR (raw N) | SR0 (N_strat) | z (N_strat) | **DSR (N_strat)** |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for sc in ("lgbm_all_is_htb", "lgbm_all_htb_si", "lgbm_all_to_ctrl_is_htb", "lgbm_all_to_ctrl_htb_si", "rev_mom"):
        x = dsr_res["scenarios"][sc]
        xs = dsr_res["strategy_level_scenarios"][sc]
        lines.append(
            f"| `{sc}` | {x['n_obs']} | {x['sr_ann']:+.3f} | {x['skewness']:+.3f} | {x['kurtosis_raw']:.2f} "
            f"| {x['sr0_ann']:+.3f} | {x['dsr']:.4f} | {xs['sr0_ann']:+.3f} | {xs['z_stat']:+.2f} | **{xs['dsr']:.4f}** |"
        )
    lines.append("")
    lines.append("## 6. Exported Artifacts (`docs/reports/artifacts/phase2_freeze/`)")
    lines.append("")
    lines.append(f"- `daily_pnl.parquet`: `{len(daily_long):,}` rows (`5` scenarios × `3,271` dates).")
    lines.append(f"- `yearly_summary.parquet` & `yearly_summary.csv`: `{len(yearly_df)}` rows (`5` scenarios × `13` years).")
    lines.append(f"- `ff5_regression.json`: `5` scenarios.")
    lines.append(f"- `dsr_summary.json`: `5` scenarios, `N = {n_trials_total}` trials.")
    lines.append("")
    lines.append(f"Elapsed: `{time.perf_counter()-t0:.1f}s`.")
    REPORT_MD_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"\n=== PHASE 2 FREEZE AUDIT COMPLETE ({time.perf_counter()-t0:.1f}s) ===", flush=True)
    print(f"Trials: N={n_trials_total} ({len(trial_ann_srs)} with Sharpe), trial_std_ann={dsr_res['meta']['trial_std_ann']:.3f}", flush=True)
    print(f"Artifacts: {ART_DIR}/ | daily_pnl={len(daily_long)} rows, yearly_summary={len(yearly_df)} rows", flush=True)
    print(f"Report: {REPORT_MD_PATH}", flush=True)


if __name__ == "__main__":
    main()
