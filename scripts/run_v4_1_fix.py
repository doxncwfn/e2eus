"""v4.1 Portfolio-Translation Fix Ablation (zero retraining, Vault >= 2024-01-01 strictly locked).

Fixes isolated on cached v4.0 lgbm_h20 predictions (2005-2023):
  1. Tight single-name cap w_max = 0.005 (50 bps)
  2. Risk-aversion floor lam >= 1.0 (grid = [1.0, 2.0, 4.0])
  3. Causal 5-day EMA signal smoothing (reset on >5 trading-day gap)
"""

from __future__ import annotations

import gc
import json
import math
import os
import pickle
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from scipy.stats import spearmanr

from e2eus.backtest import summarize_backtest
from e2eus.calibration import calibrate_mu_robust_causal, smooth_signal_ema_causal
from e2eus.config import DEFAULT_AUM
from e2eus.optimizer import DailyReturnMatrix, run_optimized_backtest
from e2eus.signals import TrialLogger
from e2eus.v4_labels import DEFAULT_CLEAN_AUX_PATH, DEFAULT_MAX_DT, V4_HORIZON, VAULT_START

DEV_START = date(2005, 1, 1)
DEV_END = date(2017, 12, 31)
PM_START = date(2018, 1, 1)
PM_END = date(2023, 12, 31)
EVAL_START = date(2005, 1, 1)
EVAL_END = date(2023, 12, 31)
VAL_WARM_START = date(2003, 1, 1)
VAL_WARM_END = date(2022, 12, 31)

PURGE_DAYS = V4_HORIZON + 1  # 21
LAM_GRID: tuple[float, ...] = (1.0, 2.0, 4.0)
W_MAX = 0.005
RHO = 1.0
DECAY = 1.0
OPT_C_MULT = 1.0
TARGET_VOL = 0.09
SQRT_252 = math.sqrt(252.0)

RAW_LGBM_PATH = Path("data/cache/v4_h20/raw_lgbm_h20_2003_2023.parquet")
WINNERS_LGBM_PATH = Path("data/cache/v4_h20/winners_lgbm_h20_2005_2023.json")
CAL_UNSM_PATH = Path("data/cache/v4_h20/cal_lgbm_h20_robust.parquet")
V4_0_DAILY_PATH = Path("docs/reports/artifacts/v4_h20/daily_pnl.parquet")
V4_0_AUDIT_JSON = Path("/Users/doxncwfn/.gemini/antigravity/brain/746f6cb1-5b56-43a6-8452-490037242508/scratch/v4_audit_results.json")
FF5_PATH = Path("/Users/doxncwfn/Quant/data/ff5.csv")
US_PARQUET_PATH = Path("/Users/doxncwfn/Quant/data/US.parquet")
V4_TRIALS_PATH = Path("docs/reports/v4_trials.jsonl")

CACHE_DIR = Path("data/cache/v4_1")
CAL_EMA_PATH = CACHE_DIR / "cal_lgbm_h20_ema5_robust.parquet"
ART_DIR = Path("docs/reports/artifacts/v4_1_fix")
REPORT_MD_PATH = Path("docs/reports/v4_1_translation_fix.md")

_W_CLEAN: pl.DataFrame | None = None
_W_RM: DailyReturnMatrix | None = None


def _guard_vault(df: pl.DataFrame, name: str = "df") -> pl.DataFrame:
    if len(df) == 0:
        return df
    dt_col = "date" if "date" in df.columns else "dlycaldt"
    mx = df[dt_col].max()
    if mx is not None and (mx >= VAULT_START or mx > DEFAULT_MAX_DT):
        raise ValueError(f"VAULT VIOLATION in {name}: max({dt_col})={mx}")
    if "exit_date_20" in df.columns:
        ex_mx = df.filter(pl.col("exit_date_20").is_not_null())["exit_date_20"].max()
        if ex_mx is not None and (ex_mx >= VAULT_START or ex_mx > DEFAULT_MAX_DT):
            raise ValueError(f"VAULT VIOLATION in {name}: max(exit_date_20)={ex_mx}")
    return df


def _init_bt_worker(clean_path: str) -> None:
    global _W_CLEAN, _W_RM
    warnings.filterwarnings("ignore")
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    _W_CLEAN = _guard_vault(pl.read_parquet(clean_path), "worker_clean_aux")
    _W_RM = DailyReturnMatrix(_W_CLEAN)


def _worker_val_bt(task: dict[str, Any]) -> tuple[str, float, pl.DataFrame]:
    sig_df = _guard_vault(pl.read_parquet(task["sig_path"]), task["sig_key"])
    assert _W_CLEAN is not None and _W_RM is not None
    ddf, _, _ = run_optimized_backtest(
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
        max_name_weight=W_MAX,
    )
    return task["sig_key"], float(task["lam"]), ddf


def _worker_chained_bt(task: dict[str, Any]) -> tuple[str, pl.DataFrame, dict[str, Any], list[tuple[date, dict[int, float]]]]:
    sig_df = _guard_vault(pl.read_parquet(task["sig_path"]), task["key"])
    assert _W_CLEAN is not None and _W_RM is not None
    lam_by_year = {int(k): float(v) for k, v in task["lam_by_year"].items()}
    rec_w = bool(task.get("record_weights", False))

    w_carry: dict[int, float] | None = None
    dfs: list[pl.DataFrame] = []
    w_hist: list[tuple[date, dict[int, float]]] = []
    tot_solves = tot_opt = tot_inacc = tot_infeas = tot_fail = 0
    ex_vols: list[float] = []
    max_exps: list[float] = []
    fail_recs: list[dict[str, Any]] = []

    for yr in range(2005, 2024):
        lam_y = lam_by_year[yr]
        ddf, summ, extra = run_optimized_backtest(
            df_sig=sig_df,
            df_clean_aux=_W_CLEAN,
            risk_matrix=_W_RM,
            lam=lam_y,
            rho=RHO,
            eval_start=date(yr, 1, 1),
            eval_end=date(yr, 12, 31),
            aum=DEFAULT_AUM,
            cost_mode="quoted",
            cost_mult=float(task.get("cost_mult", 1.0)),
            borrow_annual=0.005,
            spread_floor=float(task.get("spread_floor", 0.0003)),
            commission=float(task.get("commission", 0.0002)),
            htb_col="htb_shortint",
            initial_weights=w_carry,
            record_weights=(rec_w and yr >= 2018),
            linear_cost_decay=DECAY,
            opt_linear_cost_mult=OPT_C_MULT,
            horizon=V4_HORIZON,
            max_name_weight=float(task["w_max"]),
        )
        w_carry = extra["end_weights"]
        dfs.append(ddf)
        if rec_w and yr >= 2018:
            w_hist.extend(extra["weight_history"])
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
    return task["key"], full_df, full_summ, w_hist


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


def _select_lam_causal(val_by_lam: dict[float, pl.DataFrame]) -> tuple[dict[int, float], list[dict[str, Any]]]:
    lam_by_year: dict[int, float] = {}
    recs: list[dict[str, Any]] = []
    for ty in range(2005, 2024):
        vs, ve = date(ty - 2, 1, 1), date(ty - 1, 12, 31)
        stats: list[dict[str, Any]] = []
        for lam in LAM_GRID:
            sub = val_by_lam[lam].filter((pl.col("dlycaldt") >= vs) & (pl.col("dlycaldt") <= ve))
            nr = sub["net_ret"].to_numpy()
            vol = float(np.std(nr, ddof=1) * SQRT_252) if len(nr) > 2 else 0.0
            ns = _sharpe_ann(nr)
            stats.append({"lam": float(lam), "val_vol": vol, "val_net_sharpe": ns})
        in_band = [s for s in stats if 0.06 <= s["val_vol"] <= 0.12]
        pool = in_band if in_band else stats
        best = min(pool, key=lambda s: (abs(s["val_vol"] - TARGET_VOL), -s["val_net_sharpe"]))
        lam_by_year[ty] = float(best["lam"])
        recs.append({"test_year": ty, "selected_lam": float(best["lam"]), "candidates": stats})
    return lam_by_year, recs


def _ols_nw(y: np.ndarray, ff_df: pl.DataFrame, lags: int = 20) -> dict[str, Any]:
    cols = ["mktrf", "smb", "hml", "rmw", "cma", "umd"]
    x_raw = np.column_stack([ff_df[c].to_numpy().astype(np.float64) for c in cols])
    n = len(y)
    k = len(cols) + 1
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


def _slice_stats(daily_df: pl.DataFrame, start: date, end: date) -> dict[str, Any]:
    sub = daily_df.filter((pl.col("dlycaldt") >= start) & (pl.col("dlycaldt") <= end))
    s = summarize_backtest(sub)
    s["cost_coverage"] = (
        float(s["gross_per_unit_traded"] / s["cost_per_unit_traded"])
        if s.get("cost_per_unit_traded", 0.0) > 1e-12
        else 0.0
    )
    return s


def _ff48_names() -> dict[int, str]:
    path = Path("data/Siccodes48.txt")
    names: dict[int, str] = {48: "Other"}
    if not path.exists():
        return names
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip()
        if not s:
            continue
        parts = s.split(maxsplit=2)
        if len(parts) >= 2 and parts[0].isdigit() and not parts[0].startswith("0") and int(parts[0]) <= 48 and "-" not in parts[1]:
            names[int(parts[0])] = parts[1]
    return names


def _analyze_weights_and_signal(
    label: str,
    sig_df: pl.DataFrame,
    weight_hist: list[tuple[date, dict[int, float]]],
    clean_1823: pl.DataFrame,
) -> dict[str, Any]:
    sub_sig = sig_df.filter((pl.col("dlycaldt") >= PM_START) & (pl.col("dlycaldt") <= PM_END) & pl.col("can_open")).sort(["dlycaldt", "permno"])
    rres_by_dt: dict[date, dict[int, float]] = {}
    z_by_dt: dict[date, dict[int, float]] = {}
    ff48_last: dict[int, int] = {}
    for d, g in sub_sig.group_by("dlycaldt", maintain_order=False):
        dt = d[0]
        p = g["permno"].to_numpy()
        z = g["z_std"].to_numpy()
        r = g["r_res_20"].to_numpy()
        ff = g["ff48"].fill_null(48).to_numpy()
        rres_by_dt[dt] = {int(p[i]): float(r[i]) for i in range(len(p)) if r[i] is not None and np.isfinite(r[i])}
        z_by_dt[dt] = {int(p[i]): float(z[i]) for i in range(len(p)) if z[i] is not None and np.isfinite(z[i])}
        for i in range(len(p)):
            ff48_last[int(p[i])] = int(ff[i])

    ret_by_dt: dict[date, dict[int, float]] = {}
    for d, g in clean_1823.group_by("dlycaldt", maintain_order=False):
        dt = d[0]
        p = g["permno"].to_numpy()
        rv = g["dlyret_clean"].to_numpy()
        ret_by_dt[dt] = {int(p[i]): float(rv[i]) for i in range(len(p)) if rv[i] is not None and np.isfinite(rv[i])}

    all_d = [dt for dt, _ in weight_hist]
    pnos = sorted({p for _, wm in weight_hist for p in wm.keys()})
    p_to_j = {p: j for j, p in enumerate(pnos)}
    n_t, n_p = len(all_d), len(pnos)
    w_mat = np.zeros((n_t, n_p), dtype=np.float64)
    r_mat = np.zeros((n_t, n_p), dtype=np.float64)
    for ti, (dt, wm) in enumerate(weight_hist):
        for p, wv in wm.items():
            w_mat[ti, p_to_j[p]] = wv
        rmap = ret_by_dt.get(dt, {})
        for p, j in p_to_j.items():
            rv = rmap.get(p)
            if rv is not None:
                r_mat[ti, j] = rv

    max_abs_w = float(np.max(np.abs(w_mat))) if w_mat.size > 0 else 0.0
    log_1pr = np.log1p(np.clip(r_mat, -0.99, 10.0))
    csum_log = np.vstack([np.zeros((1, n_p)), np.cumsum(log_1pr, axis=0)])

    def _fwd(h: int) -> np.ndarray:
        out = np.full((n_t, n_p), np.nan, dtype=np.float64)
        if n_t > h:
            out[: n_t - h] = np.expm1(csum_log[h + 1 :] - csum_log[1 : n_t - h + 1])
        return out

    fwd_1, fwd_5, fwd_20 = _fwd(1), _fwd(5), _fwd(20)
    dw_mat = np.zeros_like(w_mat)
    dw_mat[1:] = w_mat[1:] - w_mat[:-1]

    all_sig_d = sorted(z_by_dt.keys())
    yearly: dict[int, dict[str, Any]] = {}
    ff_names = _ff48_names()
    detractors: dict[int, dict[str, Any]] = {}

    for yr in range(2018, 2024):
        yr_t = [i for i, dt in enumerate(all_d) if dt.year == yr]
        sp_ics, pe_ics, w_ics = [], [], []
        for ti in yr_t:
            dt = all_d[ti]
            rmap = rres_by_dt.get(dt, {})
            zmap = z_by_dt.get(dt, {})
            common = [p for p in zmap if p in rmap]
            if len(common) >= 50:
                zv = np.array([zmap[p] for p in common], dtype=np.float64)
                rv = np.array([rmap[p] for p in common], dtype=np.float64)
                if np.std(zv) > 1e-12 and np.std(rv) > 1e-12:
                    sp_ics.append(float(spearmanr(zv, rv).statistic))
                    pe_ics.append(float(np.corrcoef(zv, rv)[0, 1]))
            wm = weight_hist[ti][1]
            cw = [p for p in wm if p in rmap]
            if len(cw) >= 30:
                wv = np.array([wm[p] for p in cw], dtype=np.float64)
                rvw = np.array([rmap[p] for p in cw], dtype=np.float64)
                if np.std(wv) > 1e-12 and np.std(rvw) > 1e-12:
                    w_ics.append(float(np.corrcoef(wv, rvw)[0, 1]))

        dz1_l, dz20_l, sig_ch_l = [], [], []
        for i, dt in enumerate(all_sig_d):
            if dt.year != yr or i < 20:
                continue
            c = set(z_by_dt[dt].keys()) & set(z_by_dt[all_sig_d[i - 20]].keys())
            for k in range(1, 20):
                c &= set(z_by_dt[all_sig_d[i - k]].keys())
            if len(c) < 100:
                continue
            cl = list(c)
            path = np.zeros(len(cl), dtype=np.float64)
            for k in range(20):
                za = np.array([z_by_dt[all_sig_d[i - k]][p] for p in cl])
                zb = np.array([z_by_dt[all_sig_d[i - k - 1]][p] for p in cl])
                path += np.abs(za - zb)
                if k == 0:
                    dz1_l.append(float(np.mean(np.abs(za - zb))))
            net = np.abs(np.array([z_by_dt[dt][p] for p in cl]) - np.array([z_by_dt[all_sig_d[i - 20]][p] for p in cl]))
            dz20_l.append(float(np.mean(net)))
            v = path > 1e-12
            sig_ch_l.append(float(1.0 - np.sum(net[v]) / np.sum(path[v])))

        w_ch_l = []
        for ti in yr_t:
            if ti < 20:
                continue
            pw = float(np.sum(np.abs(dw_mat[ti - 19 : ti + 1])))
            nw = float(np.sum(np.abs(w_mat[ti] - w_mat[ti - 20])))
            if pw > 1e-12:
                w_ch_l.append(1.0 - nw / pw)

        te: dict[str, float] = {}
        for h_lbl, fm in (("1d", fwd_1), ("5d", fwd_5), ("20d", fwd_20)):
            num = den = 0.0
            for ti in yr_t:
                ok = np.isfinite(fm[ti]) & (np.abs(dw_mat[ti]) > 1e-9)
                if np.any(ok):
                    num += float(np.dot(dw_mat[ti, ok], fm[ti, ok]))
                    den += float(np.sum(np.abs(dw_mat[ti, ok])))
            te[f"entry_bps_{h_lbl}"] = (num / den * 1e4) if den > 1e-12 else 0.0

        yearly[yr] = {
            "spearman_ic": float(np.mean(sp_ics)),
            "pearson_ic": float(np.mean(pe_ics)),
            "w_ic_rres20": float(np.mean(w_ics)) if w_ics else 0.0,
            "mean_abs_dz_1d": float(np.mean(dz1_l)) if dz1_l else 0.0,
            "mean_abs_dz_20d": float(np.mean(dz20_l)) if dz20_l else 0.0,
            "signal_churn_20d": float(np.mean(sig_ch_l)) if sig_ch_l else 0.0,
            "weight_churn_20d": float(np.mean(w_ch_l)) if w_ch_l else 0.0,
            **te,
        }

        if yr in (2019, 2023):
            contrib = np.zeros(n_p, dtype=np.float64)
            bus_long = bus_short = 0.0
            for ti in yr_t:
                if ti + 1 >= n_t:
                    continue
                c_row = w_mat[ti] * r_mat[ti + 1]
                contrib += c_row
                for j in np.flatnonzero(np.abs(w_mat[ti]) > 1e-9):
                    if ff48_last.get(pnos[j], 48) == 34:
                        if w_mat[ti, j] > 0:
                            bus_long += float(c_row[j])
                        else:
                            bus_short += float(c_row[j])
            worst_j = np.argsort(contrib)[:10]
            top10_sum_bps = float(np.sum(contrib[worst_j]) * 1e4)
            detractors[yr] = {
                "top10_sum_bps": top10_sum_bps,
                "top10_permnos": [int(pnos[j]) for j in worst_j],
                "top10_bps": [round(float(contrib[j] * 1e4), 1) for j in worst_j],
                "bussv_long_bps": bus_long * 1e4,
                "bussv_short_bps": bus_short * 1e4,
                "bussv_net_bps": (bus_long + bus_short) * 1e4,
            }

    return {"label": label, "max_abs_w": max_abs_w, "yearly": yearly, "detractors": detractors}


def main() -> None:
    t0 = time.perf_counter()
    warnings.filterwarnings("ignore")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    ART_DIR.mkdir(parents=True, exist_ok=True)
    logger = TrialLogger(V4_TRIALS_PATH, resume=True)
    print(f"=== v4.1 TRANSLATION FIX ABLATION | trials_before={logger.count} | Vault >= {VAULT_START} LOCKED ===", flush=True)

    # Step 1: Build or load causal 5d EMA + robust-calibrated cached signal (zero retraining)
    if CAL_EMA_PATH.exists():
        cal_ema = _guard_vault(pl.read_parquet(str(CAL_EMA_PATH)), "cal_ema")
        print(f"Loaded cached EMA5 calibrated signal: {CAL_EMA_PATH}", flush=True)
    else:
        raw_df = _guard_vault(pl.read_parquet(str(RAW_LGBM_PATH)), "raw_lgbm")
        winners = json.loads(WINNERS_LGBM_PATH.read_text(encoding="utf-8"))
        t_ema = time.perf_counter()
        sm_df = smooth_signal_ema_causal(
            raw_df, z_col="z_std", out_col="__z_ema5__", mask_col="can_open", span=5, max_gap_days=5, clip=3.5
        ).drop("z_std").rename({"__z_ema5__": "z_std"})
        y_vol_yrs = sorted({int(w["test_year"]) for w in winners if w["target"] == "y_vol_20"})
        if winners and winners[0]["target"] == "y_vol_20":
            y_vol_yrs.extend([2003, 2004])
        cal_r = calibrate_mu_robust_causal(
            sm_df, target_type="y_rank", z_col="z_std", r_res_col="r_res_20",
            sigma_col="sigma_res_20", exit_date_col="exit_date_20",
            window=252, prior_window=756, purge_days=PURGE_DAYS, shrink=0.5, clip_z=None,
        )
        cal_v = calibrate_mu_robust_causal(
            sm_df, target_type="y_vol", z_col="z_std", r_res_col="r_res_20",
            sigma_col="sigma_res_20", exit_date_col="exit_date_20",
            window=252, prior_window=756, purge_days=PURGE_DAYS, shrink=0.5, clip_z=None,
        )
        cal_ema = _guard_vault(
            pl.concat([
                cal_r.filter(~pl.col("dlycaldt").dt.year().is_in(y_vol_yrs)),
                cal_v.filter(pl.col("dlycaldt").dt.year().is_in(y_vol_yrs)),
            ]).sort(["dlycaldt", "permno"]),
            "cal_ema",
        )
        cal_ema.write_parquet(str(CAL_EMA_PATH))
        print(f"Built & cached EMA5 calibrated signal in {time.perf_counter()-t_ema:.1f}s -> {CAL_EMA_PATH}", flush=True)
        del raw_df, sm_df, cal_r, cal_v
        gc.collect()

    # Step 2: Reuse logged Val lambda selections if present, else run 6 Val backtests on [1.0, 2.0, 4.0]
    existing_recs = [json.loads(line) for line in V4_TRIALS_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    recs_unsm_ex = [r for r in existing_recs if r.get("stage") == "v4_1_val_lambda_unsm_cap50"]
    recs_ema_ex = [r for r in existing_recs if r.get("stage") == "v4_1_val_lambda_ema5_cap50"]
    if len(recs_unsm_ex) == 19 and len(recs_ema_ex) == 19:
        lam_unsm = {int(r["test_year"]): float(r["selected_lam"]) for r in recs_unsm_ex}
        lam_ema = {int(r["test_year"]): float(r["selected_lam"]) for r in recs_ema_ex}
        print("Reused cached Val lambda selections from docs/reports/v4_trials.jsonl", flush=True)
    else:
        val_tasks = [
            {"sig_key": "unsm", "sig_path": str(CAL_UNSM_PATH), "lam": lam} for lam in LAM_GRID
        ] + [
            {"sig_key": "ema5", "sig_path": str(CAL_EMA_PATH), "lam": lam} for lam in LAM_GRID
        ]
        print(f"\n=== Running {len(val_tasks)} Val Lambda Tuning Backtests (2003-2022, w_max=0.005, lam in {LAM_GRID}, 6 workers) ===", flush=True)
        tv = time.perf_counter()
        val_res: dict[str, dict[float, pl.DataFrame]] = {"unsm": {}, "ema5": {}}
        with ProcessPoolExecutor(max_workers=6, initializer=_init_bt_worker, initargs=(str(DEFAULT_CLEAN_AUX_PATH),)) as pool:
            for sk, lam, ddf in pool.map(_worker_val_bt, val_tasks):
                val_res[sk][lam] = ddf
        print(f"Val lambda tuning done in {time.perf_counter()-tv:.1f}s", flush=True)

        lam_unsm, recs_unsm = _select_lam_causal(val_res["unsm"])
        lam_ema, recs_ema = _select_lam_causal(val_res["ema5"])
        for sk, recs in (("unsm_cap50", recs_unsm), ("ema5_cap50", recs_ema)):
            for r in recs:
                logger.log({"stage": f"v4_1_val_lambda_{sk}", **r})
        del val_res
        gc.collect()
    print(f"lam_unsm (2005-2023): {lam_unsm}", flush=True)
    print(f"lam_ema  (2005-2023): {lam_ema}", flush=True)

    # Step 3: 4 Chained 2005-2023 Clarabel Backtests (parallel 4 workers, cached immediately)
    bt_tasks = [
        {"key": "v4_1_cap_lam", "sig_path": str(CAL_UNSM_PATH), "lam_by_year": lam_unsm, "w_max": W_MAX, "spread_floor": 0.0003, "commission": 0.0002, "cost_mult": 1.0, "record_weights": True},
        {"key": "v4_1_full", "sig_path": str(CAL_EMA_PATH), "lam_by_year": lam_ema, "w_max": W_MAX, "spread_floor": 0.0003, "commission": 0.0002, "cost_mult": 1.0, "record_weights": True},
        {"key": "v4_1_full_raw_qhs", "sig_path": str(CAL_EMA_PATH), "lam_by_year": lam_ema, "w_max": W_MAX, "spread_floor": 0.0, "commission": 0.00015, "cost_mult": 1.0, "record_weights": False},
        {"key": "v4_1_full_2x", "sig_path": str(CAL_EMA_PATH), "lam_by_year": lam_ema, "w_max": W_MAX, "spread_floor": 0.0003, "commission": 0.0002, "cost_mult": 2.0, "record_weights": False},
    ]
    bt_out: dict[str, tuple[pl.DataFrame, dict[str, Any]]] = {}
    wh_out: dict[str, list[tuple[date, dict[int, float]]]] = {}
    pending_tasks = []
    for t in bt_tasks:
        k = t["key"]
        bp = CACHE_DIR / f"bt_{k}.parquet"
        sp = CACHE_DIR / f"summ_{k}.json"
        wp = CACHE_DIR / f"wh_{k}.pkl"
        if bp.exists() and sp.exists() and ((not t["record_weights"]) or wp.exists()):
            bt_out[k] = (_guard_vault(pl.read_parquet(str(bp)), k), json.loads(sp.read_text(encoding="utf-8")))
            if t["record_weights"]:
                with wp.open("rb") as fh:
                    wh_out[k] = pickle.load(fh)
        else:
            pending_tasks.append(t)

    if pending_tasks:
        print(f"\n=== Running {len(pending_tasks)} Chained 2005-2023 Clarabel Backtests ({len(pending_tasks)} workers) ===", flush=True)
        tb = time.perf_counter()
        with ProcessPoolExecutor(max_workers=len(pending_tasks), initializer=_init_bt_worker, initargs=(str(DEFAULT_CLEAN_AUX_PATH),)) as pool:
            for k, ddf, summ, wh in pool.map(_worker_chained_bt, pending_tasks):
                bt_out[k] = (ddf, summ)
                wh_out[k] = wh
                ddf.write_parquet(str(CACHE_DIR / f"bt_{k}.parquet"))
                (CACHE_DIR / f"summ_{k}.json").write_text(json.dumps(summ, indent=2) + "\n", encoding="utf-8")
                if wh:
                    with (CACHE_DIR / f"wh_{k}.pkl").open("wb") as fh:
                        pickle.dump(wh, fh)
        print(f"Chained backtests done & cached in {time.perf_counter()-tb:.1f}s", flush=True)

    # Load v4_0_ref from disk (no rerun)
    v40_df = _guard_vault(
        pl.read_parquet(str(V4_0_DAILY_PATH)).filter(pl.col("scenario") == "lgbm_h20_primary").sort("date"),
        "v4_0_ref",
    ).with_columns(
        pl.col("date").alias("dlycaldt"),
        (pl.col("turnover_2w") / 252.0).alias("turnover"),
        pl.col("gross_lev").alias("gross_leverage"),
        pl.col("net_lev").alias("net_leverage"),
        pl.lit(0, dtype=pl.Int32).alias("n_unfilled"),
    )
    bt_out["v4_0_ref"] = (
        v40_df,
        {"diagnostics": {"n_solves": 4781, "n_optimal": 4781, "n_optimal_inaccurate": 0, "n_infeasible": 0, "n_failed": 0}},
    )

    # FF5 + UMD (NW lags=20, strictly <= 2023-12-31)
    ff5 = (
        pl.read_csv(str(FF5_PATH))
        .with_columns(pl.col("date").str.to_date("%Y-%m-%d"))
        .filter((pl.col("date") >= EVAL_START) & (pl.col("date") <= DEFAULT_MAX_DT))
        .sort("date")
    )
    assert ff5["date"].max() <= DEFAULT_MAX_DT

    order_keys = ["v4_0_ref", "v4_1_cap_lam", "v4_1_full", "v4_1_full_raw_qhs", "v4_1_full_2x"]
    win_defs = (
        ("dev_2005_2017", DEV_START, DEV_END, "*Dev*"),
        ("pm_2018_2023", PM_START, PM_END, "*Contaminated Dev*"),
        ("full_2005_2023", EVAL_START, EVAL_END, "*Full (Dev+Contam)*"),
    )
    ff5_res: dict[str, dict[str, Any]] = {}
    win_stats: dict[str, dict[str, Any]] = {}
    for k in order_keys:
        ddf, summ = bt_out[k]
        ff5_res[k] = {}
        win_stats[k] = {"solver_diagnostics": summ["diagnostics"]}
        for wn, ws, we, _ in win_defs:
            win_stats[k][wn] = _slice_stats(ddf, ws, we)
            jf = (
                ddf.filter((pl.col("dlycaldt") >= ws) & (pl.col("dlycaldt") <= we))
                .select([pl.col("dlycaldt").alias("date"), "net_ret"])
                .join(ff5, on="date", how="inner")
                .sort("date")
            )
            ff5_res[k][wn] = _ols_nw(jf["net_ret"].to_numpy(), jf, lags=20)
        if k != "v4_0_ref":
            logger.log({
                "stage": "v4_1_translation_fix",
                "scenario": k,
                "w_max": W_MAX,
                "lam_min": 1.0,
                "ema_span": 5 if "full" in k else 0,
                "net_sharpe": win_stats[k]["full_2005_2023"]["net_sharpe"],
                "dev_net_sharpe": win_stats[k]["dev_2005_2017"]["net_sharpe"],
                "pm_net_sharpe": win_stats[k]["pm_2018_2023"]["net_sharpe"],
                "ann_turnover": win_stats[k]["full_2005_2023"]["ann_turnover"],
                "max_drawdown": win_stats[k]["full_2005_2023"]["max_drawdown"],
                "n_infeasible": summ["diagnostics"]["n_infeasible"],
                "n_failed": summ["diagnostics"]["n_failed"],
            })

    # Translation & detractor diagnostics on 2018-2023
    print("\n=== Computing Translation & Detractor Diagnostics (2018-2023) ===", flush=True)
    clean_1823 = _guard_vault(
        pl.read_parquet(str(DEFAULT_CLEAN_AUX_PATH)).filter((pl.col("dlycaldt") >= PM_START) & (pl.col("dlycaldt") <= DEFAULT_MAX_DT)),
        "clean_1823",
    )
    cal_unsm = _guard_vault(pl.read_parquet(str(CAL_UNSM_PATH)), "cal_unsm")
    diag_cap = _analyze_weights_and_signal("v4_1_cap_lam", cal_unsm, wh_out["v4_1_cap_lam"], clean_1823)
    diag_full = _analyze_weights_and_signal("v4_1_full", cal_ema, wh_out["v4_1_full"], clean_1823)

    # Load v4_0_ref audit numbers
    v40_audit = json.loads(V4_0_AUDIT_JSON.read_text(encoding="utf-8"))
    v40_y_map = {int(r["year"]): r for r in v40_audit["yearly_table"]}
    v40_ch_map = {int(k): v for k, v in v40_audit["churn_stats"].items()}
    v40_det_2019 = {
        "top10_sum_bps": sum(r["gross_pnl_bps"] for r in v40_audit["stock_attr"]["2019"]),
        "bussv_short_bps": next(x["short_bps"] for x in v40_audit["ind_attr"]["2019"]["worst5"] if x["ff48"] == 34),
        "bussv_net_bps": next(x["gross_pnl_bps"] for x in v40_audit["ind_attr"]["2019"]["worst5"] if x["ff48"] == 34),
    }
    v40_det_2023 = {
        "top10_sum_bps": sum(r["gross_pnl_bps"] for r in v40_audit["stock_attr"]["2023"]),
        "bussv_short_bps": next(x["short_bps"] for x in v40_audit["ind_attr"]["2023"]["worst5"] if x["ff48"] == 34),
        "bussv_net_bps": next(x["gross_pnl_bps"] for x in v40_audit["ind_attr"]["2023"]["worst5"] if x["ff48"] == 34),
    }

    trans_comp = {
        "v4_0_ref": {"yearly": v40_y_map, "churn": v40_ch_map, "detractors": {2019: v40_det_2019, 2023: v40_det_2023}},
        "v4_1_cap_lam": diag_cap,
        "v4_1_full": diag_full,
        "lam_unsm": lam_unsm,
        "lam_ema": lam_ema,
    }

    # Export artifacts
    def _fmt_export(k: str, ddf: pl.DataFrame) -> pl.DataFrame:
        d = ddf.sort("dlycaldt")
        gr = d["gross_ret"].to_numpy()
        nr = d["net_ret"].to_numpy()
        cg = np.cumprod(1.0 + gr)
        cn = np.cumprod(1.0 + nr)
        pk = np.maximum.accumulate(cn)
        dd = cn / np.where(pk > 0.0, pk, 1.0) - 1.0
        return d.with_columns(
            pl.lit(k).alias("scenario"),
            pl.when(pl.col("dlycaldt") <= DEV_END)
            .then(pl.lit("Dev (2005-2017)"))
            .otherwise(pl.lit("Contaminated Dev / Post-Mortem (2018-2023)"))
            .alias("window_label"),
            pl.Series("cum_gross", cg, dtype=pl.Float64),
            pl.Series("cum_net", cn, dtype=pl.Float64),
            pl.Series("drawdown", dd, dtype=pl.Float64),
            (pl.col("turnover") * 252.0).alias("turnover_2w"),
            (pl.col("net_ret").rolling_std(window_size=20) * SQRT_252).alias("rolling_vol_20d"),
        ).select([
            pl.col("dlycaldt").alias("date"),
            "scenario", "window_label",
            "gross_ret", "net_ret", "long_gross_ret", "short_gross_ret",
            "tc_cost", "borrow_cost", "cum_gross", "cum_net", "drawdown",
            "turnover_2w",
            pl.col("gross_leverage").alias("gross_lev"),
            pl.col("net_leverage").alias("net_lev"),
            "rolling_vol_20d",
        ])

    daily_long = pl.concat([_fmt_export(k, bt_out[k][0]) for k in order_keys]).sort(["scenario", "date"])
    assert daily_long["date"].max() <= DEFAULT_MAX_DT
    daily_long.write_parquet(str(ART_DIR / "daily_pnl.parquet"))

    yearly_rows: list[dict[str, Any]] = []
    for k in order_keys:
        ddf = bt_out[k][0].sort("dlycaldt")
        for yr in range(2005, 2024):
            sub = ddf.filter(pl.col("dlycaldt").dt.year() == yr)
            gr = sub["gross_ret"].to_numpy()
            nr = sub["net_ret"].to_numpy()
            syr = summarize_backtest(sub)
            cov = float(syr["gross_per_unit_traded"] / syr["cost_per_unit_traded"]) if syr.get("cost_per_unit_traded", 0.0) > 1e-12 else 0.0
            yearly_rows.append({
                "scenario": k,
                "year": yr,
                "window_label": "Dev" if yr <= 2017 else "Contaminated Dev / Post-Mortem",
                "gross_sharpe": _sharpe_ann(gr),
                "net_sharpe": _sharpe_ann(nr),
                "ann_net_ret": float(np.prod(1.0 + nr) - 1.0),
                "ann_gross_ret": float(np.prod(1.0 + gr) - 1.0),
                "realized_vol": float(np.std(nr, ddof=1) * SQRT_252),
                "max_dd": _max_dd(nr),
                "turnover_2w": float(sub["turnover"].mean() * 252.0),
                "cost_coverage": cov,
            })
    pl.DataFrame(yearly_rows).sort(["scenario", "year"]).write_csv(str(ART_DIR / "yearly_summary.csv"))
    (ART_DIR / "ff5_regression.json").write_text(json.dumps(ff5_res, indent=2) + "\n", encoding="utf-8")
    (ART_DIR / "translation_comparison.json").write_text(json.dumps(trans_comp, indent=2) + "\n", encoding="utf-8")

    # Write markdown report
    lines = [
        "# v4.1 Portfolio-Translation Fix Report (Pre-Path-B Engine Freeze)",
        "",
        "> **VAULT STATUS:** `2024–2025` Vault **STRICTLY LOCKED** (`max_dt <= 2023-12-31`).",
        "> **CONTAMINATION DISCLOSURE:** `2005–2017` = *Dev*; `2018–2023` = *Contaminated Dev / Post-Mortem Window (NOT untouched OOS)*. Zero model retraining — reused cached `v4.0` `lgbm_h20` predictions.",
        f"> **v4.1 Engine Config:** `w_max = 0.005` (50 bps), `lam >= 1.0` (`[1.0, 2.0, 4.0]`), causal `5d` EMA (`max_gap_days=5`), `Robust Rank-IC × MAD`, `htb_shortint`, `opt_c = 1.0x`, `decay = 1.0`.",
        f"> **Max observed `|w_i*|` (`2018–2023`):** `v4_1_cap_lam = {diag_cap['max_abs_w']:.6f}`, `v4_1_full = {diag_full['max_abs_w']:.6f}` (cap `0.005`).",
        "",
        "## 1. Ablation Ladder Table (`$25M`, `H = 20`, `htb_shortint`, `opt_c = 1.0x`, `decay = 1.0`)",
        "",
        "| Scenario | Period | Label | Net S | Grs S | 2W TO | Vol | Max DD | Cov | FF5 α (NW t) | R² | Solver (Opt/Inacc/Infeas/Fail) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|---|",
    ]
    for k in order_keys:
        sd = win_stats[k]["solver_diagnostics"]
        sstr = f"{sd['n_optimal']}/{sd['n_optimal_inaccurate']}/{sd['n_infeasible']}/{sd['n_failed']}"
        for wn, ws, we, wl in win_defs:
            st = win_stats[k][wn]
            ff = ff5_res[k][wn]
            wp = f"{ws.year}–{we.year}"
            lines.append(
                f"| `{k}` | {wp} | {wl} | {st['net_sharpe']:+.3f} | {st['gross_sharpe']:+.3f} | {st['ann_turnover']:.1f}x "
                f"| {st['ann_vol']:.2%} | {st['max_drawdown']:.2%} | {st['cost_coverage']:.2f}x "
                f"| {ff['alpha_ann']:+.2%} ({ff['alpha_t_nw']:+.2f}) | {ff['r2']:.4f} | {sstr} |"
            )

    lines.extend([
        "",
        "## 2. Signal & Translation Diagnostics (`2018–2023` *Contaminated Dev*: `v4_0_ref` vs `v4_1_full`)",
        "",
        "| Yr | SpIC (0→1) | PeIC (0→1) | `w*` IC (0→1) | `|Δz_1d|/|Δz_20d|` (0→1) | 20d W Churn (0→1) | Entry 1d bps (0→1) | Entry 5d bps (0→1) | Entry 20d bps (0→1) |",
        "|---:|---|---|---|---|---|---|---|---|",
    ])
    for yr in range(2018, 2024):
        y0, c0 = v40_y_map[yr], v40_ch_map[yr]
        y1 = diag_full["yearly"][yr]
        lines.append(
            f"| {yr} | {y0['spearman_ic']:+.4f}→{y1['spearman_ic']:+.4f} "
            f"| {y0['pearson_ic']:+.4f}→{y1['pearson_ic']:+.4f} "
            f"| {y0['w_ic_rres20']:+.4f}→{y1['w_ic_rres20']:+.4f} "
            f"| {c0['mean_abs_dz_1d']:.3f}/{c0['mean_abs_dz_20d']:.3f}→{y1['mean_abs_dz_1d']:.3f}/{y1['mean_abs_dz_20d']:.3f} "
            f"| {c0['weight_churn_20d']:.1%}→{y1['weight_churn_20d']:.1%} "
            f"| {c0['bps_1d']:+.2f}→{y1['entry_bps_1d']:+.2f} "
            f"| {c0['bps_5d']:+.2f}→{y1['entry_bps_5d']:+.2f} "
            f"| {c0['bps_20d']:+.2f}→{y1['entry_bps_20d']:+.2f} |"
        )

    lines.extend([
        "",
        "## 3. `2019` & `2023` Detractor Proof (Top-10 Single-Stock Sum & `FF48=34 BusSv` Short Leg, bps)",
        "",
        "| Yr | Metric | `v4_0_ref` | `v4_1_cap_lam` | `v4_1_full` |",
        "|---:|---|---:|---:|---:|",
        f"| 2019 | Top-10 Detractors Sum | {v40_det_2019['top10_sum_bps']:+.1f} | {diag_cap['detractors'][2019]['top10_sum_bps']:+.1f} | {diag_full['detractors'][2019]['top10_sum_bps']:+.1f} |",
        f"| 2019 | `BusSv (34)` Short Leg | {v40_det_2019['bussv_short_bps']:+.1f} | {diag_cap['detractors'][2019]['bussv_short_bps']:+.1f} | {diag_full['detractors'][2019]['bussv_short_bps']:+.1f} |",
        f"| 2023 | Top-10 Detractors Sum | {v40_det_2023['top10_sum_bps']:+.1f} | {diag_cap['detractors'][2023]['top10_sum_bps']:+.1f} | {diag_full['detractors'][2023]['top10_sum_bps']:+.1f} |",
        f"| 2023 | `BusSv (34)` Short Leg | {v40_det_2023['bussv_short_bps']:+.1f} | {diag_cap['detractors'][2023]['bussv_short_bps']:+.1f} | {diag_full['detractors'][2023]['bussv_short_bps']:+.1f} |",
        "",
        f"## 4. Selected `lambda` (`[1.0, 2.0, 4.0]`)",
        f"- `lam_unsm` (`v4_1_cap_lam`): `{lam_unsm}`",
        f"- `lam_ema` (`v4_1_full`): `{lam_ema}`",
        "",
        f"Artifacts: `{ART_DIR}/`. Elapsed: `{time.perf_counter()-t0:.1f}s`.",
    ])
    REPORT_MD_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"\n=== v4.1 COMPLETE in {time.perf_counter()-t0:.1f}s ===", flush=True)
    print(f"Report: {REPORT_MD_PATH}", flush=True)


if __name__ == "__main__":
    main()
