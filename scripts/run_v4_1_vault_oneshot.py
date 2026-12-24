"""ONE-SHOT 2024-2025 Vault Check on Frozen v4.1 (zero tuning, zero retries).

Exact frozen v4.1 config:
  - LightGBM (H = 20), 47 features (ohlcv_comp_si, has_shortint excluded), FROZEN_LGBM_GRID (8 cfgs/fold)
  - 10y Train / 2y Val / 1y Test (2024, 2025), 21-day strict purge + exit_date_20 < split_start
  - Causal 5d EMA (span=5, max_gap_days=5, clip=3.5) + Robust Rank-IC x MAD (purge=21, 252d->756d, shrink=0.5)
  - Clarabel: horizon=20, w_max=0.005, lam=1.0, rho=1.0, htb_shortint, opt_c=1.0x, decay=1.0, $25M AUM
  - Warm-started from cached 2023-12-29 v4_1_full book (wh_v4_1_full.pkl)
  - 3 pre-registered runs ONLY: v4_1_vault_primary, v4_1_vault_raw_qhs, v4_1_vault_2x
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
from e2eus.calibration import (
    calibrate_mu_robust_causal,
    smooth_signal_ema_causal,
    standardize_z_clipped_daily,
)
from e2eus.config import DEFAULT_AUM, DEFAULT_DATA_PATH, DEFAULT_FF48_PATH
from e2eus.gates import newey_west_t_stat
from e2eus.ingestion import load_and_clean_ciz
from e2eus.labels import residualize_and_build_targets
from e2eus.optimizer import DailyReturnMatrix, run_optimized_backtest
from e2eus.pipeline import run_phase1_5_features_and_exposures
from e2eus.signals import (
    FEATURE_SETS,
    TrialLogger,
    compute_daily_rank_ic,
    fit_and_predict_model,
    get_feature_matrix,
)
from e2eus.v4_labels import compute_v4_forward_returns

VAULT_START = date(2024, 1, 1)
VAULT_END = date(2025, 12, 31)
INGEST_START = date(2011, 1, 1)
HORIZON = 20
PURGE_DAYS = HORIZON + 1  # 21
TARGETS = ("y_rank_20", "y_vol_20")
FROZEN_COLS = FEATURE_SETS["ohlcv_comp_si"]
assert "has_shortint" not in FROZEN_COLS

FROZEN_LGBM_GRID: tuple[dict[str, Any], ...] = (
    {"max_depth": 5, "learning_rate": 0.05, "min_child_samples": 200},
    {"max_depth": 5, "learning_rate": 0.05, "min_child_samples": 500},
    {"max_depth": 5, "learning_rate": 0.03, "min_child_samples": 200},
    {"max_depth": 3, "learning_rate": 0.05, "min_child_samples": 200},
)

CACHE_DIR = Path("data/cache/v4_1_vault")
PANEL_CACHE = CACHE_DIR / "panel_2011_2025.parquet"
CLEAN_CACHE = CACHE_DIR / "clean_aux_2011_2025.parquet"
RAW_WARM_2021_2023 = Path("data/cache/v4_h20/raw_lgbm_h20_2003_2023.parquet")
WH_2023_PATH = Path("data/cache/v4_1/wh_v4_1_full.pkl")
FF5_PATH = Path("/Users/doxncwfn/Quant/data/ff5.csv")
V4_TRIALS_PATH = Path("docs/reports/v4_trials.jsonl")
ART_DIR = Path("docs/reports/artifacts/v4_1_vault")
OUT_JSON = CACHE_DIR / "vault_results.json"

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


def _init_bt_worker(clean_path: str) -> None:
    global _W_CLEAN, _W_RM
    warnings.filterwarnings("ignore")
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    _W_CLEAN = pl.read_parquet(clean_path)
    _W_RM = DailyReturnMatrix(_W_CLEAN)


def _worker_run_vault(task: dict[str, Any]) -> tuple[str, pl.DataFrame, dict[str, Any]]:
    sig_df = pl.read_parquet(task["sig_path"])
    assert _W_CLEAN is not None and _W_RM is not None
    with open(task["init_w_path"], "rb") as fh:
        init_w = pickle.load(fh)
    ddf, summ, _ = run_optimized_backtest(
        df_sig=sig_df,
        df_clean_aux=_W_CLEAN,
        risk_matrix=_W_RM,
        lam=1.0,
        rho=1.0,
        eval_start=VAULT_START,
        eval_end=VAULT_END,
        aum=DEFAULT_AUM,
        cost_mode="quoted",
        cost_mult=float(task["cost_mult"]),
        borrow_annual=0.005,
        spread_floor=float(task["spread_floor"]),
        commission=float(task["commission"]),
        htb_col="htb_shortint",
        initial_weights=init_w,
        linear_cost_decay=1.0,
        opt_linear_cost_mult=1.0,
        horizon=HORIZON,
        max_name_weight=0.005,
    )
    return task["key"], ddf, summ


def _build_or_load_panel_2011_2025() -> pl.DataFrame:
    if PANEL_CACHE.exists() and CLEAN_CACHE.exists():
        print(f"Loaded cached 2011-2025 Vault panel from {PANEL_CACHE}", flush=True)
        return pl.read_parquet(str(PANEL_CACHE))

    t0 = time.perf_counter()
    print("=== Building 2011-2025 Phase 1.5 Panel + H=20 Labels (VAULT UNSEALED) ===", flush=True)
    df_exp = run_phase1_5_features_and_exposures(
        parquet_path=DEFAULT_DATA_PATH,
        ff48_path=DEFAULT_FF48_PATH,
        start_date=INGEST_START,
        end_date=VAULT_END,
        allow_locked_test=True,
    )
    df_clean = load_and_clean_ciz(
        parquet_path=DEFAULT_DATA_PATH,
        start_date=INGEST_START,
        end_date=VAULT_END,
    )
    target_keys = df_exp.select(["permno", "dlycaldt"])
    df_fwd = compute_v4_forward_returns(df_clean, horizon=HORIZON, target_keys=target_keys)
    scale_sig = float(np.sqrt(float(HORIZON) / 5.0))
    df_j = df_exp.with_columns((pl.col("sigma_h_res") * scale_sig).alias("sigma_h_res")).join(
        df_fwd, on=["permno", "dlycaldt"], how="left"
    )
    del df_exp, df_fwd
    df_res, stats = residualize_and_build_targets(df_j, horizon=HORIZON)
    del df_j
    assert float(stats["max_orth_err"]) < 1e-8, f"QR orth fail: {stats}"
    assert float(stats["max_dollar_err"]) < 1e-9, f"Dollar err fail: {stats}"

    df_panel = (
        df_res.with_columns(
            pl.col("r_res").alias("r_res_20"),
            pl.col("y_rank").alias("y_rank_20"),
            pl.col("y_vol").alias("y_vol_20"),
            pl.col("sigma_h_res").alias("sigma_res_20"),
            pl.col("label_exit_date").alias("exit_date_20"),
        )
        .filter(pl.col("in_universe") | pl.col("can_open"))
        .sort(["dlycaldt", "permno"])
    )
    del df_res
    df_panel.write_parquet(str(PANEL_CACHE))

    univ_pnos = df_panel["permno"].unique().to_list()
    df_clean_aux = (
        df_clean.filter(pl.col("permno").is_in(univ_pnos))
        .select(["dlycaldt", "permno", "dlyopen", "dlyclose", "dlyret_clean", "dlydelflg", "dlyprcflg"])
        .sort(["dlycaldt", "permno"])
    )
    df_clean_aux.write_parquet(str(CLEAN_CACHE))
    del df_clean, df_clean_aux
    gc.collect()
    print(f"Cached 2011-2025 panel ({len(df_panel):,} rows, stats={stats}) in {time.perf_counter()-t0:.1f}s", flush=True)
    return df_panel


def _compute_ic_pair(df: pl.DataFrame, start: date, end: date) -> dict[str, float]:
    sub = (
        df.filter(
            (pl.col("dlycaldt") >= start)
            & (pl.col("dlycaldt") <= end)
            & pl.col("can_open")
            & pl.col("z_std").is_not_null()
            & pl.col("r_res_20").is_not_null()
        )
        .select(["dlycaldt", "z_std", "r_res_20"])
        .sort("dlycaldt")
    )
    if len(sub) == 0:
        return {"spearman_ic": 0.0, "spearman_nw_t": 0.0, "pearson_ic": 0.0, "n_days": 0}
    dts = sub["dlycaldt"].to_numpy()
    z = sub["z_std"].to_numpy()
    r = sub["r_res_20"].to_numpy()
    bounds = [0]
    if len(sub) > 1:
        bounds.extend((np.flatnonzero(dts[1:] != dts[:-1]) + 1).tolist())
    bounds.append(len(sub))
    sp, pe = [], []
    for i in range(len(bounds) - 1):
        s, e = bounds[i], bounds[i + 1]
        if e - s < 20:
            continue
        zv, rv = z[s:e], r[s:e]
        if np.std(zv) > 1e-12 and np.std(rv) > 1e-12:
            sp.append(float(spearmanr(zv, rv).statistic))
            pe.append(float(np.corrcoef(zv, rv)[0, 1]))
    sp_arr = np.asarray(sp, dtype=np.float64)
    return {
        "spearman_ic": float(np.mean(sp_arr)) if len(sp_arr) > 0 else 0.0,
        "spearman_nw_t": newey_west_t_stat(sp_arr, lags=19),
        "pearson_ic": float(np.mean(pe)) if pe else 0.0,
        "n_days": int(len(sp_arr)),
    }


def main() -> None:
    t0 = time.perf_counter()
    warnings.filterwarnings("ignore")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    ART_DIR.mkdir(parents=True, exist_ok=True)
    logger = TrialLogger(V4_TRIALS_PATH, resume=True)

    df_panel = _build_or_load_panel_2011_2025()
    df_can = df_panel.filter(pl.col("can_open")).sort(["dlycaldt", "permno"])
    all_dates = sorted(df_panel["dlycaldt"].unique().to_list())
    del df_panel
    gc.collect()

    # Check SI coverage in 2024 vs 2025
    si_cov = (
        df_can.filter(pl.col("dlycaldt") >= VAULT_START)
        .group_by(pl.col("dlycaldt").dt.year().alias("yr"))
        .agg(pl.col("sir").is_not_null().mean().alias("sir_nonnull_frac"), pl.len().alias("n_rows"))
        .sort("yr")
    )
    print("Short Interest coverage in Vault:\n", si_cov, flush=True)

    # 2 Locked Walk-Forward Folds: 2024 & 2025 (10y Train / 2y Val / 1y Test, 21d purge)
    raw_vault_path = CACHE_DIR / "raw_lgbm_2024_2025.parquet"
    winners_path = CACHE_DIR / "winners_2024_2025.json"
    if raw_vault_path.exists() and winners_path.exists():
        raw_vault = pl.read_parquet(str(raw_vault_path))
        winners = json.loads(winners_path.read_text(encoding="utf-8"))
        print("Loaded cached 2024-2025 raw Vault predictions.", flush=True)
    else:
        print("\n=== Running 2 Locked Vault Folds (2024, 2025; 8 cfgs/fold; purge=21d) ===", flush=True)
        df_wf = df_can.filter(pl.col("dlycaldt") >= date(2012, 1, 1))
        x_all = get_feature_matrix(df_wf, cols=FROZEN_COLS, impute_for_linear=False).astype(np.float32, copy=False)
        dates_all = df_wf["dlycaldt"].cast(pl.Date).to_numpy()
        exit_all = df_wf["exit_date_20"].cast(pl.Date).to_numpy()
        exit_nn = df_wf["exit_date_20"].is_not_null().to_numpy()
        y_by_t = {t: np.asarray(df_wf[t].fill_null(np.nan).to_numpy(), dtype=np.float64) for t in TARGETS}
        y_ok_by_t = {t: np.isfinite(y_by_t[t]) for t in TARGETS}
        meta_df = df_wf.select(_META_COLS)
        configs = [(t, dict(p)) for t in TARGETS for p in FROZEN_LGBM_GRID]

        oos_dfs = []
        winners = []
        for ty in (2024, 2025):
            tf = time.perf_counter()
            tr_start, tr_end = date(ty - 12, 1, 1), date(ty - 3, 12, 31)
            val_start, val_end = date(ty - 2, 1, 1), date(ty - 1, 12, 31)
            te_start, te_end = date(ty, 1, 1), date(ty, 12, 31)

            tr_cut = min(tr_end, _purged_cutoff(all_dates, val_start, PURGE_DAYS))
            val_cut = min(val_end, _purged_cutoff(all_dates, te_start, PURGE_DAYS))

            tr_base = (
                (dates_all >= np.datetime64(tr_start))
                & (dates_all <= np.datetime64(tr_cut))
                & exit_nn
                & (exit_all < np.datetime64(val_start))
            )
            val_full = (dates_all >= np.datetime64(val_start)) & (dates_all <= np.datetime64(val_end))
            val_sc_loc = (
                (dates_all[val_full] <= np.datetime64(val_cut))
                & exit_nn[val_full]
                & (exit_all[val_full] < np.datetime64(te_start))
            )
            te_mask = (dates_all >= np.datetime64(te_start)) & (dates_all <= np.datetime64(te_end))

            x_val, x_te = x_all[val_full], x_all[te_mask]
            val_sc_meta = meta_df.filter(pl.Series(val_full)).filter(pl.Series(val_sc_loc))
            te_meta = meta_df.filter(pl.Series(te_mask))

            cands = []
            raw_t: dict[int, np.ndarray] = {}
            for ci, (target, params) in enumerate(configs):
                tr_m = tr_base & y_ok_by_t[target]
                p_val, p_te = fit_and_predict_model("lgbm", params, x_all[tr_m], y_by_t[target][tr_m], [x_val, x_te])
                raw_t[ci] = p_te
                vt = val_sc_meta.select(["dlycaldt", "can_open", "r_res_20"]).with_columns(
                    pl.Series("z_raw", p_val[val_sc_loc], dtype=pl.Float64)
                )
                _, v_ic = compute_daily_rank_ic(vt, "z_raw", "r_res_20", "can_open")
                cands.append({"ci": ci, "target": target, "params": params, "val_ic": v_ic})

            win = max(cands, key=lambda c: (c["val_ic"], -c["ci"]))
            te_std = standardize_z_clipped_daily(
                te_meta.with_columns(pl.Series("z_raw", raw_t[win["ci"]], dtype=pl.Float64)),
                "z_raw", "z_std", "can_open", clip=3.5,
            ).drop("z_raw")
            _, te_ic = compute_daily_rank_ic(te_std, "z_std", "r_res_20", "can_open")
            oos_dfs.append(te_std)
            winners.append({
                "test_year": ty,
                "target": win["target"],
                "params": win["params"],
                "val_ic": win["val_ic"],
                "test_ic": te_ic,
            })
            print(f"  Vault {ty}: win={win['target']} {win['params']} val_IC={win['val_ic']:+.5f}, test_IC={te_ic:+.5f} ({time.perf_counter()-tf:.1f}s)", flush=True)

        raw_vault = pl.concat(oos_dfs).sort(["dlycaldt", "permno"])
        raw_vault.write_parquet(str(raw_vault_path))
        winners_path.write_text(json.dumps(winners, indent=2) + "\n", encoding="utf-8")
        del df_wf, x_all
        gc.collect()

    del df_can
    gc.collect()

    # Prepend cached 2021-2023 raw preds for causal EMA + Robust Rank-IC x MAD warmup
    warm = pl.read_parquet(str(RAW_WARM_2021_2023)).filter(pl.col("dlycaldt") >= date(2021, 1, 1)).select([*_META_COLS, "z_std"])
    comb = pl.concat([warm, raw_vault.select([*_META_COLS, "z_std"])]).sort(["dlycaldt", "permno"])

    sm = smooth_signal_ema_causal(
        comb, z_col="z_std", out_col="__z_ema5__", mask_col="can_open", span=5, max_gap_days=5, clip=3.5
    ).drop("z_std").rename({"__z_ema5__": "z_std"})

    y_vol_yrs = sorted({int(w["test_year"]) for w in winners if w["target"] == "y_vol_20"})
    cal_r = calibrate_mu_robust_causal(
        sm, target_type="y_rank", z_col="z_std", r_res_col="r_res_20",
        sigma_col="sigma_res_20", exit_date_col="exit_date_20",
        window=252, prior_window=756, purge_days=PURGE_DAYS, shrink=0.5, clip_z=None,
    )
    cal_v = calibrate_mu_robust_causal(
        sm, target_type="y_vol", z_col="z_std", r_res_col="r_res_20",
        sigma_col="sigma_res_20", exit_date_col="exit_date_20",
        window=252, prior_window=756, purge_days=PURGE_DAYS, shrink=0.5, clip_z=None,
    )
    cal_vault = (
        pl.concat([
            cal_r.filter(~pl.col("dlycaldt").dt.year().is_in(y_vol_yrs)),
            cal_v.filter(pl.col("dlycaldt").dt.year().is_in(y_vol_yrs)),
        ])
        .filter(pl.col("dlycaldt") >= date(2023, 12, 1))
        .sort(["dlycaldt", "permno"])
    )
    cal_vault_path = CACHE_DIR / "cal_vault_ema5_robust.parquet"
    cal_vault.write_parquet(str(cal_vault_path))

    # Extract 2023-12-29 book from frozen v4_1_full weight history for seamless warm-start
    with WH_2023_PATH.open("rb") as fh:
        wh_2023 = pickle.load(fh)
    last_dt, init_w = wh_2023[-1]
    print(f"Warm-starting Vault book from {last_dt} ({len(init_w)} positions, gross_lev={sum(abs(v) for v in init_w.values()):.3f})", flush=True)
    init_w_path = CACHE_DIR / "init_w_2023_12_29.pkl"
    with init_w_path.open("wb") as fh:
        pickle.dump(init_w, fh)

    # 3 pre-registered Vault backtests ONLY (parallel 3 workers)
    tasks = [
        {"key": "v4_1_vault_primary", "sig_path": str(cal_vault_path), "init_w_path": str(init_w_path), "spread_floor": 0.0003, "commission": 0.0002, "cost_mult": 1.0},
        {"key": "v4_1_vault_raw_qhs", "sig_path": str(cal_vault_path), "init_w_path": str(init_w_path), "spread_floor": 0.0, "commission": 0.00015, "cost_mult": 1.0},
        {"key": "v4_1_vault_2x", "sig_path": str(cal_vault_path), "init_w_path": str(init_w_path), "spread_floor": 0.0003, "commission": 0.0002, "cost_mult": 2.0},
    ]
    print("\n=== Running 3 Pre-Registered One-Shot Vault Clarabel Backtests (3 workers) ===", flush=True)
    tb = time.perf_counter()
    bt_out: dict[str, tuple[pl.DataFrame, dict[str, Any]]] = {}
    with ProcessPoolExecutor(max_workers=3, initializer=_init_bt_worker, initargs=(str(CLEAN_CACHE),)) as pool:
        for k, ddf, summ in pool.map(_worker_run_vault, tasks):
            bt_out[k] = (ddf, summ)
    print(f"Vault backtests done in {time.perf_counter()-tb:.1f}s", flush=True)

    # FF5 + UMD (2024-2025, NW lags=20)
    ff5 = (
        pl.read_csv(str(FF5_PATH))
        .with_columns(pl.col("date").str.to_date("%Y-%m-%d"))
        .filter((pl.col("date") >= VAULT_START) & (pl.col("date") <= VAULT_END))
        .sort("date")
    )

    ic_full = _compute_ic_pair(cal_vault, VAULT_START, VAULT_END)
    ic_2024 = _compute_ic_pair(cal_vault, date(2024, 1, 1), date(2024, 12, 31))
    ic_2025 = _compute_ic_pair(cal_vault, date(2025, 1, 1), date(2025, 12, 31))
    print(f"IC Vault 2024-2025: {ic_full} | 2024: {ic_2024} | 2025: {ic_2025}", flush=True)

    ff5_res: dict[str, Any] = {}
    yearly_rows: list[dict[str, Any]] = []
    daily_exports = []
    full_summaries: dict[str, Any] = {}

    for t in tasks:
        k = t["key"]
        ddf, summ = bt_out[k]
        cov = float(summ["gross_per_unit_traded"] / summ["cost_per_unit_traded"]) if summ.get("cost_per_unit_traded", 0.0) > 1e-12 else 0.0
        summ["cost_coverage"] = cov
        full_summaries[k] = summ

        ff5_res[k] = {}
        for wn, ws, we in (("full_2024_2025", VAULT_START, VAULT_END), ("y2024", date(2024, 1, 1), date(2024, 12, 31)), ("y2025", date(2025, 1, 1), date(2025, 12, 31))):
            jf = (
                ddf.filter((pl.col("dlycaldt") >= ws) & (pl.col("dlycaldt") <= we))
                .select([pl.col("dlycaldt").alias("date"), "net_ret"])
                .join(ff5, on="date", how="inner")
                .sort("date")
            )
            ff5_res[k][wn] = _ols_nw(jf["net_ret"].to_numpy(), jf, lags=20)

        logger.log({
            "stage": "v4_1_vault_one_shot",
            "scenario": k,
            "spread_floor": t["spread_floor"],
            "commission": t["commission"],
            "cost_mult": t["cost_mult"],
            "lam": 1.0,
            "w_max": 0.005,
            "net_sharpe": summ["net_sharpe"],
            "gross_sharpe": summ["gross_sharpe"],
            "ann_turnover": summ["ann_turnover"],
            "max_drawdown": summ["max_drawdown"],
            "cost_coverage": cov,
            "n_infeasible": summ["diagnostics"]["n_infeasible"],
            "n_failed": summ["diagnostics"]["n_failed"],
        })

        for yr, ic_y in ((2024, ic_2024), (2025, ic_2025)):
            sub = ddf.filter(pl.col("dlycaldt").dt.year() == yr)
            gr, nr = sub["gross_ret"].to_numpy(), sub["net_ret"].to_numpy()
            syr = summarize_backtest(sub)
            cov_y = float(syr["gross_per_unit_traded"] / syr["cost_per_unit_traded"]) if syr.get("cost_per_unit_traded", 0.0) > 1e-12 else 0.0
            ff_y = ff5_res[k][f"y{yr}"]
            yearly_rows.append({
                "scenario": k,
                "year": yr,
                "spearman_ic": ic_y["spearman_ic"],
                "pearson_ic": ic_y["pearson_ic"],
                "gross_sharpe": _sharpe_ann(gr),
                "net_sharpe": _sharpe_ann(nr),
                "ann_net_ret": float(np.prod(1.0 + nr) - 1.0),
                "realized_vol": float(np.std(nr, ddof=1) * SQRT_252),
                "max_dd": _max_dd(nr),
                "turnover_2w": float(sub["turnover"].mean() * 252.0),
                "cost_coverage": cov_y,
                "ff5_alpha_ann": ff_y["alpha_ann"],
                "ff5_alpha_t_nw": ff_y["alpha_t_nw"],
                "ff5_r2": ff_y["r2"],
            })

        gr_a, nr_a = ddf["gross_ret"].to_numpy(), ddf["net_ret"].to_numpy()
        cg, cn = np.cumprod(1.0 + gr_a), np.cumprod(1.0 + nr_a)
        pk = np.maximum.accumulate(cn)
        daily_exports.append(
            ddf.with_columns(
                pl.lit(k).alias("scenario"),
                pl.Series("cum_gross", cg, dtype=pl.Float64),
                pl.Series("cum_net", cn, dtype=pl.Float64),
                pl.Series("drawdown", cn / np.where(pk > 0.0, pk, 1.0) - 1.0, dtype=pl.Float64),
                (pl.col("turnover") * 252.0).alias("turnover_2w"),
            ).select([
                pl.col("dlycaldt").alias("date"), "scenario",
                "gross_ret", "net_ret", "long_gross_ret", "short_gross_ret",
                "tc_cost", "borrow_cost", "cum_gross", "cum_net", "drawdown",
                "turnover_2w", pl.col("gross_leverage").alias("gross_lev"),
                pl.col("net_leverage").alias("net_lev"), "n_long", "n_short",
            ])
        )

    pl.concat(daily_exports).sort(["scenario", "date"]).write_parquet(str(ART_DIR / "daily_pnl.parquet"))
    pl.DataFrame(yearly_rows).sort(["scenario", "year"]).write_csv(str(ART_DIR / "yearly_summary.csv"))
    (ART_DIR / "ff5_regression.json").write_text(json.dumps(ff5_res, indent=2) + "\n", encoding="utf-8")

    payload = {
        "si_coverage": si_cov.to_dicts(),
        "winners": winners,
        "ic": {"full_2024_2025": ic_full, "y2024": ic_2024, "y2025": ic_2025},
        "summaries": full_summaries,
        "ff5": ff5_res,
        "yearly": yearly_rows,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== ONE-SHOT VAULT COMPLETE in {payload['elapsed_seconds']}s ===", flush=True)
    for k, s in full_summaries.items():
        f = ff5_res[k]["full_2024_2025"]
        d = s["diagnostics"]
        print(f"  {k:20s}: NetS={s['net_sharpe']:+.3f} GrsS={s['gross_sharpe']:+.3f} Vol={s['ann_vol']:.2%} DD={s['max_drawdown']:.2%} TO={s['ann_turnover']:.1f}x Cov={s['cost_coverage']:.2f}x FF5a={f['alpha_ann']:+.2%}(t={f['alpha_t_nw']:+.2f}) R2={f['r2']:.4f} Solver={d['n_optimal']}/{d['n_optimal_inaccurate']}/{d['n_infeasible']}/{d['n_failed']}", flush=True)


if __name__ == "__main__":
    main()
