"""Phase 4: Locked One-Shot Test (2018-2023) — Frozen LGBM (OHLCV+Comp+SI), Vault (>=2024) strictly locked."""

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

from e2eus.calibration import calibrate_mu_causal, standardize_z_daily
from e2eus.config import (
    DEFAULT_AUM,
    DEFAULT_DATA_PATH,
    DEFAULT_FF48_PATH,
    HORIZON,
    START_DATE,
)
from e2eus.gates import newey_west_t_stat
from e2eus.ingestion import load_and_clean_ciz
from e2eus.labels import compute_forward_returns, residualize_and_build_targets
from e2eus.loader import drop_locked_exit_labels
from e2eus.optimizer import DailyReturnMatrix, run_optimized_backtest
from e2eus.pipeline import run_phase1_5_features_and_exposures
from e2eus.signals import (
    FEATURE_SETS,
    TrialLogger,
    build_simple_factor_scores,
    build_walk_forward_folds,
    compute_daily_rank_ic,
    fit_and_predict_model,
    get_feature_matrix,
)

LOCKED_START = date(2018, 1, 1)
LOCKED_END = date(2023, 12, 31)
VAULT_START = date(2024, 1, 1)

CACHE_DIR = Path("data/cache/phase4_locked")
PANEL_CACHE = CACHE_DIR / "panel_1992_2023.parquet"
CLEAN_CACHE = CACHE_DIR / "clean_aux_1992_2023_univ.parquet"
M_LOCKED_PATH = CACHE_DIR / "m_locked.json"

P2_LGBM_FIX1_PATH = Path("data/cache/phase2_ablation_tmp/oos_lgbm_ohlcv_comp_si_fix1.parquet")
FF5_PATH = Path("/Users/doxncwfn/Quant/data/ff5.csv")
TRIALS_LOG_PATH = Path("docs/reports/phase2_trials.jsonl")

ART_DIR = Path("docs/reports/artifacts/phase4_locked_test")
REPORT_MD_PATH = Path("docs/reports/phase4_locked_test_2018_2023.md")
REPORT_JSON_PATH = Path("docs/reports/phase4_locked_test_2018_2023.json")

# Frozen Phase 2 LGBM ablation grid (8 configs = 2 targets x 4 LGBM configs)
FROZEN_TARGETS = ("y_rank", "y_vol")
FROZEN_LGBM_GRID: tuple[dict[str, Any], ...] = (
    {"max_depth": 5, "learning_rate": 0.05, "min_child_samples": 200},
    {"max_depth": 5, "learning_rate": 0.05, "min_child_samples": 500},
    {"max_depth": 5, "learning_rate": 0.03, "min_child_samples": 200},
    {"max_depth": 3, "learning_rate": 0.05, "min_child_samples": 200},
)
FROZEN_COLS = FEATURE_SETS["ohlcv_comp_si"]
assert "has_shortint" not in FROZEN_COLS

FROZEN_LAM = 2.0
FROZEN_RHO = 1.0
FROZEN_DECAY = 1.0
EULER_GAMMA = 0.5772156649015329
SQRT_252 = math.sqrt(252.0)

_SEL_COLS = [
    "dlycaldt",
    "permno",
    "can_open",
    "r_res",
    "sigma_h_res",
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
    "has_shortint",
]

_W_CLEAN: pl.DataFrame | None = None
_W_RM: DailyReturnMatrix | None = None


def _init_bt_worker(clean_path: str) -> None:
    global _W_CLEAN, _W_RM
    warnings.filterwarnings("ignore")
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    df_c = pl.read_parquet(clean_path)
    assert df_c["dlycaldt"].max() < VAULT_START, f"VAULT LEAK in clean_aux: {df_c['dlycaldt'].max()}"
    _W_CLEAN = df_c
    _W_RM = DailyReturnMatrix(_W_CLEAN)


def _worker_run_bt(task: dict[str, Any]) -> tuple[str, pl.DataFrame, dict[str, Any]]:
    sig_df = pl.read_parquet(task["sig_path"])
    assert sig_df["dlycaldt"].max() < VAULT_START, f"VAULT LEAK in sig_df: {sig_df['dlycaldt'].max()}"
    assert _W_CLEAN is not None and _W_RM is not None
    daily_df, summ, _ = run_optimized_backtest(
        df_sig=sig_df,
        df_clean_aux=_W_CLEAN,
        risk_matrix=_W_RM,
        lam=float(task["lam"]),
        rho=float(task["rho"]),
        eval_start=LOCKED_START,
        eval_end=LOCKED_END,
        aum=float(task.get("aum", DEFAULT_AUM)),
        cost_mode="quoted",
        cost_mult=float(task.get("cost_mult", 1.0)),
        borrow_annual=float(task.get("borrow_annual", 0.005)),
        htb_col=str(task["htb_col"]),
        linear_cost_decay=float(task["linear_cost_decay"]),
        opt_linear_cost_mult=float(task["opt_linear_cost_mult"]),
    )
    return task["key"], daily_df, summ


def _guard_vault(df: pl.DataFrame) -> pl.DataFrame:
    if len(df) == 0:
        return df
    max_dt = df["dlycaldt"].max()
    if max_dt is not None and max_dt >= VAULT_START:
        raise ValueError(f"VAULT PERIOD (>= {VAULT_START}) VIOLATED: found {max_dt}")
    return drop_locked_exit_labels(df, cutoff=VAULT_START)


def _ensure_panel_1992_2023() -> tuple[pl.DataFrame, pl.DataFrame]:
    if PANEL_CACHE.exists() and CLEAN_CACHE.exists():
        print(f"Loading cached 1992-2023 panel from {PANEL_CACHE} ...", flush=True)
        df_p = _guard_vault(pl.read_parquet(str(PANEL_CACHE)))
        df_c = _guard_vault(pl.read_parquet(str(CLEAN_CACHE)))
        return df_p, df_c

    t0 = time.perf_counter()
    print("=== Building Phase 1.5 Panel 1992-2023 (Vault >= 2024 strictly blocked) ===", flush=True)
    df_exp = run_phase1_5_features_and_exposures(
        parquet_path=DEFAULT_DATA_PATH,
        ff48_path=DEFAULT_FF48_PATH,
        start_date=START_DATE,
        end_date=LOCKED_END,
        allow_locked_test=True,
    )
    assert df_exp["dlycaldt"].max() < VAULT_START

    df_clean = load_and_clean_ciz(
        parquet_path=DEFAULT_DATA_PATH,
        start_date=START_DATE,
        end_date=LOCKED_END,
    )
    assert df_clean["dlycaldt"].max() < VAULT_START

    target_keys = df_exp.select(["permno", "dlycaldt"])
    df_fwd = compute_forward_returns(df_clean, horizon=HORIZON, target_keys=target_keys)
    df_panel_j = df_exp.join(df_fwd, on=["permno", "dlycaldt"], how="left")
    del df_exp, df_fwd
    df_full, _ = residualize_and_build_targets(df_panel_j, horizon=HORIZON)
    del df_panel_j
    df_full = _guard_vault(df_full)
    df_full = build_simple_factor_scores(df_full)
    df_full = df_full.filter(pl.col("in_universe") | pl.col("can_open")).sort(["dlycaldt", "permno"])
    assert df_full["dlycaldt"].max() < VAULT_START
    max_exit = df_full.filter(pl.col("label_exit_date").is_not_null())["label_exit_date"].max()
    assert max_exit is not None and max_exit < VAULT_START

    df_full.write_parquet(str(PANEL_CACHE))
    univ_pnos = set(df_full["permno"].unique().to_list())
    df_clean_aux = df_clean.filter(pl.col("permno").is_in(list(univ_pnos))).select(
        ["dlycaldt", "permno", "dlyopen", "dlyclose", "dlyret_clean", "dlydelflg", "dlyprcflg"]
    ).sort(["dlycaldt", "permno"])
    assert df_clean_aux["dlycaldt"].max() < VAULT_START
    df_clean_aux.write_parquet(str(CLEAN_CACHE))

    print(
        f"Cached 1992-2023 panel: {len(df_full):,} rows, max_dt={df_full['dlycaldt'].max()}, "
        f"max_exit={max_exit}, clean_aux={len(df_clean_aux):,} ({time.perf_counter()-t0:.1f}s)",
        flush=True,
    )
    del df_clean
    gc.collect()
    return df_full, df_clean_aux


def _purged_train_cutoff(all_dates: list[date], next_split_start: date, purge_days: int = 6) -> date:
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
    nav = np.cumprod(1.0 + r)
    peak = np.maximum.accumulate(nav)
    return float(np.min(nav / np.where(peak > 0.0, peak, 1.0) - 1.0))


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
    sr_d = float(np.mean(r) / np.std(r, ddof=1)) if np.std(r, ddof=1) > 1e-12 else 0.0
    g3 = float(skew(r, bias=False))
    k4 = float(kurtosis(r, fisher=False, bias=False))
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


def _yearly_rows(scenario: str, daily_df: pl.DataFrame, ic_df: pl.DataFrame) -> list[dict[str, Any]]:
    j = daily_df.join(ic_df, on="dlycaldt", how="left").sort("dlycaldt")
    rows: list[dict[str, Any]] = []
    for yr in range(2018, 2024):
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
                "ann_net_ret": float(np.prod(1.0 + nr) - 1.0),
                "realized_vol": float(np.std(nr, ddof=1) * SQRT_252),
                "max_dd": _max_dd(nr),
                "turnover_2w": float(sub["turnover"].mean() * 252.0),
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
    t_start = time.perf_counter()
    warnings.filterwarnings("ignore")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    ART_DIR.mkdir(parents=True, exist_ok=True)
    logger = TrialLogger(TRIALS_LOG_PATH, resume=True)
    trials_before = logger.count

    if not M_LOCKED_PATH.exists():
        raise FileNotFoundError(f"Missing {M_LOCKED_PATH} — run run_phase4_preunseal_to_lock.py first!")
    m_locked = float(json.loads(M_LOCKED_PATH.read_text(encoding="utf-8"))["m_locked"])
    print(f"=== PHASE 4 LOCKED ONE-SHOT TEST (2018-2023) | M_locked={m_locked:.1f}x | trials={trials_before} ===", flush=True)

    df_panel, _ = _ensure_panel_1992_2023()
    df_can = df_panel.filter(pl.col("can_open"))
    all_dates = sorted(df_panel["dlycaldt"].unique().to_list())
    folds = build_walk_forward_folds(2018, 2023, allow_locked_test=True)

    # Step 2: 6 locked LightGBM folds (2018..2023), strictly tuning on each fold's 2y val window
    raw_oos_path = CACHE_DIR / "oos_lgbm_2018_2023_raw.parquet"
    winners_path = CACHE_DIR / "wf_winners_2018_2023.json"
    if raw_oos_path.exists() and winners_path.exists():
        df_oos_raw = _guard_vault(pl.read_parquet(str(raw_oos_path)))
        winners = json.loads(winners_path.read_text(encoding="utf-8"))
        print(f"Loaded cached 2018-2023 raw OOS preds from {raw_oos_path}", flush=True)
    else:
        print(f"\n=== Running 6 locked LGBM folds (47 cols, native NaN, 8 cfgs/fold) ===", flush=True)
        # Filter >= 2006-01-01 since earliest train_start is 2006-01-01 (fold 2018)
        df_wf = df_can.filter(pl.col("dlycaldt") >= date(2006, 1, 1))
        x_all = get_feature_matrix(df_wf, cols=FROZEN_COLS, impute_for_linear=False)
        dates_all = df_wf["dlycaldt"].cast(pl.Date).to_numpy()
        exit_all = df_wf["label_exit_date"].cast(pl.Date).to_numpy()
        exit_nn = df_wf["label_exit_date"].is_not_null().to_numpy()
        y_by_t = {t: np.asarray(df_wf[t].fill_null(np.nan).to_numpy(), dtype=np.float64) for t in FROZEN_TARGETS}
        y_ok_by_t = {t: np.isfinite(y_by_t[t]) for t in FROZEN_TARGETS}
        meta_df = df_wf.select(_SEL_COLS)

        configs = [(t, dict(p)) for t in FROZEN_TARGETS for p in FROZEN_LGBM_GRID]
        oos_dfs: list[pl.DataFrame] = []
        winners = []
        for fold in folds:
            tf = time.perf_counter()
            vp = _purged_train_cutoff(all_dates, fold.val_start, purge_days=6)
            tr_base = (
                (dates_all >= np.datetime64(fold.train_start))
                & (dates_all <= np.datetime64(min(fold.train_end, vp)))
                & exit_nn
                & (exit_all < np.datetime64(fold.val_start))
            )
            val_mask = (dates_all >= np.datetime64(fold.val_start)) & (dates_all <= np.datetime64(fold.val_end))
            test_mask = (dates_all >= np.datetime64(fold.test_start)) & (dates_all <= np.datetime64(fold.test_end))

            x_val = x_all[val_mask]
            x_test = x_all[test_mask]
            val_meta = meta_df.filter(pl.Series(val_mask))
            test_meta = meta_df.filter(pl.Series(test_mask))

            cands: list[dict[str, Any]] = []
            raw_t: dict[int, np.ndarray] = {}
            for ci, (target, params) in enumerate(configs):
                tr_m = tr_base & y_ok_by_t[target]
                p_val, p_test = fit_and_predict_model("lgbm", params, x_all[tr_m], y_by_t[target][tr_m], [x_val, x_test])
                raw_t[ci] = p_test
                v_tmp = val_meta.select(["dlycaldt", "can_open", "r_res"]).with_columns(pl.Series("z_raw", p_val, dtype=pl.Float64))
                _, val_ic = compute_daily_rank_ic(v_tmp, "z_raw", "r_res", "can_open")
                cands.append({"ci": ci, "target": target, "params": params, "val_ic": val_ic})

            win = max(cands, key=lambda c: (c["val_ic"], -c["ci"]))
            for c in cands:
                logger.log({
                    "stage": "phase4_locked_wf_selection",
                    "fold": fold.fold_id,
                    "test_year": fold.test_year,
                    "target": c["target"],
                    "params": c["params"],
                    "val_ic": c["val_ic"],
                    "selected": c["ci"] == win["ci"],
                })
            test_std = standardize_z_daily(
                test_meta.with_columns(pl.Series("z_raw", raw_t[win["ci"]], dtype=pl.Float64)),
                "z_raw", "z_std",
            ).drop("z_raw")
            _, test_ic = compute_daily_rank_ic(test_std, "z_std", "r_res", "can_open")
            oos_dfs.append(test_std)
            winners.append({
                "fold": fold.fold_id,
                "test_year": fold.test_year,
                "target": win["target"],
                "params": win["params"],
                "val_ic": win["val_ic"],
                "test_ic": test_ic,
            })
            print(
                f"  F{fold.fold_id:02d} ({fold.test_year}): win={win['target']} {win['params']} "
                f"val_IC={win['val_ic']:+.5f}, test_IC={test_ic:+.5f} ({time.perf_counter()-tf:.1f}s)",
                flush=True,
            )

        df_oos_raw = _guard_vault(pl.concat(oos_dfs).sort(["dlycaldt", "permno"]))
        df_oos_raw.write_parquet(str(raw_oos_path))
        winners_path.write_text(json.dumps(winners, indent=2) + "\n", encoding="utf-8")
        del df_wf, x_all
        gc.collect()

    # Step 3: Fix #1 causal calibration with full 2015-2017 OOS warmup (zero warmup gap at 2018-01-02)
    p2_warm = pl.read_parquet(str(P2_LGBM_FIX1_PATH)).filter(pl.col("dlycaldt") >= date(2015, 1, 1))
    warm_cols = [c for c in _SEL_COLS if c in p2_warm.columns] + ["z_std"]
    comb_cal_in = pl.concat([
        p2_warm.select(warm_cols),
        df_oos_raw.select(warm_cols),
    ]).sort(["dlycaldt", "permno"])
    assert comb_cal_in["dlycaldt"].max() < VAULT_START

    y_vol_yrs = sorted({int(w["test_year"]) for w in winners if w["target"] == "y_vol"})
    cal_r = calibrate_mu_causal(comb_cal_in, target_type="y_rank", window=252, prior_window=756, purge_days=6, shrink=0.5)
    cal_v = calibrate_mu_causal(comb_cal_in, target_type="y_vol", window=252, prior_window=756, purge_days=6, shrink=0.5)
    lgbm_cal = (
        pl.concat([
            cal_r.filter(~pl.col("dlycaldt").dt.year().is_in(y_vol_yrs)),
            cal_v.filter(pl.col("dlycaldt").dt.year().is_in(y_vol_yrs)),
        ])
        .filter((pl.col("dlycaldt") >= LOCKED_START) & (pl.col("dlycaldt") <= LOCKED_END))
        .sort(["dlycaldt", "permno"])
    )
    assert lgbm_cal["dlycaldt"].max() < VAULT_START
    lgbm_cal_path = CACHE_DIR / "oos_lgbm_2018_2023_cal.parquet"
    lgbm_cal.write_parquet(str(lgbm_cal_path))

    # rev_mom causal calibration (2015-2023 warmup -> slice 2018-2023)
    rm_in = df_can.filter((pl.col("dlycaldt") >= date(2015, 1, 1)) & (pl.col("dlycaldt") <= LOCKED_END)).select(
        [*_SEL_COLS, "z_rev_mom"]
    ).rename({"z_rev_mom": "z_std"})
    rm_cal = calibrate_mu_causal(rm_in, target_type="y_rank", window=252, prior_window=756, purge_days=6, shrink=0.5).filter(
        (pl.col("dlycaldt") >= LOCKED_START) & (pl.col("dlycaldt") <= LOCKED_END)
    )
    rm_cal_path = CACHE_DIR / "oos_revmom_2018_2023_cal.parquet"
    rm_cal.write_parquet(str(rm_cal_path))

    del df_panel, df_can
    gc.collect()

    # Step 4: Frozen Clarabel OOS Backtests (2018-2023)
    tasks = [
        {"key": "lgbm_m20_is_htb", "sig_path": str(lgbm_cal_path), "lam": FROZEN_LAM, "rho": FROZEN_RHO, "linear_cost_decay": FROZEN_DECAY, "opt_linear_cost_mult": 2.0, "htb_col": "is_htb", "aum": DEFAULT_AUM},
        {"key": "lgbm_m20_htb_si", "sig_path": str(lgbm_cal_path), "lam": FROZEN_LAM, "rho": FROZEN_RHO, "linear_cost_decay": FROZEN_DECAY, "opt_linear_cost_mult": 2.0, "htb_col": "htb_shortint", "aum": DEFAULT_AUM},
        {"key": "lgbm_mlocked_is_htb", "sig_path": str(lgbm_cal_path), "lam": FROZEN_LAM, "rho": FROZEN_RHO, "linear_cost_decay": FROZEN_DECAY, "opt_linear_cost_mult": m_locked, "htb_col": "is_htb", "aum": DEFAULT_AUM},
        {"key": "lgbm_mlocked_htb_si", "sig_path": str(lgbm_cal_path), "lam": FROZEN_LAM, "rho": FROZEN_RHO, "linear_cost_decay": FROZEN_DECAY, "opt_linear_cost_mult": m_locked, "htb_col": "htb_shortint", "aum": DEFAULT_AUM},
        {"key": "lgbm_mlocked_aum100_is_htb", "sig_path": str(lgbm_cal_path), "lam": FROZEN_LAM, "rho": FROZEN_RHO, "linear_cost_decay": FROZEN_DECAY, "opt_linear_cost_mult": m_locked, "htb_col": "is_htb", "aum": 100e6},
        {"key": "lgbm_mlocked_aum250_is_htb", "sig_path": str(lgbm_cal_path), "lam": FROZEN_LAM, "rho": FROZEN_RHO, "linear_cost_decay": FROZEN_DECAY, "opt_linear_cost_mult": m_locked, "htb_col": "is_htb", "aum": 250e6},
        {"key": "lgbm_mlocked_2x_is_htb", "sig_path": str(lgbm_cal_path), "lam": FROZEN_LAM, "rho": FROZEN_RHO, "linear_cost_decay": FROZEN_DECAY, "opt_linear_cost_mult": m_locked, "htb_col": "is_htb", "aum": DEFAULT_AUM, "cost_mult": 2.0},
        {"key": "lgbm_mlocked_2x_htb_si", "sig_path": str(lgbm_cal_path), "lam": FROZEN_LAM, "rho": FROZEN_RHO, "linear_cost_decay": FROZEN_DECAY, "opt_linear_cost_mult": m_locked, "htb_col": "htb_shortint", "aum": DEFAULT_AUM, "cost_mult": 2.0},
        {"key": "lgbm_mlocked_bor150_is_htb", "sig_path": str(lgbm_cal_path), "lam": FROZEN_LAM, "rho": FROZEN_RHO, "linear_cost_decay": FROZEN_DECAY, "opt_linear_cost_mult": m_locked, "htb_col": "is_htb", "aum": DEFAULT_AUM, "borrow_annual": 0.015},
        {"key": "lgbm_m20_2x_is_htb", "sig_path": str(lgbm_cal_path), "lam": FROZEN_LAM, "rho": FROZEN_RHO, "linear_cost_decay": FROZEN_DECAY, "opt_linear_cost_mult": 2.0, "htb_col": "is_htb", "aum": DEFAULT_AUM, "cost_mult": 2.0},
        {"key": "rev_mom", "sig_path": str(rm_cal_path), "lam": 1.0, "rho": 1.0, "linear_cost_decay": 1.0, "opt_linear_cost_mult": 1.0, "htb_col": "is_htb", "aum": DEFAULT_AUM},
    ]

    print(f"\n=== Running {len(tasks)} parallel Locked Test 2018-2023 Clarabel backtests (8 workers) ===", flush=True)
    tb = time.perf_counter()
    with ProcessPoolExecutor(max_workers=8, initializer=_init_bt_worker, initargs=(str(CLEAN_CACHE),)) as pool:
        bt_out = {k: (d, s) for k, d, s in pool.map(_worker_run_bt, tasks)}
    print(f"Locked test backtests done in {time.perf_counter()-tb:.1f}s", flush=True)

    # Daily Rank IC
    ic_lgbm_df, ic_lgbm = compute_daily_rank_ic(lgbm_cal, "z_std", "r_res", "can_open")
    ic_rm_df, ic_rm = compute_daily_rank_ic(rm_cal, "z_std", "r_res", "can_open")
    ic_nw_t = newey_west_t_stat(ic_lgbm_df["rank_ic"].to_numpy(), lags=5)

    # FF5 + UMD (2018-2023 ONLY, strictly < 2024-01-01)
    ff5 = (
        pl.read_csv(str(FF5_PATH))
        .with_columns(pl.col("date").str.to_date("%Y-%m-%d"))
        .filter((pl.col("date") >= LOCKED_START) & (pl.col("date") <= LOCKED_END))
        .sort("date")
    )
    assert ff5["date"].max() < VAULT_START
    ff5_res: dict[str, Any] = {}
    for k, (d_df, _) in bt_out.items():
        jf = d_df.select([pl.col("dlycaldt").alias("date"), "net_ret"]).join(ff5, on="date", how="inner").sort("date")
        ff5_res[k] = _ols_nw_regression(jf["net_ret"].to_numpy(), jf, lags=5)

    # Log trials
    for t in tasks:
        k = t["key"]
        s = bt_out[k][1]
        d = s["diagnostics"]
        logger.log({
            "stage": "phase4_locked_test_2018_2023",
            "scenario": k,
            "opt_linear_cost_mult": t["opt_linear_cost_mult"],
            "htb_col": t["htb_col"],
            "aum": t["aum"],
            "cost_mult": t.get("cost_mult", 1.0),
            "borrow_annual": t.get("borrow_annual", 0.005),
            "net_sharpe": s["net_sharpe"],
            "gross_sharpe": s["gross_sharpe"],
            "ann_turnover": s["ann_turnover"],
            "max_drawdown": s["max_drawdown"],
            "n_infeasible": d["n_infeasible"],
            "n_failed": d["n_failed"],
        })

    # DSR across cumulative logged trials + strategy-level
    n_tot = 0
    all_srs: list[float] = []
    strat_srs: list[float] = []
    with TRIALS_LOG_PATH.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            n_tot += 1
            rec = json.loads(line)
            st = rec.get("stage", "")
            for kk in ("net_sharpe", "val_net_sharpe", "stress_2x_net_sharpe"):
                v = rec.get(kk)
                if isinstance(v, (int, float)) and math.isfinite(v):
                    all_srs.append(float(v))
            if st in ("ablation_oos_summary", "spec_v3_3_linear_cost_decay", "phase2_freeze_to_control", "phase3_tcn_oos_backtest", "phase4_locked_test_2018_2023"):
                v = rec.get("net_sharpe")
                if isinstance(v, (int, float)) and math.isfinite(v):
                    strat_srs.append(float(v))
    v_raw = float(np.var(np.array(all_srs) / SQRT_252, ddof=1))
    v_str = float(np.var(np.array(strat_srs) / SQRT_252, ddof=1))
    dsr_res: dict[str, Any] = {
        "meta": {"n_trials_total": n_tot, "n_strat": len(strat_srs)},
        "raw": {},
        "strategy_level": {},
    }
    for k in ("lgbm_m20_is_htb", "lgbm_m20_htb_si", "lgbm_mlocked_is_htb", "lgbm_mlocked_htb_si", "rev_mom"):
        r_arr = bt_out[k][0]["net_ret"].to_numpy()
        dsr_res["raw"][k] = _compute_dsr(r_arr, n_tot, v_raw)
        dsr_res["strategy_level"][k] = _compute_dsr(r_arr, len(strat_srs), v_str)

    # Export artifacts
    export_keys = ["lgbm_m20_is_htb", "lgbm_m20_htb_si", "lgbm_mlocked_is_htb", "lgbm_mlocked_htb_si", "rev_mom"]
    daily_long = pl.concat([
        _format_daily_export(k, bt_out[k][0], ic_rm_df if k == "rev_mom" else ic_lgbm_df) for k in export_keys
    ]).sort(["scenario", "date"])
    assert daily_long["date"].max() < VAULT_START
    daily_long.write_parquet(str(ART_DIR / "daily_pnl.parquet"))

    yearly_all: list[dict[str, Any]] = []
    for k in export_keys:
        yearly_all.extend(_yearly_rows(k, bt_out[k][0], ic_rm_df if k == "rev_mom" else ic_lgbm_df))
    yearly_df = pl.DataFrame(yearly_all).sort(["scenario", "year"])
    yearly_df.write_parquet(str(ART_DIR / "yearly_summary.parquet"))
    yearly_df.write_csv(str(ART_DIR / "yearly_summary.csv"))

    (ART_DIR / "ff5_regression.json").write_text(json.dumps(ff5_res, indent=2) + "\n", encoding="utf-8")
    (ART_DIR / "dsr_summary.json").write_text(json.dumps(dsr_res, indent=2) + "\n", encoding="utf-8")

    # Capital Gate Check on primary locked $25M runs (M_locked, is_htb & htb_shortint)
    def _gate_check(k_1x: str, k_2x: str) -> dict[str, Any]:
        s1 = bt_out[k_1x][1]
        s2 = bt_out[k_2x][1]
        cov = s1["gross_per_unit_traded"] / s1["cost_per_unit_traded"] if s1["cost_per_unit_traded"] > 1e-12 else 0.0
        checks = {
            "net_sharpe_1x_gt_0_5": s1["net_sharpe"] >= 0.5,
            "net_sharpe_2x_gt_0": s2["net_sharpe"] > 0.0,
            "max_dd_le_15pct": s1["max_drawdown"] >= -0.15,
            "to_2w_le_40x": s1["ann_turnover"] <= 40.0,
            "cost_cov_ge_2x": cov >= 2.0,
            "zero_solver_failures": s1["diagnostics"]["n_failed"] == 0 and s1["diagnostics"]["n_infeasible"] == 0,
        }
        return {"pass": all(checks.values()), "checks": checks, "cost_cov": cov}

    gate_ml_is = _gate_check("lgbm_mlocked_is_htb", "lgbm_mlocked_2x_is_htb")
    gate_ml_si = _gate_check("lgbm_mlocked_htb_si", "lgbm_mlocked_2x_htb_si")

    # Write markdown report
    lines = [
        "# Phase 4: Locked One-Shot Test (`2018–2023`) — Frozen `LGBM (OHLCV + Compustat + Short Interest)`",
        "",
        f"- **Window:** `2018-01-01..2023-12-31` (Vault `2024–2025` **strictly locked**, `max_dt <= 2023-12-31`).",
        f"- **Frozen Params:** `lam=2.0, rho=1.0, decay=1.0`, Fix #1 calibration (`252d->756d` prior), `M_locked={m_locked:.1f}x` (locked pre-unseal on `2005–2017`).",
        f"- **Full-Period Rank IC (`2018–2023`):** **`{ic_lgbm:+.5f}`** (NW `t={ic_nw_t:.2f}`; `rev_mom` IC `{ic_rm:+.5f}`).",
        f"- **Cumulative trials (`phase2_trials.jsonl`):** `{trials_before} -> {logger.count}`.",
        "",
        f"## 1. Year-by-Year Table (`2018–2023`, `$25M`, `M_locked={m_locked:.1f}x`)",
        "",
        "| Yr | Rank IC | is_htb Grs S | is_htb Net S | is_htb Net Ret | is_htb Vol | is_htb DD | is_htb TO | htb_si Grs S | htb_si Net S | htb_si Net Ret | htb_si Vol | htb_si DD | htb_si TO |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    yr_is = {r["year"]: r for r in yearly_all if r["scenario"] == "lgbm_mlocked_is_htb"}
    yr_si = {r["year"]: r for r in yearly_all if r["scenario"] == "lgbm_mlocked_htb_si"}
    for yr in range(2018, 2024):
        a, b = yr_is[yr], yr_si[yr]
        lines.append(
            f"| {yr} | {a['rank_ic']:+.5f} "
            f"| {a['gross_sharpe']:+.2f} | {a['net_sharpe']:+.2f} | {a['ann_net_ret']:+.2%} | {a['realized_vol']:.2%} | {a['max_dd']:.2%} | {a['turnover_2w']:.1f}x "
            f"| {b['gross_sharpe']:+.2f} | {b['net_sharpe']:+.2f} | {b['ann_net_ret']:+.2%} | {b['realized_vol']:.2%} | {b['max_dd']:.2%} | {b['turnover_2w']:.1f}x |"
        )
    lines.extend([
        "",
        "## 2. Full `2018–2023` Summary & Stress Table",
        "",
        "| Scenario | HTB | opt_c | AUM | Cost/Bor | Net S | Grs S | 2W TO | Vol | Max DD | Cov | FF5 α (NW t) | R² | Solver (Opt/Inacc/Infeas/Fail) |",
        "|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---|---:|---|",
    ])
    for t in tasks:
        k = t["key"]
        s = bt_out[k][1]
        d = s["diagnostics"]
        f = ff5_res[k]
        cov = s["gross_per_unit_traded"] / s["cost_per_unit_traded"] if s["cost_per_unit_traded"] > 1e-12 else 0.0
        cb = f"{t.get('cost_mult', 1.0):.0f}x / {t.get('borrow_annual', 0.005)*1e4:.0f}bps"
        lines.append(
            f"| `{k}` | `{t['htb_col']}` | {t['opt_linear_cost_mult']:.1f}x | ${t['aum']/1e6:.0f}M | {cb} "
            f"| {s['net_sharpe']:+.3f} | {s['gross_sharpe']:+.3f} | {s['ann_turnover']:.1f}x "
            f"| {s['ann_vol']:.2%} | {s['max_drawdown']:.2%} | {cov:.2f}x "
            f"| {f['alpha_ann']:+.2%} ({f['alpha_t_nw']:+.2f}) | {f['r2']:.4f} "
            f"| {d['n_optimal']}/{d['n_optimal_inaccurate']}/{d['n_infeasible']}/{d['n_failed']} |"
        )
    lines.extend([
        "",
        "## 3. Capital Gate Verdict (`2018–2023`, `$25M`, `M_locked`)",
        f"- **`is_htb`:** **{'PASS' if gate_ml_is['pass'] else 'FAIL'}** | `{gate_ml_is['checks']}`",
        f"- **`htb_shortint`:** **{'PASS' if gate_ml_si['pass'] else 'FAIL'}** | `{gate_ml_si['checks']}`",
        "",
        f"## 4. Walk-Forward Fold Winners (`2018–2023`)",
        "",
        "| Fold | Year | Target | Params | Val IC | Test IC |",
        "|---:|---:|---|---|---:|---:|",
    ])
    for w in winners:
        lines.append(f"| {w['fold']} | {w['test_year']} | `{w['target']}` | `{w['params']}` | {w['val_ic']:+.5f} | {w['test_ic']:+.5f} |")
    lines.extend(["", f"Artifacts: `{ART_DIR}/`. Elapsed: `{time.perf_counter()-t_start:.1f}s`."])
    REPORT_MD_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")

    payload = {
        "m_locked": m_locked,
        "oos_rank_ic": ic_lgbm,
        "oos_rank_ic_nw_t": ic_nw_t,
        "winners": winners,
        "summaries": {k: bt_out[k][1] for k in bt_out},
        "ff5": ff5_res,
        "dsr": dsr_res,
        "gate_mlocked_is_htb": gate_ml_is,
        "gate_mlocked_htb_si": gate_ml_si,
        "elapsed_seconds": round(time.perf_counter() - t_start, 2),
    }
    REPORT_JSON_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(f"\n=== PHASE 4 LOCKED TEST COMPLETE ({payload['elapsed_seconds']}s) ===", flush=True)
    print(f"Rank IC (2018-2023): {ic_lgbm:+.5f} (NW t={ic_nw_t:.2f})", flush=True)
    print(f"Capital Gate (M_locked={m_locked:.1f}x, is_htb): {'PASS' if gate_ml_is['pass'] else 'FAIL'}", flush=True)
    print(f"Capital Gate (M_locked={m_locked:.1f}x, htb_si): {'PASS' if gate_ml_si['pass'] else 'FAIL'}", flush=True)
    print(f"Report: {REPORT_MD_PATH}", flush=True)


if __name__ == "__main__":
    main()
