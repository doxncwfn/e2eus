"""Phase 2 runner (Spec v3.2.1): quoted half-spread, coverage, val cal, 13-fold walk-forward, stresses & gates."""

from __future__ import annotations

import json
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path
from typing import Any

# Prevent BLAS/OpenMP oversubscription across ProcessPoolExecutor workers
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import polars as pl

from e2eus.calibration import calibrate_mu_causal, standardize_z_daily
from e2eus.config import (
    DEFAULT_AUM,
    DEFAULT_DATA_PATH,
    DEFAULT_FF48_PATH,
    PHASE2_DEFAULT_END_DATE,
    START_DATE,
)
from e2eus.gates import evaluate_research_gates
from e2eus.ingestion import load_and_clean_ciz
from e2eus.loader import guard_phase2_dates, load_phase2_panel
from e2eus.optimizer import DailyReturnMatrix, run_optimized_backtest
from e2eus.signals import (
    LGBM_GRID,
    RIDGE_ALPHAS,
    TARGETS,
    TrialLogger,
    WalkForwardFold,
    build_simple_factor_scores,
    build_walk_forward_folds,
    compute_daily_rank_ic,
    fit_and_predict_model,
    get_feature_matrix,
)

CACHE_DIR = Path("data/cache")
PANEL_CACHE = CACHE_DIR / "phase2_panel_1992_2017_v321.parquet"
CLEAN_CACHE = CACHE_DIR / "phase2_clean_aux_1992_2017_univ.parquet"
CLEAN_STRESS_CACHE = CACHE_DIR / "phase2_clean_stress_2004_2017_univ.parquet"

RHO_GRID = (1.0, 10.0, 50.0, 200.0, 1000.0)
LAMBDA_GRID = (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0)
TARGET_EX_ANTE_VOL = 0.05
MAX_WORKERS = 8

_SEL_PRED_COLS = [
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
]


# Worker globals (populated once per process via initializer to avoid pickling huge tables)
_W_CLEAN_AUX: pl.DataFrame | None = None
_W_CLEAN_STRESS: pl.DataFrame | None = None
_W_RISK_MATRIX: DailyReturnMatrix | None = None


def _init_bt_worker(clean_path: str, stress_path: str | None = None) -> None:
    global _W_CLEAN_AUX, _W_CLEAN_STRESS, _W_RISK_MATRIX
    warnings.filterwarnings("ignore", category=UserWarning)
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    _W_CLEAN_AUX = guard_phase2_dates(pl.read_parquet(clean_path), allow_locked_test=False)
    _W_RISK_MATRIX = DailyReturnMatrix(_W_CLEAN_AUX)
    if stress_path and Path(stress_path).exists():
        _W_CLEAN_STRESS = guard_phase2_dates(pl.read_parquet(stress_path), allow_locked_test=False)


def _worker_run_bt(task: dict[str, Any]) -> tuple[str, pl.DataFrame, dict[str, Any]]:
    sig_df = pl.read_parquet(task["sig_path"])
    clean_df = _W_CLEAN_STRESS if task.get("use_stress_clean") else _W_CLEAN_AUX
    assert clean_df is not None and _W_RISK_MATRIX is not None
    daily_df, summ, _ = run_optimized_backtest(
        df_sig=sig_df,
        df_clean_aux=clean_df,
        risk_matrix=_W_RISK_MATRIX,
        lam=float(task["lam"]),
        rho=float(task["rho"]),
        eval_start=date.fromisoformat(task["eval_start"]),
        eval_end=date.fromisoformat(task["eval_end"]),
        **task.get("kwargs", {}),
    )
    return task["key"], daily_df, summ


def _ensure_caches() -> tuple[pl.DataFrame, pl.DataFrame, dict[str, Any]]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    audit_meta: dict[str, Any] = {}
    if PANEL_CACHE.exists() and CLEAN_CACHE.exists():
        print(f"Loading cached v3.2.1 panel from {PANEL_CACHE} ...", flush=True)
        df_panel = guard_phase2_dates(pl.read_parquet(str(PANEL_CACHE)), allow_locked_test=False)
        df_clean_aux = guard_phase2_dates(pl.read_parquet(str(CLEAN_CACHE)), allow_locked_test=False)
        meta_path = CACHE_DIR / "phase2_audit_1992_2017_v321.json"
        if meta_path.exists():
            audit_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return df_panel, df_clean_aux, audit_meta

    t0 = time.perf_counter()
    df_panel, audit_meta = load_phase2_panel(
        parquet_path=DEFAULT_DATA_PATH,
        ff48_path=DEFAULT_FF48_PATH,
        start_date=START_DATE,
        end_date=PHASE2_DEFAULT_END_DATE,
        allow_locked_test=False,
    )
    df_panel = build_simple_factor_scores(df_panel)
    df_panel.write_parquet(str(PANEL_CACHE))

    univ_pnos = df_panel["permno"].unique().to_list()
    df_clean = load_and_clean_ciz(
        DEFAULT_DATA_PATH,
        start_date=START_DATE,
        end_date=PHASE2_DEFAULT_END_DATE,
        permnos=univ_pnos,
    )
    df_clean_aux = guard_phase2_dates(
        df_clean.select(["dlycaldt", "permno", "dlyopen", "dlyclose", "dlyret_clean", "dlydelflg", "dlyprcflg"]),
        allow_locked_test=False,
    )
    df_clean_aux.write_parquet(str(CLEAN_CACHE))
    (CACHE_DIR / "phase2_audit_1992_2017_v321.json").write_text(
        json.dumps(audit_meta, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Cached v3.2.1 panel ({len(df_panel):,} rows) in {time.perf_counter()-t0:.1f}s", flush=True)
    return df_panel, df_clean_aux, audit_meta


def _ensure_stress_clean_aux(univ_pnos: list[int]) -> Path:
    if not CLEAN_STRESS_CACHE.exists():
        df_clean = load_and_clean_ciz(
            DEFAULT_DATA_PATH,
            start_date=date(2004, 1, 1),
            end_date=PHASE2_DEFAULT_END_DATE,
            permnos=univ_pnos,
            delist_stress_100pct=True,
        )
        df_s = guard_phase2_dates(
            df_clean.select(["dlycaldt", "permno", "dlyopen", "dlyclose", "dlyret_clean", "dlydelflg", "dlyprcflg"]),
            allow_locked_test=False,
        )
        df_s.write_parquet(str(CLEAN_STRESS_CACHE))
    return CLEAN_STRESS_CACHE


def _purged_subset(df: pl.DataFrame, start_dt: date, end_dt: date, purge_exit_before: date | None = None) -> pl.DataFrame:
    cond = (pl.col("dlycaldt") >= pl.lit(start_dt)) & (pl.col("dlycaldt") <= pl.lit(end_dt))
    if purge_exit_before is not None:
        cond = cond & pl.col("label_exit_date").is_not_null() & (pl.col("label_exit_date") < pl.lit(purge_exit_before))
    return df.filter(cond)


def _purged_train_cutoff(all_dates: list[date], next_split_start: date, purge_days: int = 6) -> date:
    prior = [d for d in all_dates if d < next_split_start]
    if len(prior) <= purge_days:
        return date(1900, 1, 1)
    return prior[-purge_days - 1]


def _all_model_configs() -> list[tuple[str, str, dict[str, Any]]]:
    configs: list[tuple[str, str, dict[str, Any]]] = []
    for target in TARGETS:
        for alpha in RIDGE_ALPHAS:
            configs.append(("ridge", target, {"alpha": alpha}))
        for lgb_p in LGBM_GRID:
            configs.append(("lgbm", target, dict(lgb_p)))
    return configs


def _score_config_on_fold(
    fold: WalkForwardFold,
    model_type: str,
    target: str,
    params: dict[str, Any],
    df_can_open: pl.DataFrame,
    all_dates: list[date],
) -> tuple[float, pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    val_purge_dt = _purged_train_cutoff(all_dates, fold.val_start, purge_days=6)
    seed_purge_dt = _purged_train_cutoff(all_dates, fold.seed_val_start, purge_days=6)

    train_df = _purged_subset(
        df_can_open, fold.train_start, min(fold.train_end, val_purge_dt), purge_exit_before=fold.val_start
    ).filter(pl.col(target).is_not_null() & pl.col(target).is_finite())
    val_df = df_can_open.filter((pl.col("dlycaldt") >= fold.val_start) & (pl.col("dlycaldt") <= fold.val_end))
    test_df = df_can_open.filter((pl.col("dlycaldt") >= fold.test_start) & (pl.col("dlycaldt") <= fold.test_end))

    p_val, p_test = fit_and_predict_model(
        model_type,
        params,
        get_feature_matrix(train_df),
        train_df[target].to_numpy().astype(np.float64),
        [get_feature_matrix(val_df), get_feature_matrix(test_df)],
    )
    val_pred = val_df.select(_SEL_PRED_COLS).with_columns(pl.Series("z_raw", p_val, dtype=pl.Float64))
    test_pred = test_df.select(_SEL_PRED_COLS).with_columns(pl.Series("z_raw", p_test, dtype=pl.Float64))
    _, val_ic = compute_daily_rank_ic(val_pred, "z_raw", label_col="r_res", mask_col="can_open")

    seed_train_df = _purged_subset(
        df_can_open,
        fold.train_start,
        min(date(fold.seed_val_start.year - 1, 12, 31), seed_purge_dt),
        purge_exit_before=fold.seed_val_start,
    ).filter(pl.col(target).is_not_null() & pl.col(target).is_finite())
    seed_eval_df = df_can_open.filter(
        (pl.col("dlycaldt") >= fold.seed_val_start) & (pl.col("dlycaldt") <= fold.train_end)
    )
    p_seed = fit_and_predict_model(
        model_type,
        params,
        get_feature_matrix(seed_train_df),
        seed_train_df[target].to_numpy().astype(np.float64),
        [get_feature_matrix(seed_eval_df)],
    )[0]
    seed_pred = seed_eval_df.select(_SEL_PRED_COLS).with_columns(pl.Series("z_raw", p_seed, dtype=pl.Float64))
    return val_ic, seed_pred, val_pred, test_pred


def _eval_top500_ic(df_oos: pl.DataFrame, pred_col: str = "z_std") -> pl.DataFrame:
    top500 = (
        df_oos.filter(pl.col("can_open"))
        .sort(["dlycaldt", "adv_20", "permno"], descending=[False, True, False])
        .with_columns(pl.col("permno").cum_count().over("dlycaldt").alias("__adv_r__"))
        .filter(pl.col("__adv_r__") <= 500)
    )
    ic_df, _ = compute_daily_rank_ic(top500, pred_col, label_col="r_res", mask_col="can_open")
    return ic_df


def run_full_phase2() -> None:
    t_start = time.perf_counter()
    warnings.filterwarnings("ignore", category=UserWarning)
    df_panel, df_clean_aux, audit_meta = _ensure_caches()
    quote_cov_path = Path("docs/reports/phase2_quote_coverage_1993_2017.json")
    quote_cov = json.loads(quote_cov_path.read_text(encoding="utf-8")) if quote_cov_path.exists() else {}

    df_can = df_panel.filter(pl.col("can_open"))
    all_dates = sorted(df_clean_aux["dlycaldt"].unique().to_list())
    tmp_dir = CACHE_DIR / "phase2_sig_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    logger = TrialLogger("docs/reports/phase2_trials.jsonl")
    logger.reset()

    folds = build_walk_forward_folds(2005, 2017)
    configs = _all_model_configs()
    univ_pnos = df_panel["permno"].unique().to_list()
    stress_clean_path = _ensure_stress_clean_aux(univ_pnos)

    # ---- Step 4a: Calibrate rho & lambda on Fold 0 validation (2003-2004 ONLY) ----
    fold0 = folds[0]
    val0_ic, seed0, val0, _ = _score_config_on_fold(fold0, "ridge", "y_rank", {"alpha": 1e4}, df_can, all_dates)
    print(f"\nFold 0 Ridge(alpha=1e4, y_rank) val IC (2003-2004): {val0_ic:+.5f}", flush=True)
    comb0 = pl.concat([standardize_z_daily(seed0, "z_raw", "z_std"), standardize_z_daily(val0, "z_raw", "z_std")])
    val0_cal = calibrate_mu_causal(comb0, target_type="y_rank").filter(
        (pl.col("dlycaldt") >= fold0.val_start) & (pl.col("dlycaldt") <= fold0.val_end)
    )
    val0_sig_path = str(tmp_dir / "val0_cal.parquet")
    val0_cal.write_parquet(val0_sig_path)

    print(f"\n=== Parallel rho calibration on 2003-2004 ({len(RHO_GRID)} configs, {MAX_WORKERS} workers) ===", flush=True)
    rho_tasks = [
        {
            "key": f"rho_{rho}",
            "sig_path": val0_sig_path,
            "lam": 1.0,
            "rho": rho,
            "eval_start": fold0.val_start.isoformat(),
            "eval_end": fold0.val_end.isoformat(),
            "kwargs": {"cost_mode": "quoted"},
        }
        for rho in RHO_GRID
    ]
    with ProcessPoolExecutor(
        max_workers=min(MAX_WORKERS, len(rho_tasks)),
        initializer=_init_bt_worker,
        initargs=(str(CLEAN_CACHE), str(stress_clean_path)),
    ) as pool:
        rho_results = dict((k, s) for k, _, s in pool.map(_worker_run_bt, rho_tasks))

    rho_log = []
    for rho in RHO_GRID:
        summ = rho_results[f"rho_{rho}"]
        diag = summ["diagnostics"]
        rec = {
            "stage": "opt_rho_val",
            "fold": 0,
            "val_window": f"{fold0.val_start}..{fold0.val_end}",
            "rho": rho,
            "lam": 1.0,
            "max_factor_exp": diag["max_factor_exp"],
            "p95_factor_exp": diag["p95_factor_exp"],
            "mean_ex_ante_vol": diag["mean_ex_ante_vol"],
            "val_net_sharpe": summ["net_sharpe"],
            "n_solves": diag["n_solves"],
            "n_optimal_inaccurate": diag["n_optimal_inaccurate"],
            "n_infeasible": diag["n_infeasible"],
            "n_failed": diag["n_failed"],
        }
        logger.log(rec)
        rho_log.append(rec)
        print(
            f"  rho={rho:6.1f} -> max|X'w|={diag['max_factor_exp']:.5f}, "
            f"vol={diag['mean_ex_ante_vol']:.4f}, sharpe={summ['net_sharpe']:+.3f}, "
            f"inacc={diag['n_optimal_inaccurate']}, infeas={diag['n_infeasible']}, fail={diag['n_failed']}",
            flush=True,
        )

    passing_rhos = [r["rho"] for r in rho_log if r["max_factor_exp"] <= 0.02]
    chosen_rho = float(min(passing_rhos) if passing_rhos else RHO_GRID[-1])

    print(f"\n=== Parallel lambda calibration on 2003-2004 (rho={chosen_rho}, {len(LAMBDA_GRID)} configs) ===", flush=True)
    lam_tasks = [
        {
            "key": f"lam_{lam}",
            "sig_path": val0_sig_path,
            "lam": lam,
            "rho": chosen_rho,
            "eval_start": fold0.val_start.isoformat(),
            "eval_end": fold0.val_end.isoformat(),
            "kwargs": {"cost_mode": "quoted"},
        }
        for lam in LAMBDA_GRID
    ]
    with ProcessPoolExecutor(
        max_workers=MAX_WORKERS,
        initializer=_init_bt_worker,
        initargs=(str(CLEAN_CACHE), str(stress_clean_path)),
    ) as pool:
        lam_results = dict((k, s) for k, _, s in pool.map(_worker_run_bt, lam_tasks))

    lam_log = []
    for lam in LAMBDA_GRID:
        summ = lam_results[f"lam_{lam}"]
        diag = summ["diagnostics"]
        rec = {
            "stage": "opt_lambda_val",
            "fold": 0,
            "val_window": f"{fold0.val_start}..{fold0.val_end}",
            "rho": chosen_rho,
            "lam": lam,
            "mean_ex_ante_vol": diag["mean_ex_ante_vol"],
            "max_factor_exp": diag["max_factor_exp"],
            "val_net_sharpe": summ["net_sharpe"],
            "val_ann_turnover": summ["ann_turnover"],
            "n_solves": diag["n_solves"],
            "n_optimal_inaccurate": diag["n_optimal_inaccurate"],
            "n_infeasible": diag["n_infeasible"],
            "n_failed": diag["n_failed"],
        }
        logger.log(rec)
        lam_log.append(rec)
        print(
            f"  lam={lam:5.2f} -> vol={diag['mean_ex_ante_vol']:.4f}, "
            f"max|X'w|={diag['max_factor_exp']:.5f}, sharpe={summ['net_sharpe']:+.3f}, "
            f"to={summ['ann_turnover']:.1f}x, inacc={diag['n_optimal_inaccurate']}, "
            f"infeas={diag['n_infeasible']}, fail={diag['n_failed']}",
            flush=True,
        )

    max_achieved_vol = max(r["mean_ex_ante_vol"] for r in lam_log)
    reached_target = max_achieved_vol >= TARGET_EX_ANTE_VOL
    if reached_target:
        best_rec = min(lam_log, key=lambda r: abs(r["mean_ex_ante_vol"] - TARGET_EX_ANTE_VOL))
    else:
        best_rec = max(lam_log, key=lambda r: r["mean_ex_ante_vol"])
    chosen_lam = float(best_rec["lam"])

    opt_cal_info = {
        "rho_log": rho_log,
        "lam_log": lam_log,
        "chosen_rho": chosen_rho,
        "chosen_lam": chosen_lam,
        "target_ex_ante_vol": TARGET_EX_ANTE_VOL,
        "reached_target_vol": reached_target,
        "achieved_ex_ante_vol": float(best_rec["mean_ex_ante_vol"]),
    }
    print(
        f"Chosen validation params: rho={chosen_rho}, lam={chosen_lam}, "
        f"reached_5pct={reached_target}, achieved_vol={best_rec['mean_ex_ante_vol']:.4f}",
        flush=True,
    )

    # ---- Step 2a: Fit all 36 configs x 13 folds, record val Rank IC & shortlist ----
    print(f"\n=== Fitting 36 configs x {len(folds)} folds (Ridge + deterministic LightGBM) ===", flush=True)
    fold_cands_map: dict[int, list[dict[str, Any]]] = {}
    shortlist_tasks: list[dict[str, Any]] = []
    cached_val_test_paths: dict[tuple[int, int], tuple[str, str]] = {}

    for fold in folds:
        tf0 = time.perf_counter()
        cands: list[dict[str, Any]] = []
        raw_preds: dict[int, tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]] = {}
        for ci, (mtype, target, params) in enumerate(configs):
            val_ic, seed_p, val_p, test_p = _score_config_on_fold(fold, mtype, target, params, df_can, all_dates)
            raw_preds[ci] = (seed_p, val_p, test_p)
            cands.append(
                {
                    "ci": ci,
                    "model_type": mtype,
                    "target": target,
                    "params": params,
                    "val_ic": val_ic,
                }
            )
        best_ic = max(c["val_ic"] for c in cands)
        short_idxs = [c["ci"] for c in cands if best_ic - c["val_ic"] <= 0.001]
        for c in cands:
            c["shortlisted"] = c["ci"] in short_idxs
            if c["shortlisted"]:
                seed_p, val_p, test_p = raw_preds[c["ci"]]
                comb_v = pl.concat([
                    standardize_z_daily(seed_p, "z_raw", "z_std"),
                    standardize_z_daily(val_p, "z_raw", "z_std"),
                ])
                val_cal = calibrate_mu_causal(comb_v, target_type=c["target"]).filter(
                    (pl.col("dlycaldt") >= fold.val_start) & (pl.col("dlycaldt") <= fold.val_end)
                )
                vp = str(tmp_dir / f"f{fold.fold_id}_c{c['ci']}_val.parquet")
                val_cal.write_parquet(vp)

                comb_t = pl.concat([
                    standardize_z_daily(val_p, "z_raw", "z_std"),
                    standardize_z_daily(test_p, "z_raw", "z_std"),
                ])
                test_cal = calibrate_mu_causal(comb_t, target_type=c["target"]).filter(
                    (pl.col("dlycaldt") >= fold.test_start) & (pl.col("dlycaldt") <= fold.test_end)
                )
                tp = str(tmp_dir / f"f{fold.fold_id}_c{c['ci']}_test.parquet")
                test_cal.write_parquet(tp)
                cached_val_test_paths[(fold.fold_id, c["ci"])] = (vp, tp)

                shortlist_tasks.append(
                    {
                        "key": f"f{fold.fold_id}_c{c['ci']}",
                        "sig_path": vp,
                        "lam": chosen_lam,
                        "rho": chosen_rho,
                        "eval_start": fold.val_start.isoformat(),
                        "eval_end": fold.val_end.isoformat(),
                        "kwargs": {"cost_mode": "quoted"},
                    }
                )
        fold_cands_map[fold.fold_id] = cands
        print(
            f"  Fold {fold.fold_id:2d} (test {fold.test_year}): best_val_IC={best_ic:+.5f}, "
            f"shortlisted={len(short_idxs):2d}/36 ({time.perf_counter()-tf0:.1f}s)",
            flush=True,
        )

    # ---- Step 2b: Parallel validation backtest for ALL shortlisted configs ----
    print(f"\n=== Parallel validation backtests: {len(shortlist_tasks)} shortlisted configs on {MAX_WORKERS} workers ===", flush=True)
    tb0 = time.perf_counter()
    with ProcessPoolExecutor(
        max_workers=MAX_WORKERS,
        initializer=_init_bt_worker,
        initargs=(str(CLEAN_CACHE), str(stress_clean_path)),
    ) as pool:
        val_bt_results = dict((k, s) for k, _, s in pool.map(_worker_run_bt, shortlist_tasks))
    print(f"Completed {len(shortlist_tasks)} validation backtests in {time.perf_counter()-tb0:.1f}s", flush=True)

    # Select winner per fold & log EVERY trial deterministically
    oos_model_dfs: list[pl.DataFrame] = []
    fold_winners: list[dict[str, Any]] = []
    for fold in folds:
        cands = fold_cands_map[fold.fold_id]
        winner: dict[str, Any] | None = None
        for c in cands:
            val_sharpe = None
            diag_s = None
            if c["shortlisted"]:
                summ = val_bt_results[f"f{fold.fold_id}_c{c['ci']}"]
                val_sharpe = float(summ["net_sharpe"])
                diag_s = summ["diagnostics"]
                c["val_net_sharpe"] = val_sharpe
                if winner is None or val_sharpe > winner["val_net_sharpe"]:
                    winner = c
            logger.log(
                {
                    "stage": "wf_model_selection",
                    "fold": fold.fold_id,
                    "test_year": fold.test_year,
                    "model_type": c["model_type"],
                    "target": c["target"],
                    "params": c["params"],
                    "val_ic": c["val_ic"],
                    "shortlisted": c["shortlisted"],
                    "val_net_sharpe": val_sharpe,
                    "val_inacc": diag_s["n_optimal_inaccurate"] if diag_s else None,
                    "val_infeasible": diag_s["n_infeasible"] if diag_s else None,
                    "val_failed": diag_s["n_failed"] if diag_s else None,
                }
            )
        assert winner is not None
        print(
            f"  Fold {fold.fold_id:2d} ({fold.test_year}) WINNER: {winner['model_type']}({winner['target']}, {winner['params']}) "
            f"val_IC={winner['val_ic']:+.5f}, val_net_Sharpe={winner['val_net_sharpe']:+.3f}",
            flush=True,
        )
        fold_winners.append(
            {
                "fold": fold.fold_id,
                "test_year": fold.test_year,
                "model_type": winner["model_type"],
                "target": winner["target"],
                "params": winner["params"],
                "val_ic": winner["val_ic"],
                "val_net_sharpe": winner["val_net_sharpe"],
            }
        )
        _, tp_win = cached_val_test_paths[(fold.fold_id, winner["ci"])]
        oos_model_dfs.append(pl.read_parquet(tp_win))

    df_oos_model = pl.concat(oos_model_dfs).sort(["dlycaldt", "permno"])
    oos_model_path = str(CACHE_DIR / "phase2_oos_model_preds_2005_2017.parquet")
    df_oos_model.write_parquet(oos_model_path)

    # Save calibrated factor baseline tables (2005-2017)
    oos_start = date(2005, 1, 1)
    oos_end = PHASE2_DEFAULT_END_DATE
    factor_paths: dict[str, str] = {}
    factor_ics: dict[str, float] = {}
    for fname, zcol in (("rev_5d", "z_rev_5d"), ("mom_12_2", "z_mom_12_2"), ("rev_mom", "z_rev_mom")):
        sub = df_can.filter(
            (pl.col("dlycaldt") >= date(2003, 1, 1)) & (pl.col("dlycaldt") <= oos_end)
        ).select([*_SEL_PRED_COLS, zcol]).rename({zcol: "z_std"})
        f_cal = calibrate_mu_causal(sub, target_type="y_rank").filter(pl.col("dlycaldt") >= oos_start)
        fp = str(tmp_dir / f"oos_factor_{fname}.parquet")
        f_cal.write_parquet(fp)
        factor_paths[fname] = fp
        _, factor_ics[fname] = compute_daily_rank_ic(f_cal, "z_std", "r_res", "can_open")

    # ---- Step 4b & 5: Parallel OOS 2005-2017 (Model + Factors + AUM Tiers + All Stresses) ----
    oos_tasks = [
        {"key": "model_25M", "sig_path": oos_model_path, "lam": chosen_lam, "rho": chosen_rho, "eval_start": oos_start.isoformat(), "eval_end": oos_end.isoformat(), "kwargs": {"aum": DEFAULT_AUM, "cost_mode": "quoted"}},
        {"key": "factor_rev_5d", "sig_path": factor_paths["rev_5d"], "lam": chosen_lam, "rho": chosen_rho, "eval_start": oos_start.isoformat(), "eval_end": oos_end.isoformat(), "kwargs": {"aum": DEFAULT_AUM, "cost_mode": "quoted"}},
        {"key": "factor_mom_12_2", "sig_path": factor_paths["mom_12_2"], "lam": chosen_lam, "rho": chosen_rho, "eval_start": oos_start.isoformat(), "eval_end": oos_end.isoformat(), "kwargs": {"aum": DEFAULT_AUM, "cost_mode": "quoted"}},
        {"key": "factor_rev_mom", "sig_path": factor_paths["rev_mom"], "lam": chosen_lam, "rho": chosen_rho, "eval_start": oos_start.isoformat(), "eval_end": oos_end.isoformat(), "kwargs": {"aum": DEFAULT_AUM, "cost_mode": "quoted"}},
        {"key": "aum_100M", "sig_path": oos_model_path, "lam": chosen_lam, "rho": chosen_rho, "eval_start": oos_start.isoformat(), "eval_end": oos_end.isoformat(), "kwargs": {"aum": 100_000_000.0, "cost_mode": "quoted"}},
        {"key": "aum_250M", "sig_path": oos_model_path, "lam": chosen_lam, "rho": chosen_rho, "eval_start": oos_start.isoformat(), "eval_end": oos_end.isoformat(), "kwargs": {"aum": 250_000_000.0, "cost_mode": "quoted"}},
        {"key": "stress_2x_costs", "sig_path": oos_model_path, "lam": chosen_lam, "rho": chosen_rho, "eval_start": oos_start.isoformat(), "eval_end": oos_end.isoformat(), "kwargs": {"aum": DEFAULT_AUM, "cost_mult": 2.0, "cost_mode": "quoted"}},
        {"key": "stress_cs_spread_costs", "sig_path": oos_model_path, "lam": chosen_lam, "rho": chosen_rho, "eval_start": oos_start.isoformat(), "eval_end": oos_end.isoformat(), "kwargs": {"aum": DEFAULT_AUM, "cost_mode": "cs_spread"}},
        {"key": "stress_eta_1.0", "sig_path": oos_model_path, "lam": chosen_lam, "rho": chosen_rho, "eval_start": oos_start.isoformat(), "eval_end": oos_end.isoformat(), "kwargs": {"aum": DEFAULT_AUM, "eta": 1.0, "cost_mode": "quoted"}},
        {"key": "stress_borrow_150bps", "sig_path": oos_model_path, "lam": chosen_lam, "rho": chosen_rho, "eval_start": oos_start.isoformat(), "eval_end": oos_end.isoformat(), "kwargs": {"aum": DEFAULT_AUM, "borrow_annual": 0.015, "cost_mode": "quoted"}},
        {"key": "stress_participation_1pct", "sig_path": oos_model_path, "lam": chosen_lam, "rho": chosen_rho, "eval_start": oos_start.isoformat(), "eval_end": oos_end.isoformat(), "kwargs": {"aum": DEFAULT_AUM, "participation": 0.01, "cost_mode": "quoted"}},
        {"key": "stress_delist_100pct", "sig_path": oos_model_path, "lam": chosen_lam, "rho": chosen_rho, "eval_start": oos_start.isoformat(), "eval_end": oos_end.isoformat(), "use_stress_clean": True, "kwargs": {"aum": DEFAULT_AUM, "cost_mode": "quoted"}},
    ]

    print(f"\n=== Parallel OOS 2005-2017 backtests ({len(oos_tasks)} runs on {MAX_WORKERS} workers) ===", flush=True)
    ts0 = time.perf_counter()
    with ProcessPoolExecutor(
        max_workers=MAX_WORKERS,
        initializer=_init_bt_worker,
        initargs=(str(CLEAN_CACHE), str(stress_clean_path)),
    ) as pool:
        oos_out = {k: (d, s) for k, d, s in pool.map(_worker_run_bt, oos_tasks)}
    print(f"Completed {len(oos_tasks)} OOS backtests in {time.perf_counter()-ts0:.1f}s", flush=True)

    bt_model_d, bt_model_s = oos_out["model_25M"]
    bt_bench_d, _ = oos_out["factor_rev_mom"]
    factor_results = {}
    for fname in ("rev_5d", "mom_12_2", "rev_mom"):
        _, fs = oos_out[f"factor_{fname}"]
        fs["mean_rank_ic"] = factor_ics[fname]
        factor_results[fname] = fs

    stress_results = {
        k: oos_out[k][1]
        for k in (
            "aum_100M",
            "aum_250M",
            "stress_2x_costs",
            "stress_cs_spread_costs",
            "stress_eta_1.0",
            "stress_borrow_150bps",
            "stress_participation_1pct",
            "stress_delist_100pct",
        )
    }

    ic_full_df, _ = compute_daily_rank_ic(df_oos_model, "z_std", label_col="r_res", mask_col="can_open")
    ic_top500_df = _eval_top500_ic(df_oos_model, pred_col="z_std")
    gates = evaluate_research_gates(
        ic_full_df=ic_full_df,
        ic_top500_df=ic_top500_df,
        bt_model_daily=bt_model_d,
        bt_model_summary=bt_model_s,
        bt_bench_daily=bt_bench_d,
        nw_lags=5,
        block_len=20,
        n_boot=2000,
    )

    report = {
        "spec_version": "v3.2.1",
        "oos_window": "2005-01-01..2017-12-31",
        "locked_test_untouched": True,
        "delist_reason_mode": audit_meta.get("delist_reason_mode", "dsf_v2_proxy"),
        "delist_reason_note": audit_meta.get("delist_reason_note", ""),
        "trial_count": logger.count,
        "quote_coverage_overall": quote_cov.get("overall_1993_2017"),
        "optimizer_params": opt_cal_info,
        "fold_winners": fold_winners,
        "model_25M": bt_model_s,
        "factors_25M": factor_results,
        "research_gates": gates,
        "aum_and_stresses": stress_results,
        "elapsed_seconds": round(time.perf_counter() - t_start, 2),
    }

    out_path = Path("docs/reports/phase2_report.json")
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    bt_model_d.write_parquet(str(CACHE_DIR / "phase2_oos_model_daily_2005_2017.parquet"))
    bt_bench_d.write_parquet(str(CACHE_DIR / "phase2_oos_revmom_daily_2005_2017.parquet"))

    print("\n=== MODEL & FACTORS (2005-2017, $25M, v3.2.1) ===", flush=True)
    for name, s in [("Model", bt_model_s), *[(f"Factor {k}", v) for k, v in factor_results.items()]]:
        d = s["diagnostics"]
        print(
            f"  {name:16s}: net_S={s['net_sharpe']:+.3f}, gross_S={s['gross_sharpe']:+.3f}, "
            f"to={s['ann_turnover']:.1f}x, dd={s['max_drawdown']:.2%}, vol={s['ann_vol']:.2%}, "
            f"inacc={d['n_optimal_inaccurate']}, infeas={d['n_infeasible']}, fail={d['n_failed']}",
            flush=True,
        )

    print("\n=== RESEARCH GATES ===", flush=True)
    for gk in ("gate_1_rank_ic", "gate_2_annual_consistency", "gate_3_top500_retention", "gate_4_cost_coverage", "gate_5_marginal_sharpe_bootstrap"):
        g = gates[gk]
        print(f"  {gk:34s}: {'PASS' if g['pass'] else 'FAIL'} | { {k:v for k,v in g.items() if k != 'annual_ic'} }", flush=True)
    print(f"  OVERALL: {'PASS' if gates['all_gates_passed'] else 'FAIL'}", flush=True)

    print("\n=== AUM TIERS & STRESSES ===", flush=True)
    for label, s in stress_results.items():
        d = s["diagnostics"]
        print(
            f"  {label:26s}: net_S={s['net_sharpe']:+.3f}, gross_S={s['gross_sharpe']:+.3f}, "
            f"to={s['ann_turnover']:.1f}x, dd={s['max_drawdown']:.2%}, vol={s['ann_vol']:.2%}, "
            f"inacc={d['n_optimal_inaccurate']}, infeas={d['n_infeasible']}, fail={d['n_failed']}",
            flush=True,
        )
    print(f"\nSaved {out_path} ({report['elapsed_seconds']}s, {logger.count} logged trials)", flush=True)


if __name__ == "__main__":
    run_full_phase2()
