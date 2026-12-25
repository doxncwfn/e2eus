"""Phase 2: 4-Way Orthogonal Data Ablation & HTB/Capacity Stress Runner (Dev OOS 2005-2017, <2018)."""

from __future__ import annotations

import argparse
import json
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path
from typing import Any

# NOTE: Do NOT force OMP_NUM_THREADS=1 globally here — LightGBM (n_jobs=8) uses OpenMP!
# _init_bt_worker sets BLAS/OMP=1 strictly inside Clarabel worker processes.

import numpy as np
import polars as pl

from e2eus.calibration import calibrate_mu_causal, standardize_z_daily
from e2eus.config import DEFAULT_AUM, PHASE2_DEFAULT_END_DATE
from e2eus.gates import evaluate_research_gates, moving_block_bootstrap_sharpe_delta_ci
from e2eus.loader import guard_phase2_dates
from e2eus.optimizer import DailyReturnMatrix, run_optimized_backtest
from e2eus.signals import (
    FEATURE_SETS,
    RIDGE_ALPHAS,
    TARGETS,
    TrialLogger,
    WalkForwardFold,
    build_walk_forward_folds,
    compute_daily_rank_ic,
    fit_and_predict_model,
    get_feature_matrix,
)

CACHE_DIR = Path("data/cache")
P15_PANEL_CACHE = CACHE_DIR / "phase1_5_panel_1992_2017.parquet"
P2_PANEL_CACHE = CACHE_DIR / "phase2_panel_1992_2017_v321.parquet"
CLEAN_CACHE = CACHE_DIR / "phase2_clean_aux_1992_2017_univ.parquet"
REVMOM_PREDS_CACHE = CACHE_DIR / "phase2_sig_tmp" / "oos_factor_rev_mom.parquet"
TMP_DIR = CACHE_DIR / "phase2_ablation_tmp"

TRIALS_LOG_PATH = Path("docs/reports/phase2_trials.jsonl")
REPORT_JSON_PATH = Path("docs/reports/phase2_orthogonal_ablation.json")
REPORT_MD_PATH = Path("docs/reports/phase2_orthogonal_ablation.md")

P2_ONLY_COLS = [
    "fwd_ret_5d",
    "label_censored",
    "label_delist_truncated",
    "label_exit_date",
    "label_gap_spanned",
    "label_rolled_forward",
    "label_status",
    "label_status_code",
    "label_unfilled",
    "r_res",
    "y_rank",
    "y_vol",
    "y_win",
    "z_mom_12_2",
    "z_rev_5d",
    "z_rev_mom",
]

FEATURE_SET_ORDER = ("ohlcv", "ohlcv_comp", "ohlcv_si", "ohlcv_comp_si")
FEATURE_SET_LABELS = {
    "ohlcv": "OHLCV",
    "ohlcv_comp": "OHLCV + Compustat",
    "ohlcv_si": "OHLCV + Short Interest",
    "ohlcv_comp_si": "OHLCV + Compustat + Short Interest",
}

# Lean LightGBM grid (4 configs x 2 targets = 8 configs/fold)
LGBM_ABLATION_GRID: tuple[dict[str, Any], ...] = (
    {"max_depth": 5, "learning_rate": 0.05, "min_child_samples": 200},
    {"max_depth": 5, "learning_rate": 0.05, "min_child_samples": 500},
    {"max_depth": 5, "learning_rate": 0.03, "min_child_samples": 200},
    {"max_depth": 3, "learning_rate": 0.05, "min_child_samples": 200},
)

LINEAR_COST_DECAY = 0.8
DEFAULT_LAM = 1.0
DEFAULT_RHO = 1.0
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
    "htb_shortint",
    "htb_shortint_top5",
    "has_shortint",
]

# Worker globals (avoid pickling large DataFrames on macOS spawn)
_W_CLEAN_AUX: pl.DataFrame | None = None
_W_RISK_MATRIX: DailyReturnMatrix | None = None


def _init_bt_worker(clean_path: str) -> None:
    global _W_CLEAN_AUX, _W_RISK_MATRIX
    warnings.filterwarnings("ignore", category=UserWarning)
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    _W_CLEAN_AUX = guard_phase2_dates(pl.read_parquet(clean_path), allow_locked_test=False)
    _W_RISK_MATRIX = DailyReturnMatrix(_W_CLEAN_AUX)


def _worker_run_bt(task: dict[str, Any]) -> tuple[str, pl.DataFrame, dict[str, Any]]:
    sig_df = guard_phase2_dates(pl.read_parquet(task["sig_path"]), allow_locked_test=False)
    assert _W_CLEAN_AUX is not None and _W_RISK_MATRIX is not None
    daily_df, summ, _ = run_optimized_backtest(
        df_sig=sig_df,
        df_clean_aux=_W_CLEAN_AUX,
        risk_matrix=_W_RISK_MATRIX,
        lam=float(task["lam"]),
        rho=float(task["rho"]),
        eval_start=date.fromisoformat(task["eval_start"]),
        eval_end=date.fromisoformat(task["eval_end"]),
        linear_cost_decay=float(task.get("linear_cost_decay", LINEAR_COST_DECAY)),
        htb_col=str(task.get("htb_col", "is_htb")),
        **task.get("kwargs", {}),
    )
    return task["key"], daily_df, summ


def _add_htb_shortint_top5(df: pl.DataFrame) -> pl.DataFrame:
    """Strictly causal top-5% SIR/DTC HTB flag on can_open (fallback to Phase 1 is_htb)."""
    cuts = (
        df.filter(pl.col("can_open") & (pl.col("has_shortint") == 1))
        .group_by("dlycaldt")
        .agg(
            pl.col("sir").quantile(0.95).alias("__sir_q95__"),
            pl.col("dtc").quantile(0.95).alias("__dtc_q95__"),
        )
    )
    fallback = pl.col("is_htb").fill_null(False)
    return (
        df.join(cuts, on="dlycaldt", how="left")
        .with_columns(
            pl.when(pl.col("has_shortint") == 1)
            .then(
                (
                    (pl.col("__sir_q95__").is_not_null() & (pl.col("sir") >= pl.col("__sir_q95__")))
                    | (pl.col("__dtc_q95__").is_not_null() & (pl.col("dtc") >= pl.col("__dtc_q95__")))
                ).fill_null(False)
            )
            .otherwise(fallback)
            .alias("htb_shortint_top5")
        )
        .drop(["__sir_q95__", "__dtc_q95__"])
    )


def _load_merged_panel() -> tuple[pl.DataFrame, pl.DataFrame]:
    t0 = time.perf_counter()
    p15 = guard_phase2_dates(pl.read_parquet(str(P15_PANEL_CACHE)), allow_locked_test=False)
    p2_sub = guard_phase2_dates(
        pl.read_parquet(str(P2_PANEL_CACHE), columns=["dlycaldt", "permno", *P2_ONLY_COLS]),
        allow_locked_test=False,
    )
    if len(p15) != len(p2_sub):
        raise ValueError(f"Row-count mismatch: p15={len(p15)} vs p2={len(p2_sub)}")

    merged = p15.join(p2_sub, on=["dlycaldt", "permno"], how="inner")
    if len(merged) != len(p15):
        raise ValueError(f"Inner join dropped rows: merged={len(merged)} vs p15={len(p15)}")

    # Hard < 2018-01-01 guards on both observation and label exit dates
    max_dt = merged["dlycaldt"].max()
    max_exit = merged.filter(pl.col("label_exit_date").is_not_null())["label_exit_date"].max()
    assert max_dt is not None and max_dt < date(2018, 1, 1), f"Locked date leaked: {max_dt}"
    assert max_exit is not None and max_exit < date(2018, 1, 1), f"Locked exit date leaked: {max_exit}"

    # Verify non-null r_res parity with p2_sub
    nn_p2 = int(p2_sub["r_res"].is_not_null().sum())
    nn_m = int(merged["r_res"].is_not_null().sum())
    if nn_p2 != nn_m:
        raise ValueError(f"r_res non-null mismatch after join: p2={nn_p2} vs merged={nn_m}")

    merged = _add_htb_shortint_top5(merged).sort(["dlycaldt", "permno"])
    clean_aux = guard_phase2_dates(pl.read_parquet(str(CLEAN_CACHE)), allow_locked_test=False)
    max_clean = clean_aux["dlycaldt"].max()
    assert max_clean is not None and max_clean < date(2018, 1, 1), f"Locked clean_aux date: {max_clean}"

    print(
        f"Loaded merged panel: {len(merged):,} rows, max_dt={max_dt}, max_exit={max_exit}, "
        f"clean_aux={len(clean_aux):,} rows ({time.perf_counter()-t0:.1f}s)",
        flush=True,
    )
    return merged, clean_aux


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


def _configs_for_model(model_type: str) -> list[tuple[str, dict[str, Any]]]:
    out: list[tuple[str, dict[str, Any]]] = []
    if model_type == "ridge":
        for target in TARGETS:
            for alpha in RIDGE_ALPHAS:
                out.append((target, {"alpha": float(alpha)}))
    elif model_type == "lgbm":
        for target in TARGETS:
            for p in LGBM_ABLATION_GRID:
                out.append((target, dict(p)))
    else:
        raise ValueError(model_type)
    return out


def _eval_top500_ic(df_oos: pl.DataFrame, pred_col: str = "z_std") -> pl.DataFrame:
    top500 = (
        df_oos.filter(pl.col("can_open"))
        .sort(["dlycaldt", "adv_20", "permno"], descending=[False, True, False])
        .with_columns(pl.col("permno").cum_count().over("dlycaldt").alias("__adv_r__"))
        .filter(pl.col("__adv_r__") <= 500)
    )
    ic_df, _ = compute_daily_rank_ic(top500, pred_col, label_col="r_res", mask_col="can_open")
    return ic_df


def _ensure_revmom_sig(df_can: pl.DataFrame) -> Path:
    """Ensure rev_mom signal parquet exists and carries is_htb, htb_shortint, htb_shortint_top5."""
    out_path = TMP_DIR / "oos_factor_rev_mom_ablation.parquet"
    sub = (
        df_can.filter((pl.col("dlycaldt") >= date(2003, 1, 1)) & (pl.col("dlycaldt") <= PHASE2_DEFAULT_END_DATE))
        .select([*_SEL_PRED_COLS, "z_rev_mom"])
        .rename({"z_rev_mom": "z_std"})
    )
    f_cal = calibrate_mu_causal(sub, target_type="y_rank").filter(pl.col("dlycaldt") >= date(2005, 1, 1))
    f_cal.write_parquet(str(out_path))
    return out_path


def _run_walk_forward_combo(
    model_type: str,
    featset: str,
    df_can: pl.DataFrame,
    all_dates: list[date],
    folds: list[WalkForwardFold],
    logger: TrialLogger,
    lam: float = DEFAULT_LAM,
    rho: float = DEFAULT_RHO,
) -> tuple[Path, list[dict[str, Any]]]:
    cols = FEATURE_SETS[featset]
    assert "has_shortint" not in cols
    impute_linear = model_type == "ridge"
    configs = _configs_for_model(model_type)

    oos_path = TMP_DIR / f"oos_{model_type}_{featset}.parquet"
    winners_path = TMP_DIR / f"wf_winners_{model_type}_{featset}.json"
    if oos_path.exists() and winners_path.exists():
        print(f"  [cache hit] {model_type}/{featset} -> {oos_path}", flush=True)
        return oos_path, json.loads(winners_path.read_text(encoding="utf-8"))

    t_combo = time.perf_counter()
    print(f"\n=== WF {model_type.upper()} | {featset} ({len(cols)} cols, {len(configs)} cfgs x {len(folds)} folds) ===", flush=True)

    # Pre-extract feature matrix once for df_can (strictly causal per-date imputation for Ridge, NaN preserved for LightGBM)
    tx0 = time.perf_counter()
    x_all = get_feature_matrix(df_can, cols=cols, impute_for_linear=impute_linear)
    dates_all = df_can["dlycaldt"].cast(pl.Date).to_numpy()
    exit_all = df_can["label_exit_date"].cast(pl.Date).to_numpy()
    # Convert polars Date nulls properly via boolean arrays
    exit_not_null = df_can["label_exit_date"].is_not_null().to_numpy()
    y_by_target = {t: np.asarray(df_can[t].fill_null(np.nan).to_numpy(), dtype=np.float64) for t in TARGETS}
    y_ok_by_target = {t: np.isfinite(y_by_target[t]) for t in TARGETS}
    meta_df = df_can.select(_SEL_PRED_COLS)
    print(f"  Feature matrix ready: shape={x_all.shape}, nan_frac={np.isnan(x_all).mean():.4f} ({time.perf_counter()-tx0:.1f}s)", flush=True)

    oos_dfs: list[pl.DataFrame] = []
    winners: list[dict[str, Any]] = []

    for fold in folds:
        tf0 = time.perf_counter()
        val_purge_dt = _purged_train_cutoff(all_dates, fold.val_start, purge_days=6)

        tr_end = min(fold.train_end, val_purge_dt)
        tr_base = (
            (dates_all >= np.datetime64(fold.train_start))
            & (dates_all <= np.datetime64(tr_end))
            & exit_not_null
            & (exit_all < np.datetime64(fold.val_start))
        )
        val_mask = (dates_all >= np.datetime64(fold.val_start)) & (dates_all <= np.datetime64(fold.val_end))
        test_mask = (dates_all >= np.datetime64(fold.test_start)) & (dates_all <= np.datetime64(fold.test_end))

        x_val = x_all[val_mask]
        x_test = x_all[test_mask]
        val_meta = meta_df.filter(pl.Series(val_mask))
        test_meta = meta_df.filter(pl.Series(test_mask))

        # Fit all configs on train, evaluate val Rank IC
        cands: list[dict[str, Any]] = []
        raw_vt: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        ridge_cache: dict[str, tuple[Any, ...]] = {}
        for ci, (target, params) in enumerate(configs):
            tr_mask = tr_base & y_ok_by_target[target]
            if model_type == "ridge":
                # Precompute train-only winsor+StandardScaler once per target per fold for speed (identical math)
                if target not in ridge_cache:
                    xt_raw = x_all[tr_mask]
                    lo_t = np.percentile(xt_raw, 0.5, axis=0)
                    hi_t = np.percentile(xt_raw, 99.5, axis=0)
                    lo_t = np.where(np.isfinite(lo_t), lo_t, 0.0)
                    hi_t = np.where(np.isfinite(hi_t), hi_t, 0.0)
                    xt_c = np.clip(xt_raw, lo_t, hi_t)
                    mu_t = np.mean(xt_c, axis=0)
                    sd_t = np.std(xt_c, axis=0)
                    sd_t = np.where(sd_t > 0.0, sd_t, 1.0)
                    ridge_cache[target] = (
                        (xt_c - mu_t) / sd_t,
                        (np.clip(x_val, lo_t, hi_t) - mu_t) / sd_t,
                        (np.clip(x_test, lo_t, hi_t) - mu_t) / sd_t,
                    )
                xt_s, xv_s, xte_s = ridge_cache[target]
                from sklearn.linear_model import Ridge as _Ridge

                _rm = _Ridge(alpha=float(params["alpha"]), random_state=42)
                _rm.fit(xt_s, y_by_target[target][tr_mask])
                p_val = _rm.predict(xv_s).astype(np.float64)
                p_test = _rm.predict(xte_s).astype(np.float64)
            else:
                p_val, p_test = fit_and_predict_model(
                    model_type,
                    params,
                    x_all[tr_mask],
                    y_by_target[target][tr_mask],
                    [x_val, x_test],
                )
            raw_vt[ci] = (p_val, p_test)
            val_pred_tmp = val_meta.select(["dlycaldt", "can_open", "r_res"]).with_columns(
                pl.Series("z_raw", p_val, dtype=pl.Float64)
            )
            _, val_ic = compute_daily_rank_ic(val_pred_tmp, "z_raw", label_col="r_res", mask_col="can_open")
            cands.append(
                {
                    "ci": ci,
                    "model_type": model_type,
                    "feature_set": featset,
                    "target": target,
                    "params": params,
                    "val_ic": val_ic,
                }
            )

        # Single highest validation Rank IC config per fold (deterministic tie-break by config index)
        winner = max(cands, key=lambda c: (c["val_ic"], -c["ci"]))
        win_ci = winner["ci"]
        for c in cands:
            is_win = c["ci"] == win_ci
            logger.log(
                {
                    "stage": "ablation_wf_selection",
                    "model_type": model_type,
                    "feature_set": featset,
                    "fold": fold.fold_id,
                    "test_year": fold.test_year,
                    "target": c["target"],
                    "params": c["params"],
                    "val_ic": c["val_ic"],
                    "selected": is_win,
                    "selection_rule": "max_val_rank_ic",
                    "lam": lam,
                    "rho": rho,
                    "linear_cost_decay": LINEAR_COST_DECAY,
                    "htb_col": "is_htb",
                }
            )

        p_val_w, p_test_w = raw_vt[win_ci]
        val_pred = val_meta.with_columns(pl.Series("z_raw", p_val_w, dtype=pl.Float64))
        test_pred = test_meta.with_columns(pl.Series("z_raw", p_test_w, dtype=pl.Float64))
        comb_t = pl.concat([
            standardize_z_daily(val_pred, "z_raw", "z_std"),
            standardize_z_daily(test_pred, "z_raw", "z_std"),
        ])
        test_cal = calibrate_mu_causal(comb_t, target_type=winner["target"]).filter(
            (pl.col("dlycaldt") >= fold.test_start) & (pl.col("dlycaldt") <= fold.test_end)
        )
        oos_dfs.append(test_cal)
        winners.append(
            {
                "fold": fold.fold_id,
                "test_year": fold.test_year,
                "target": winner["target"],
                "params": winner["params"],
                "val_ic": winner["val_ic"],
            }
        )
        print(
            f"  F{fold.fold_id:02d} ({fold.test_year}): win={winner['target']} {winner['params']} "
            f"val_IC={winner['val_ic']:+.5f} ({time.perf_counter()-tf0:.1f}s)",
            flush=True,
        )

    df_oos = guard_phase2_dates(pl.concat(oos_dfs).sort(["dlycaldt", "permno"]), allow_locked_test=False)
    df_oos.write_parquet(str(oos_path))
    winners_path.write_text(json.dumps(winners, indent=2) + "\n", encoding="utf-8")

    _, oos_ic = compute_daily_rank_ic(df_oos, "z_std", label_col="r_res", mask_col="can_open")
    print(f"  DONE {model_type}/{featset}: OOS IC={oos_ic:+.5f}, elapsed={time.perf_counter()-t_combo:.1f}s", flush=True)
    return oos_path, winners


def _subperiod_sharpe(daily_df: pl.DataFrame, y0: int, y1: int) -> float:
    sub = daily_df.filter((pl.col("dlycaldt").dt.year() >= y0) & (pl.col("dlycaldt").dt.year() <= y1))
    r = sub["net_ret"].to_numpy()
    if len(r) < 2:
        return 0.0
    sd = float(np.std(r, ddof=1))
    return float(np.mean(r) / sd * np.sqrt(252.0)) if sd > 1e-12 else 0.0


def _avg_holding_days(daily_df: pl.DataFrame) -> float:
    mean_to = float(daily_df["turnover"].mean())
    avg_gross = float(daily_df["gross_leverage"].mean())
    return (2.0 * avg_gross / mean_to) if mean_to > 1e-12 else float("inf")


def _fmt_pct(v: float, nd: int = 1) -> str:
    return f"{v * 100:.{nd}f}%"


def _check_fold0_opt_params(
    df_can: pl.DataFrame,
    all_dates: list[date],
    logger: TrialLogger,
) -> dict[str, tuple[float, float]]:
    """Verify (lam=1.0, rho=1.0) on Fold 0 val (2003-2004) for each feature set."""
    fold0 = build_walk_forward_folds(2005, 2017)[0]
    val_purge_dt = _purged_train_cutoff(all_dates, fold0.val_start, purge_days=6)
    seed_purge_dt = _purged_train_cutoff(all_dates, fold0.seed_val_start, purge_days=6)
    seed_tr_end = min(date(fold0.seed_val_start.year - 1, 12, 31), seed_purge_dt)
    tr_end = min(fold0.train_end, val_purge_dt)

    dates_all = df_can["dlycaldt"].cast(pl.Date).to_numpy()
    exit_all = df_can["label_exit_date"].cast(pl.Date).to_numpy()
    exit_nn = df_can["label_exit_date"].is_not_null().to_numpy()
    y_rank = np.asarray(df_can["y_rank"].fill_null(np.nan).to_numpy(), dtype=np.float64)
    y_ok = np.isfinite(y_rank)
    tr_mask = (dates_all >= np.datetime64(fold0.train_start)) & (dates_all <= np.datetime64(tr_end)) & exit_nn & (exit_all < np.datetime64(fold0.val_start)) & y_ok
    val_mask = (dates_all >= np.datetime64(fold0.val_start)) & (dates_all <= np.datetime64(fold0.val_end))
    seed_tr_mask = (dates_all >= np.datetime64(fold0.train_start)) & (dates_all <= np.datetime64(seed_tr_end)) & exit_nn & (exit_all < np.datetime64(fold0.seed_val_start)) & y_ok
    seed_ev_mask = (dates_all >= np.datetime64(fold0.seed_val_start)) & (dates_all <= np.datetime64(fold0.train_end))

    meta_df = df_can.select(_SEL_PRED_COLS)
    check_tasks: list[dict[str, Any]] = []
    for fs in FEATURE_SET_ORDER:
        x_all = get_feature_matrix(df_can, cols=FEATURE_SETS[fs], impute_for_linear=True)
        p_val = fit_and_predict_model("ridge", {"alpha": 1e4}, x_all[tr_mask], y_rank[tr_mask], [x_all[val_mask]])[0]
        p_seed = fit_and_predict_model("ridge", {"alpha": 1e4}, x_all[seed_tr_mask], y_rank[seed_tr_mask], [x_all[seed_ev_mask]])[0]
        comb = pl.concat([
            standardize_z_daily(meta_df.filter(pl.Series(seed_ev_mask)).with_columns(pl.Series("z_raw", p_seed)), "z_raw", "z_std"),
            standardize_z_daily(meta_df.filter(pl.Series(val_mask)).with_columns(pl.Series("z_raw", p_val)), "z_raw", "z_std"),
        ])
        val_cal = calibrate_mu_causal(comb, target_type="y_rank").filter(
            (pl.col("dlycaldt") >= fold0.val_start) & (pl.col("dlycaldt") <= fold0.val_end)
        )
        vp = str(TMP_DIR / f"f0_optcheck_{fs}.parquet")
        val_cal.write_parquet(vp)
        check_tasks.append({
            "key": fs,
            "sig_path": vp,
            "lam": DEFAULT_LAM,
            "rho": DEFAULT_RHO,
            "eval_start": fold0.val_start.isoformat(),
            "eval_end": fold0.val_end.isoformat(),
            "htb_col": "is_htb",
            "linear_cost_decay": LINEAR_COST_DECAY,
            "kwargs": {"cost_mode": "quoted"},
        })

    print("\n=== Fold 0 Validation Optimizer Check (lam=1.0, rho=1.0, v3.3, is_htb) ===", flush=True)
    with ProcessPoolExecutor(max_workers=4, initializer=_init_bt_worker, initargs=(str(CLEAN_CACHE),)) as pool:
        res = {k: s for k, _, s in pool.map(_worker_run_bt, check_tasks)}

    chosen: dict[str, tuple[float, float]] = {}
    for fs in FEATURE_SET_ORDER:
        s = res[fs]
        d = s["diagnostics"]
        print(
            f"  {fs:14s}: vol={d['mean_ex_ante_vol']:.4f}, max|X'w|={d['max_factor_exp']:.5f}, "
            f"val_S={s['net_sharpe']:+.3f}, inacc={d['n_optimal_inaccurate']}, infeas={d['n_infeasible']}, fail={d['n_failed']}",
            flush=True,
        )
        logger.log({
            "stage": "ablation_fold0_opt_check",
            "feature_set": fs,
            "lam": DEFAULT_LAM,
            "rho": DEFAULT_RHO,
            "linear_cost_decay": LINEAR_COST_DECAY,
            "htb_col": "is_htb",
            "mean_ex_ante_vol": d["mean_ex_ante_vol"],
            "max_factor_exp": d["max_factor_exp"],
            "val_net_sharpe": s["net_sharpe"],
            "n_optimal_inaccurate": d["n_optimal_inaccurate"],
            "n_infeasible": d["n_infeasible"],
            "n_failed": d["n_failed"],
        })
        chosen[fs] = (DEFAULT_LAM, DEFAULT_RHO)

        # If vol > 5% or max|X'w| > 0.02, sweep {0.5, 1.0, 2.0, 5.0} / higher rho strictly on Fold 0 val
        if d["mean_ex_ante_vol"] > 0.05 or d["max_factor_exp"] > 0.02:
            print(f"  [!] {fs} exceeded threshold on Fold 0 val — sweeping lam/rho ...", flush=True)
            cand_lams = (0.5, 1.0, 2.0, 5.0)
            cand_rho = 10.0 if d["max_factor_exp"] > 0.02 else DEFAULT_RHO
            vp = str(TMP_DIR / f"f0_optcheck_{fs}.parquet")
            sw_tasks = [
                {
                    "key": f"{fs}_l{l}_r{cand_rho}",
                    "sig_path": vp,
                    "lam": l,
                    "rho": cand_rho,
                    "eval_start": fold0.val_start.isoformat(),
                    "eval_end": fold0.val_end.isoformat(),
                    "htb_col": "is_htb",
                    "linear_cost_decay": LINEAR_COST_DECAY,
                    "kwargs": {"cost_mode": "quoted"},
                }
                for l in cand_lams
            ]
            with ProcessPoolExecutor(max_workers=4, initializer=_init_bt_worker, initargs=(str(CLEAN_CACHE),)) as pool:
                sw_res = {k: s for k, _, s in pool.map(_worker_run_bt, sw_tasks)}
            best_pair = (DEFAULT_LAM, cand_rho)
            best_dist = 1e9
            for l in cand_lams:
                sr = sw_res[f"{fs}_l{l}_r{cand_rho}"]
                dr = sr["diagnostics"]
                logger.log({
                    "stage": "ablation_fold0_opt_sweep",
                    "feature_set": fs,
                    "lam": l,
                    "rho": cand_rho,
                    "linear_cost_decay": LINEAR_COST_DECAY,
                    "htb_col": "is_htb",
                    "mean_ex_ante_vol": dr["mean_ex_ante_vol"],
                    "max_factor_exp": dr["max_factor_exp"],
                    "val_net_sharpe": sr["net_sharpe"],
                })
                if dr["mean_ex_ante_vol"] <= 0.05 and abs(0.05 - dr["mean_ex_ante_vol"]) < best_dist:
                    best_dist = abs(0.05 - dr["mean_ex_ante_vol"])
                    best_pair = (l, cand_rho)
            chosen[fs] = best_pair
            print(f"  -> {fs} selected lam={best_pair[0]}, rho={best_pair[1]}", flush=True)
    return chosen


def _write_markdown_report(report: dict[str, Any]) -> None:
    lines: list[str] = []
    lines.append("# Phase 2: 4-Way Orthogonal Data Ablation (`2005–2017` Dev OOS)")
    lines.append("")
    lines.append(f"- **Window:** `2005-01-01..2017-12-31` (`allow_locked_test=False`, zero rows `>= 2018-01-01`).")
    lines.append(f"- **Spec:** `v3.2.1` quoted half-spread costs + `v3.3` optimizer (`linear_cost_decay=0.8`), `$25M` AUM primary, Clarabel conic solver.")
    lines.append(f"- **Isolation:** Phase 1 `is_htb` for all 4-way ablation runs; `has_shortint` excluded from all model features; LightGBM native `NaN`, Ridge strictly causal same-date `can_open` median (and `0.0` on `gr_*`).")
    lines.append(f"- **Cumulative trial count (`docs/reports/phase2_trials.jsonl`):** `{report['total_trials_cumulative']}` (started at `{report['trials_before']}`).")
    lines.append(f"- **Benchmark (`rev_mom` `$25M`, `is_htb`, `v3.3`):** Net Sharpe `{report['rev_mom']['net_sharpe']:+.3f}`, Gross Sharpe `{report['rev_mom']['gross_sharpe']:+.3f}`, 2W TO `{report['rev_mom']['ann_turnover']:.1f}x`.")
    lines.append("")
    lines.append("## 1. 4-Way Ablation Table (`2005–2017` Dev OOS, `$25M`, Phase 1 `is_htb`)")
    lines.append("")
    lines.append("| Model | Feature Set | #Cols | Rank IC | NW t | %Pos Yr | Top500 Ret | 2W TO | Grs/TO (bps) | Cost/TO (bps) | Cov | Net S | Net S 13–17 | Max DD | ΔS vs rev_mom [95% CI] | ΔS vs OHLCV [95% CI] | Solver (Opt/Inacc/Infeas/Fail) | Gates |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|")
    for r in report["ablation_rows"]:
        g = r["gates"]
        d = r["summary"]["diagnostics"]
        b_rm = g["gate_5_marginal_sharpe_bootstrap"]
        b_oh = r["delta_vs_ohlcv_bootstrap"]
        g_str = "PASS" if g["all_gates_passed"] else "FAIL"
        g_detail = "".join("P" if g[k]["pass"] else "F" for k in (
            "gate_1_rank_ic",
            "gate_2_annual_consistency",
            "gate_3_top500_retention",
            "gate_4_cost_coverage",
            "gate_5_marginal_sharpe_bootstrap",
        ))
        lines.append(
            f"| {r['model_type'].upper()} | {FEATURE_SET_LABELS[r['feature_set']]} | {r['n_features']} "
            f"| {g['gate_1_rank_ic']['mean_daily_rank_ic']:+.5f} | {g['gate_1_rank_ic']['newey_west_t']:.2f} "
            f"| {_fmt_pct(g['gate_2_annual_consistency']['positive_year_frac'], 0)} "
            f"| {_fmt_pct(g['gate_3_top500_retention']['retention_ratio'], 1)} "
            f"| {r['summary']['ann_turnover']:.1f}x "
            f"| {r['summary']['gross_per_unit_traded']*1e4:.2f} | {r['summary']['cost_per_unit_traded']*1e4:.2f} "
            f"| {g['gate_4_cost_coverage']['coverage_ratio']:.2f}x "
            f"| {r['summary']['net_sharpe']:+.3f} | {r['net_sharpe_2013_2017']:+.3f} "
            f"| {_fmt_pct(r['summary']['max_drawdown'], 2)} "
            f"| {b_rm['sharpe_delta']:+.3f} [{b_rm['ci_95_low']:+.3f}, {b_rm['ci_95_high']:+.3f}] "
            f"| {b_oh['point']:+.3f} [{b_oh['ci_low']:+.3f}, {b_oh['ci_high']:+.3f}] "
            f"| {d['n_optimal']}/{d['n_optimal_inaccurate']}/{d['n_infeasible']}/{d['n_failed']} "
            f"| **{g_str}** ({g_detail}) |"
        )
    lines.append("")
    lines.append("## 2. Research Gate Verdict by Feature Set")
    lines.append("")
    for fs in FEATURE_SET_ORDER:
        v = report["verdict_by_feature_set"][fs]
        lines.append(f"- **{FEATURE_SET_LABELS[fs]}:** **{v['verdict']}** (best model: `{v['best_model'].upper()}`, Net Sharpe `{v['best_net_sharpe']:+.3f}`, gates `{v['gate_summary']}`).")
    lines.append("")
    bm = report["best_combo"]
    lines.append(f"## 3. HTB Sensitivity & Capacity/Cost Stress (`{bm['model_type'].upper()}`, `{FEATURE_SET_LABELS[bm['feature_set']]}`)")
    lines.append("")
    lines.append("| Scenario | HTB Screen | AUM | Cost/Borrow | Net S | Net S 13–17 | Grs S | 2W TO | HoldD | Vol | Max DD | Cov | Solver (Opt/Inacc/Infeas/Fail) |")
    lines.append("|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for s in report["stress_rows"]:
        sm = s["summary"]
        d = sm["diagnostics"]
        cov = (sm["gross_per_unit_traded"] / sm["cost_per_unit_traded"]) if sm["cost_per_unit_traded"] > 1e-12 else 0.0
        lines.append(
            f"| {s['label']} | `{s['htb_col']}` | ${s['aum']/1e6:.0f}M | {s['cost_borrow_note']} "
            f"| {sm['net_sharpe']:+.3f} | {s['net_sharpe_2013_2017']:+.3f} | {sm['gross_sharpe']:+.3f} "
            f"| {sm['ann_turnover']:.1f}x | {s['avg_holding_days']:.2f} "
            f"| {_fmt_pct(sm['ann_vol'], 2)} | {_fmt_pct(sm['max_drawdown'], 2)} | {cov:.2f}x "
            f"| {d['n_optimal']}/{d['n_optimal_inaccurate']}/{d['n_infeasible']}/{d['n_failed']} |"
        )
    lines.append("")
    lines.append(f"Elapsed: `{report['elapsed_seconds']:.1f}s`. Locked One-Shot Test (`2018–2023`) and Vault (`2024–2025`) remain **untouched**.")
    REPORT_MD_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _load_or_check_fold0_opt_params(
    df_can: pl.DataFrame,
    all_dates: list[date],
    logger: TrialLogger,
) -> dict[str, tuple[float, float]]:
    cache_path = TMP_DIR / "fold0_chosen_opt.json"
    if cache_path.exists():
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        print(f"\nLoaded cached Fold 0 opt params from {cache_path}: {raw}", flush=True)
        return {k: (float(v[0]), float(v[1])) for k, v in raw.items()}
    chosen = _check_fold0_opt_params(df_can, all_dates, logger)
    cache_path.write_text(json.dumps({k: [v[0], v[1]] for k, v in chosen.items()}, indent=2) + "\n", encoding="utf-8")
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["ridge", "lgbm"], choices=["ridge", "lgbm"])
    args = parser.parse_args()

    t_start = time.perf_counter()
    warnings.filterwarnings("ignore", category=UserWarning)
    TMP_DIR.mkdir(parents=True, exist_ok=True)

    logger = TrialLogger(TRIALS_LOG_PATH, resume=True)
    trials_before = logger.count
    print(f"TrialLogger resumed at trial_id={trials_before} ({TRIALS_LOG_PATH})", flush=True)

    df_panel, _ = _load_merged_panel()
    df_can = df_panel.filter(pl.col("can_open"))
    all_dates = sorted(df_panel["dlycaldt"].unique().to_list())
    folds = build_walk_forward_folds(2005, 2017)

    # Check (or reuse cached) Fold 0 optimizer params for all 4 feature sets
    chosen_opt = _load_or_check_fold0_opt_params(df_can, all_dates, logger)

    # Prepare rev_mom benchmark signal with htb_shortint / htb_shortint_top5
    revmom_path = _ensure_revmom_sig(df_can)

    # Run walk-forward for all 8 (model x feature_set) combos
    oos_paths: dict[tuple[str, str], Path] = {}
    wf_winners: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for mtype in args.models:
        for fs in FEATURE_SET_ORDER:
            lam_fs, rho_fs = chosen_opt[fs]
            op, wn = _run_walk_forward_combo(
                model_type=mtype,
                featset=fs,
                df_can=df_can,
                all_dates=all_dates,
                folds=folds,
                logger=logger,
                lam=lam_fs,
                rho=rho_fs,
            )
            oos_paths[(mtype, fs)] = op
            wf_winners[(mtype, fs)] = wn

    # Step 2b: Parallel OOS 2005-2017 backtests (8 ablation + rev_mom) under identical Phase 1 is_htb
    oos_start = date(2005, 1, 1)
    oos_end = PHASE2_DEFAULT_END_DATE
    bt_tasks: list[dict[str, Any]] = [
        {
            "key": "rev_mom",
            "sig_path": str(revmom_path),
            "lam": DEFAULT_LAM,
            "rho": DEFAULT_RHO,
            "eval_start": oos_start.isoformat(),
            "eval_end": oos_end.isoformat(),
            "htb_col": "is_htb",
            "linear_cost_decay": LINEAR_COST_DECAY,
            "kwargs": {"aum": DEFAULT_AUM, "cost_mode": "quoted"},
        }
    ]
    for mtype in args.models:
        for fs in FEATURE_SET_ORDER:
            lam_fs, rho_fs = chosen_opt[fs]
            bt_tasks.append(
                {
                    "key": f"{mtype}__{fs}",
                    "sig_path": str(oos_paths[(mtype, fs)]),
                    "lam": lam_fs,
                    "rho": rho_fs,
                    "eval_start": oos_start.isoformat(),
                    "eval_end": oos_end.isoformat(),
                    "htb_col": "is_htb",
                    "linear_cost_decay": LINEAR_COST_DECAY,
                    "kwargs": {"aum": DEFAULT_AUM, "cost_mode": "quoted"},
                }
            )

    print(f"\n=== Running {len(bt_tasks)} OOS 2005-2017 ablation backtests ({MAX_WORKERS} workers) ===", flush=True)
    tb0 = time.perf_counter()
    with ProcessPoolExecutor(
        max_workers=min(MAX_WORKERS, len(bt_tasks)),
        initializer=_init_bt_worker,
        initargs=(str(CLEAN_CACHE),),
    ) as pool:
        bt_out = {k: (d, s) for k, d, s in pool.map(_worker_run_bt, bt_tasks)}
    print(f"OOS ablation backtests done in {time.perf_counter()-tb0:.1f}s", flush=True)

    bt_rm_d, bt_rm_s = bt_out["rev_mom"]
    ablation_rows: list[dict[str, Any]] = []
    daily_by_key: dict[str, pl.DataFrame] = {"rev_mom": bt_rm_d}

    for mtype in args.models:
        ohlcv_daily = bt_out[f"{mtype}__ohlcv"][0]
        for fs in FEATURE_SET_ORDER:
            key = f"{mtype}__{fs}"
            d_df, s_dict = bt_out[key]
            daily_by_key[key] = d_df
            df_oos = guard_phase2_dates(pl.read_parquet(str(oos_paths[(mtype, fs)])), allow_locked_test=False)
            ic_full_df, _ = compute_daily_rank_ic(df_oos, "z_std", label_col="r_res", mask_col="can_open")
            ic_top500_df = _eval_top500_ic(df_oos, pred_col="z_std")
            gates = evaluate_research_gates(
                ic_full_df=ic_full_df,
                ic_top500_df=ic_top500_df,
                bt_model_daily=d_df,
                bt_model_summary=s_dict,
                bt_bench_daily=bt_rm_d,
                nw_lags=5,
                block_len=20,
                n_boot=2000,
            )
            # Paired block bootstrap delta vs same-model OHLCV baseline
            if fs == "ohlcv":
                delta_ohlcv = {"point": 0.0, "ci_low": 0.0, "ci_high": 0.0}
            else:
                j_oh = (
                    d_df.select(["dlycaldt", pl.col("net_ret").alias("r_m")])
                    .join(ohlcv_daily.select(["dlycaldt", pl.col("net_ret").alias("r_o")]), on="dlycaldt", how="inner")
                    .sort("dlycaldt")
                )
                delta_ohlcv = moving_block_bootstrap_sharpe_delta_ci(
                    j_oh["r_m"].to_numpy(), j_oh["r_o"].to_numpy(), block_len=20, n_boot=2000, seed=42
                )

            ns_13_17 = _subperiod_sharpe(d_df, 2013, 2017)
            lam_fs, rho_fs = chosen_opt[fs]
            logger.log({
                "stage": "ablation_oos_summary",
                "model_type": mtype,
                "feature_set": fs,
                "n_features": len(FEATURE_SETS[fs]),
                "lam": lam_fs,
                "rho": rho_fs,
                "linear_cost_decay": LINEAR_COST_DECAY,
                "htb_col": "is_htb",
                "aum": DEFAULT_AUM,
                "mean_daily_rank_ic": gates["gate_1_rank_ic"]["mean_daily_rank_ic"],
                "newey_west_t": gates["gate_1_rank_ic"]["newey_west_t"],
                "net_sharpe": s_dict["net_sharpe"],
                "gross_sharpe": s_dict["gross_sharpe"],
                "net_sharpe_2013_2017": ns_13_17,
                "ann_turnover": s_dict["ann_turnover"],
                "max_drawdown": s_dict["max_drawdown"],
                "all_gates_passed": gates["all_gates_passed"],
                "n_infeasible": s_dict["diagnostics"]["n_infeasible"],
                "n_failed": s_dict["diagnostics"]["n_failed"],
            })
            ablation_rows.append(
                {
                    "model_type": mtype,
                    "feature_set": fs,
                    "n_features": len(FEATURE_SETS[fs]),
                    "lam": lam_fs,
                    "rho": rho_fs,
                    "summary": s_dict,
                    "net_sharpe_2013_2017": ns_13_17,
                    "avg_holding_days": _avg_holding_days(d_df),
                    "gates": gates,
                    "delta_vs_ohlcv_bootstrap": delta_ohlcv,
                    "fold_winners": wf_winners[(mtype, fs)],
                }
            )

    # Determine best feature set & winning (model, feature_set)
    verdict_by_fs: dict[str, dict[str, Any]] = {}
    for fs in FEATURE_SET_ORDER:
        sub = [r for r in ablation_rows if r["feature_set"] == fs]
        best_r = max(sub, key=lambda r: (int(r["gates"]["all_gates_passed"]), r["summary"]["net_sharpe"]))
        g = best_r["gates"]
        g_sum = "".join("P" if g[k]["pass"] else "F" for k in (
            "gate_1_rank_ic",
            "gate_2_annual_consistency",
            "gate_3_top500_retention",
            "gate_4_cost_coverage",
            "gate_5_marginal_sharpe_bootstrap",
        ))
        verdict_by_fs[fs] = {
            "verdict": "PASS" if g["all_gates_passed"] else "FAIL",
            "best_model": best_r["model_type"],
            "best_net_sharpe": best_r["summary"]["net_sharpe"],
            "gate_summary": g_sum,
        }

    best_row = max(ablation_rows, key=lambda r: (int(r["gates"]["all_gates_passed"]), r["summary"]["net_sharpe"]))
    best_mtype = best_row["model_type"]
    best_fs = best_row["feature_set"]
    best_sig_path = str(oos_paths[(best_mtype, best_fs)])
    best_lam, best_rho = chosen_opt[best_fs]
    print(
        f"\n=== BEST COMBO: {best_mtype.upper()} | {best_fs} "
        f"(Net S={best_row['summary']['net_sharpe']:+.3f}, gates={best_row['gates']['all_gates_passed']}) ===",
        flush=True,
    )

    # Step 3: Dedicated HTB & Capacity/Cost Stress Tests on BEST combo only
    stress_specs = [
        ("htb_shortint_top10", "HTB top-10% SIR/DTC", "htb_shortint", DEFAULT_AUM, "1x / 50 bps", {}),
        ("htb_shortint_top5", "HTB top-5% SIR/DTC", "htb_shortint_top5", DEFAULT_AUM, "1x / 50 bps", {}),
        ("aum_100M", "Capacity $100M", "is_htb", 100_000_000.0, "1x / 50 bps", {"aum": 100_000_000.0}),
        ("aum_250M", "Capacity $250M", "is_htb", 250_000_000.0, "1x / 50 bps", {"aum": 250_000_000.0}),
        ("stress_2x_costs", "2x Transaction Costs", "is_htb", DEFAULT_AUM, "2x / 50 bps", {"cost_mult": 2.0}),
        ("stress_borrow_150bps", "150 bps Borrow", "is_htb", DEFAULT_AUM, "1x / 150 bps", {"borrow_annual": 0.015}),
    ]
    stress_tasks = [
        {
            "key": skey,
            "sig_path": best_sig_path,
            "lam": best_lam,
            "rho": best_rho,
            "eval_start": oos_start.isoformat(),
            "eval_end": oos_end.isoformat(),
            "htb_col": htb_c,
            "linear_cost_decay": LINEAR_COST_DECAY,
            "kwargs": {"cost_mode": "quoted", **({"aum": DEFAULT_AUM} if "aum" not in kw else {}), **kw},
        }
        for skey, _, htb_c, _, _, kw in stress_specs
    ]
    print(f"\n=== Running {len(stress_tasks)} HTB & capacity stress backtests ({MAX_WORKERS} workers) ===", flush=True)
    ts0 = time.perf_counter()
    with ProcessPoolExecutor(
        max_workers=min(MAX_WORKERS, len(stress_tasks)),
        initializer=_init_bt_worker,
        initargs=(str(CLEAN_CACHE),),
    ) as pool:
        stress_out = {k: (d, s) for k, d, s in pool.map(_worker_run_bt, stress_tasks)}
    print(f"Stress backtests done in {time.perf_counter()-ts0:.1f}s", flush=True)

    stress_rows: list[dict[str, Any]] = [
        {
            "key": "primary",
            "label": "Primary (Phase 1 is_htb)",
            "htb_col": "is_htb",
            "aum": DEFAULT_AUM,
            "cost_borrow_note": "1x / 50 bps",
            "summary": best_row["summary"],
            "net_sharpe_2013_2017": best_row["net_sharpe_2013_2017"],
            "avg_holding_days": best_row["avg_holding_days"],
        }
    ]
    for skey, slabel, htb_c, aum_v, note, _ in stress_specs:
        d_df, s_dict = stress_out[skey]
        ns_13_17 = _subperiod_sharpe(d_df, 2013, 2017)
        hold_d = _avg_holding_days(d_df)
        logger.log({
            "stage": "ablation_htb_capacity_stress",
            "scenario": skey,
            "model_type": best_mtype,
            "feature_set": best_fs,
            "htb_col": htb_c,
            "aum": aum_v,
            "cost_borrow_note": note,
            "linear_cost_decay": LINEAR_COST_DECAY,
            "net_sharpe": s_dict["net_sharpe"],
            "gross_sharpe": s_dict["gross_sharpe"],
            "net_sharpe_2013_2017": ns_13_17,
            "ann_turnover": s_dict["ann_turnover"],
            "max_drawdown": s_dict["max_drawdown"],
            "n_infeasible": s_dict["diagnostics"]["n_infeasible"],
            "n_failed": s_dict["diagnostics"]["n_failed"],
        })
        stress_rows.append(
            {
                "key": skey,
                "label": slabel,
                "htb_col": htb_c,
                "aum": aum_v,
                "cost_borrow_note": note,
                "summary": s_dict,
                "net_sharpe_2013_2017": ns_13_17,
                "avg_holding_days": hold_d,
            }
        )

    report = {
        "spec_version": "v3.3 (v3.2.1 quoted costs)",
        "oos_window": "2005-01-01..2017-12-31",
        "locked_test_untouched": True,
        "has_shortint_excluded": True,
        "linear_cost_decay": LINEAR_COST_DECAY,
        "chosen_opt_params": {k: {"lam": v[0], "rho": v[1]} for k, v in chosen_opt.items()},
        "trials_before": trials_before,
        "total_trials_cumulative": logger.count,
        "rev_mom": bt_rm_s,
        "ablation_rows": ablation_rows,
        "verdict_by_feature_set": verdict_by_fs,
        "best_combo": {"model_type": best_mtype, "feature_set": best_fs},
        "stress_rows": stress_rows,
        "elapsed_seconds": round(time.perf_counter() - t_start, 2),
    }

    REPORT_JSON_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _write_markdown_report(report)

    print(f"\n=== PHASE 2 ORTHOGONAL ABLATION COMPLETE ({report['elapsed_seconds']:.1f}s) ===", flush=True)
    print(f"Trials logged: {trials_before} -> {logger.count}", flush=True)
    print(f"Report: {REPORT_MD_PATH} & {REPORT_JSON_PATH}", flush=True)
    for r in ablation_rows:
        g = r["gates"]
        print(
            f"  {r['model_type']:5s} {r['feature_set']:14s}: IC={g['gate_1_rank_ic']['mean_daily_rank_ic']:+.5f} "
            f"(t={g['gate_1_rank_ic']['newey_west_t']:.2f}) | NetS={r['summary']['net_sharpe']:+.3f} "
            f"| 13-17={r['net_sharpe_2013_2017']:+.3f} | {'PASS' if g['all_gates_passed'] else 'FAIL'}",
            flush=True,
        )
    print("\n=== HTB & CAPACITY STRESS ===", flush=True)
    for s in stress_rows:
        sm = s["summary"]
        print(
            f"  {s['label']:26s} ({s['htb_col']:17s}): NetS={sm['net_sharpe']:+.3f}, "
            f"13-17={s['net_sharpe_2013_2017']:+.3f}, TO={sm['ann_turnover']:.1f}x, DD={sm['max_drawdown']:.2%}",
            flush=True,
        )


if __name__ == "__main__":
    main()
