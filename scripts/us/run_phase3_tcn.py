"""Phase 3: Dilated Causal TCN + Static Fusion Walk-Forward & Blend Ablation (2005-2017 Dev OOS, <2018)."""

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
import torch
from scipy.stats import pearsonr, spearmanr

from e2eus.calibration import calibrate_mu_causal, standardize_z_daily
from e2eus.config import DEFAULT_AUM, PHASE2_DEFAULT_END_DATE
from e2eus.gates import moving_block_bootstrap_sharpe_delta_ci, newey_west_t_stat
from e2eus.loader import guard_phase2_dates
from e2eus.optimizer import DailyReturnMatrix, run_optimized_backtest
from e2eus.signals import (
    TrialLogger,
    WalkForwardFold,
    build_walk_forward_folds,
    compute_daily_rank_ic,
    get_feature_matrix,
)
from e2eus.tcn import (
    TCN_SEQ_COLS,
    TCN_SEQ_LEN,
    TCN_STATIC_COLS,
    CausalSequenceStore,
    DilatedCausalTCNFusion,
    StaticScaler,
    cross_sectional_ic_loss,
    standardize_np_by_slices,
)

CACHE_DIR = Path("data/cache")
P15_PANEL_CACHE = CACHE_DIR / "phase1_5_panel_1992_2017.parquet"
P2_PANEL_CACHE = CACHE_DIR / "phase2_panel_1992_2017_v321.parquet"
CLEAN_CACHE = CACHE_DIR / "phase2_clean_aux_1992_2017_univ.parquet"
LGBM_FIX1_PATH = CACHE_DIR / "phase2_ablation_tmp" / "oos_lgbm_ohlcv_comp_si_fix1.parquet"
P2_FREEZE_DAILY_PATH = Path("docs/reports/artifacts/phase2_freeze/daily_pnl.parquet")
FF5_PATH = Path("/Users/doxncwfn/Quant/data/ff5.csv")
TRIALS_LOG_PATH = Path("docs/reports/phase2_trials.jsonl")

TCN_CACHE_DIR = CACHE_DIR / "phase3_tcn"
ART_DIR = Path("docs/reports/artifacts/phase3_tcn")
REPORT_MD_PATH = Path("docs/reports/phase3_tcn_ablation.md")
REPORT_JSON_PATH = Path("docs/reports/phase3_tcn_ablation.json")

P2_LABEL_COLS = ["dlycaldt", "permno", "label_exit_date", "r_res", "y_rank", "sigma_h_res"]

# Approved Option (A) training schedule
BATCH_DATES = 8
STEPS_PER_EPOCH = 64
MAX_EPOCHS = 20
PATIENCE = 5
LR = 1e-3
WEIGHT_DECAY = 1e-2
GRAD_CLIP = 1.0
INPUT_NOISE = 0.05
SEEDS = (42, 43, 44)
DROPOUT_GRID = (0.1, 0.2)

# Frozen Phase 2 Clarabel optimizer parameters (Fix #1, pen20)
FROZEN_LAM = 2.0
FROZEN_RHO = 1.0
FROZEN_DECAY = 1.0
FROZEN_OPT_C_MULT = 2.0
SQRT_252 = math.sqrt(252.0)

_W_CLEAN: pl.DataFrame | None = None
_W_RM: DailyReturnMatrix | None = None


def _init_bt_worker(clean_path: str) -> None:
    global _W_CLEAN, _W_RM
    warnings.filterwarnings("ignore")
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    _W_CLEAN = guard_phase2_dates(pl.read_parquet(clean_path), allow_locked_test=False)
    _W_RM = DailyReturnMatrix(_W_CLEAN)


def _worker_run_bt(task: dict[str, Any]) -> tuple[str, pl.DataFrame, dict[str, Any]]:
    sig_df = guard_phase2_dates(pl.read_parquet(task["sig_path"]), allow_locked_test=False)
    assert _W_CLEAN is not None and _W_RM is not None
    daily_df, summ, _ = run_optimized_backtest(
        df_sig=sig_df,
        df_clean_aux=_W_CLEAN,
        risk_matrix=_W_RM,
        lam=FROZEN_LAM,
        rho=FROZEN_RHO,
        eval_start=date(2005, 1, 1),
        eval_end=PHASE2_DEFAULT_END_DATE,
        aum=DEFAULT_AUM,
        cost_mode="quoted",
        htb_col=str(task["htb_col"]),
        linear_cost_decay=FROZEN_DECAY,
        opt_linear_cost_mult=FROZEN_OPT_C_MULT,
    )
    return task["key"], daily_df, summ


def _purged_train_cutoff(all_dates: list[date], next_split_start: date, purge_days: int = 6) -> date:
    prior = [d for d in all_dates if d < next_split_start]
    if len(prior) <= purge_days:
        return date(1900, 1, 1)
    return prior[-purge_days - 1]


def _group_indices_by_date(row_indices: np.ndarray, dates_all: np.ndarray, min_cs: int = 20) -> tuple[list[np.ndarray], list[tuple[int, int]]]:
    """Return list of per-date global store row index arrays (sorted by date) and flat slices."""
    if row_indices.size == 0:
        return [], []
    dts = dates_all[row_indices]
    order = np.argsort(dts, kind="stable")
    r_ord = row_indices[order]
    d_ord = dts[order]
    bounds = [0]
    if len(d_ord) > 1:
        bounds.extend((np.flatnonzero(d_ord[1:] != d_ord[:-1]) + 1).tolist())
    bounds.append(len(d_ord))
    groups: list[np.ndarray] = []
    slices: list[tuple[int, int]] = []
    cursor = 0
    for i in range(len(bounds) - 1):
        s, e = bounds[i], bounds[i + 1]
        if e - s < min_cs:
            continue
        groups.append(r_ord[s:e])
        slices.append((cursor, cursor + (e - s)))
        cursor += e - s
    return groups, slices


def _predict_batched(
    model: DilatedCausalTCNFusion,
    store: CausalSequenceStore,
    x_stat_all: np.ndarray,
    scaler: StaticScaler,
    row_indices: np.ndarray,
    device: torch.device,
    batch_size: int = 8192,
) -> np.ndarray:
    model.eval()
    n = len(row_indices)
    out = np.empty(n, dtype=np.float64)
    with torch.no_grad():
        for s in range(0, n, batch_size):
            e = min(n, s + batch_size)
            idx = row_indices[s:e]
            xs = torch.from_numpy(store.gather_sequences(idx)).to(device)
            xst = torch.from_numpy(scaler.transform(x_stat_all[idx])).to(device)
            out[s:e] = model(xs, xst).cpu().numpy().astype(np.float64)
    return out


def _mean_spearman_by_slices(preds: np.ndarray, r_res: np.ndarray, slices: list[tuple[int, int]]) -> float:
    ics: list[float] = []
    for s, e in slices:
        pv = preds[s:e]
        yv = r_res[s:e]
        m = np.isfinite(pv) & np.isfinite(yv)
        if np.sum(m) < 20:
            continue
        pm, ym = pv[m], yv[m]
        if np.std(pm) < 1e-12 or np.std(ym) < 1e-12:
            continue
        ic = spearmanr(pm, ym).statistic
        if np.isfinite(ic):
            ics.append(float(ic))
    return float(np.mean(ics)) if ics else 0.0


def _train_single_seed(
    seed: int,
    dropout: float,
    train_groups: list[np.ndarray],
    val_idx: np.ndarray,
    val_slices: list[tuple[int, int]],
    val_r_res: np.ndarray,
    test_idx: np.ndarray,
    store: CausalSequenceStore,
    x_stat_all: np.ndarray,
    scaler: StaticScaler,
    y_rank_all: np.ndarray,
    device: torch.device,
) -> tuple[float, int, np.ndarray, np.ndarray]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    model = DilatedCausalTCNFusion(
        c_seq=len(TCN_SEQ_COLS),
        c_static=len(TCN_STATIC_COLS),
        dropout=dropout,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=MAX_EPOCHS)

    n_dates_tr = len(train_groups)
    date_cycle = rng.permutation(n_dates_tr)
    cycle_pos = 0

    best_ic = -1e9
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    no_imp = 0

    for ep in range(1, MAX_EPOCHS + 1):
        model.train()
        loss_sum = 0.0
        for _ in range(STEPS_PER_EPOCH):
            chosen_d: list[int] = []
            while len(chosen_d) < BATCH_DATES:
                rem = BATCH_DATES - len(chosen_d)
                avail = n_dates_tr - cycle_pos
                if avail <= 0:
                    date_cycle = rng.permutation(n_dates_tr)
                    cycle_pos = 0
                    avail = n_dates_tr
                take = min(rem, avail)
                chosen_d.extend(date_cycle[cycle_pos : cycle_pos + take].tolist())
                cycle_pos += take

            b_parts = [train_groups[di] for di in chosen_d]
            opt.zero_grad(set_to_none=True)
            # Micro-batch 4 dates x 2 accumulation steps (exact identical B_dates=8 gradient, half MPS VRAM)
            n_b = len(b_parts)
            micro = 4
            for ms in range(0, n_b, micro):
                m_parts = b_parts[ms : ms + micro]
                b_idx = np.concatenate(m_parts)
                b_slices: list[tuple[int, int]] = []
                cur = 0
                for arr in m_parts:
                    b_slices.append((cur, cur + len(arr)))
                    cur += len(arr)

                xs_np = store.gather_sequences(b_idx)
                xst_np = scaler.transform(x_stat_all[b_idx])
                y_np = y_rank_all[b_idx].astype(np.float32, copy=False)

                xs = torch.from_numpy(xs_np).to(device)
                xst = torch.from_numpy(xst_np).to(device)
                y_t = torch.from_numpy(y_np).to(device)
                if INPUT_NOISE > 0.0:
                    xs = xs + INPUT_NOISE * torch.randn_like(xs)
                    xst = xst + INPUT_NOISE * torch.randn_like(xst)

                pred = model(xs, xst)
                m_loss = cross_sectional_ic_loss(pred, y_t, b_slices) * (len(m_parts) / float(n_b))
                if not torch.isfinite(m_loss):
                    raise RuntimeError(f"Non-finite loss on {device} at seed={seed}, ep={ep}: {m_loss.item()}")
                m_loss.backward()
                loss_sum += float(m_loss.item())
                del xs, xst, y_t, pred, m_loss

            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            opt.step()

        sched.step()
        if device.type == "mps":
            torch.mps.empty_cache()
        val_p = _predict_batched(model, store, x_stat_all, scaler, val_idx, device)
        val_ic = _mean_spearman_by_slices(val_p, val_r_res, val_slices)

        if val_ic > best_ic:
            best_ic = val_ic
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= PATIENCE:
                break

    assert best_state is not None
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    val_best = _predict_batched(model, store, x_stat_all, scaler, val_idx, device)
    test_best = _predict_batched(model, store, x_stat_all, scaler, test_idx, device)
    return best_ic, best_epoch, val_best, test_best


def _load_sorted_panel() -> tuple[list[date], CausalSequenceStore, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    t0 = time.perf_counter()
    p15 = guard_phase2_dates(pl.read_parquet(str(P15_PANEL_CACHE)), allow_locked_test=False)
    p2 = guard_phase2_dates(pl.read_parquet(str(P2_PANEL_CACHE), columns=P2_LABEL_COLS), allow_locked_test=False)
    assert len(p15) == len(p2)
    df = p15.join(p2, on=["dlycaldt", "permno"], how="inner")
    del p15, p2
    assert df["dlycaldt"].max() < date(2018, 1, 1)
    max_exit = df.filter(pl.col("label_exit_date").is_not_null())["label_exit_date"].max()
    assert max_exit is not None and max_exit < date(2018, 1, 1)

    # Sort ONCE by (permno, dlycaldt) so store, static matrix, and label arrays share identical row indices!
    df = df.sort(["permno", "dlycaldt"])
    all_dates = sorted(df["dlycaldt"].unique().to_list())
    store = CausalSequenceStore(df, seq_cols=TCN_SEQ_COLS, seq_len=TCN_SEQ_LEN)
    x_stat = get_feature_matrix(df, cols=TCN_STATIC_COLS, impute_for_linear=True).astype(np.float32)
    y_rank = np.asarray(df["y_rank"].fill_null(np.nan).to_numpy(), dtype=np.float32)
    r_res = np.asarray(df["r_res"].fill_null(np.nan).to_numpy(), dtype=np.float64)
    exit_dt = df["label_exit_date"].cast(pl.Date).to_numpy()
    exit_nn = df["label_exit_date"].is_not_null().to_numpy()
    del df
    gc.collect()
    print(f"Loaded sorted panel & sequence store: N={len(store):,}, seq={len(TCN_SEQ_COLS)}x{TCN_SEQ_LEN}, stat={x_stat.shape[1]} ({time.perf_counter()-t0:.1f}s)", flush=True)
    return all_dates, store, x_stat, y_rank, r_res, exit_dt, exit_nn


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
        "alpha_ann": float(beta[0] * 252.0),
        "alpha_t_nw": float(t_nw[0]),
        "r2": r2,
        "resid_vol_ann": float(np.std(resid, ddof=k) * SQRT_252),
        "betas": {c: float(beta[i + 1]) for i, c in enumerate(cols)},
    }


def _sharpe_ann(r: np.ndarray) -> float:
    sd = float(np.std(r, ddof=1))
    return float(np.mean(r) / sd * SQRT_252) if sd > 1e-12 else 0.0


def _subperiod_sharpe(daily_df: pl.DataFrame, dcol: str, y0: int, y1: int) -> float:
    sub = daily_df.filter((pl.col(dcol).dt.year() >= y0) & (pl.col(dcol).dt.year() <= y1))
    return _sharpe_ann(sub["net_ret"].to_numpy())


def _max_dd(r: np.ndarray) -> float:
    nav = np.cumprod(1.0 + r)
    peak = np.maximum.accumulate(nav)
    return float(np.min(nav / np.where(peak > 0.0, peak, 1.0) - 1.0))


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


def _mean_daily_pred_corr(df_j: pl.DataFrame, c1: str, c2: str) -> dict[str, float]:
    sub = df_j.filter(
        pl.col("can_open") & pl.col(c1).is_not_null() & pl.col(c2).is_not_null()
    ).select(["dlycaldt", c1, c2]).sort("dlycaldt")
    dts = sub["dlycaldt"].to_numpy()
    a = sub[c1].to_numpy()
    b = sub[c2].to_numpy()
    bounds = [0]
    if len(sub) > 1:
        bounds.extend((np.flatnonzero(dts[1:] != dts[:-1]) + 1).tolist())
    bounds.append(len(sub))
    pearsons: list[float] = []
    spearmans: list[float] = []
    for i in range(len(bounds) - 1):
        s, e = bounds[i], bounds[i + 1]
        if e - s < 20:
            continue
        av, bv = a[s:e], b[s:e]
        if np.std(av) < 1e-12 or np.std(bv) < 1e-12:
            continue
        pr = pearsonr(av, bv).statistic
        sr = spearmanr(av, bv).statistic
        if np.isfinite(pr):
            pearsons.append(float(pr))
        if np.isfinite(sr):
            spearmans.append(float(sr))
    return {"mean_pearson": float(np.mean(pearsons)), "mean_spearman": float(np.mean(spearmans))}


def main() -> None:
    t_start = time.perf_counter()
    warnings.filterwarnings("ignore")
    TCN_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    ART_DIR.mkdir(parents=True, exist_ok=True)
    logger = TrialLogger(TRIALS_LOG_PATH, resume=True)
    trials_before = logger.count

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Phase 3 TCN device={device}, TrialLogger resumed at trial_id={trials_before}", flush=True)

    all_dates, store, x_stat, y_rank, r_res, exit_dt, exit_nn = _load_sorted_panel()
    dates_all = store.dlycaldt
    can_open_all = store.can_open
    y_ok = np.isfinite(y_rank)
    folds = build_walk_forward_folds(2005, 2017)

    # Step 2a: Dropout selection on Fold 0 val (2003-2004, seed 42)
    drop_cache = TCN_CACHE_DIR / "fold0_dropout_choice.json"
    if drop_cache.exists():
        best_dropout = float(json.loads(drop_cache.read_text(encoding="utf-8"))["dropout"])
        print(f"Loaded cached Fold 0 dropout choice: p*={best_dropout}", flush=True)
    else:
        f0 = folds[0]
        vp = _purged_train_cutoff(all_dates, f0.val_start, purge_days=6)
        tr_idx = np.flatnonzero(
            can_open_all & y_ok & exit_nn
            & (dates_all >= np.datetime64(f0.train_start))
            & (dates_all <= np.datetime64(min(f0.train_end, vp)))
            & (exit_dt < np.datetime64(f0.val_start))
        )
        val_idx_raw = np.flatnonzero(
            can_open_all
            & (dates_all >= np.datetime64(f0.val_start))
            & (dates_all <= np.datetime64(f0.val_end))
        )
        tr_groups, _ = _group_indices_by_date(tr_idx, dates_all)
        val_groups, val_slices = _group_indices_by_date(val_idx_raw, dates_all)
        val_idx = np.concatenate(val_groups)
        test_idx_dummy = np.array([val_idx[0]], dtype=np.int32)
        scaler = StaticScaler.fit(x_stat[tr_idx])

        print("\n=== Fold 0 Dropout Selection (2003-2004, seed=42) ===", flush=True)
        drop_scores: dict[float, float] = {}
        for dp in DROPOUT_GRID:
            td = time.perf_counter()
            vic, bep, _, _ = _train_single_seed(
                42, dp, tr_groups, val_idx, val_slices, r_res[val_idx], test_idx_dummy,
                store, x_stat, scaler, y_rank, device,
            )
            drop_scores[dp] = vic
            print(f"  dropout={dp:.1f}: val_IC={vic:+.5f} (best_ep={bep}, {time.perf_counter()-td:.1f}s)", flush=True)
            logger.log({
                "stage": "phase3_tcn_dropout_val",
                "fold": 0,
                "dropout": dp,
                "seed": 42,
                "val_ic": vic,
                "best_epoch": bep,
                "steps_per_epoch": STEPS_PER_EPOCH,
                "batch_dates": BATCH_DATES,
            })
        best_dropout = max(DROPOUT_GRID, key=lambda d: drop_scores[d])
        drop_cache.write_text(json.dumps({"dropout": best_dropout, "scores": {str(k): v for k, v in drop_scores.items()}}, indent=2) + "\n", encoding="utf-8")
        print(f"Selected dropout p*={best_dropout}", flush=True)

    # Step 2b: 13-fold walk-forward (3 seeds per fold, resumable checkpoints)
    fold_paths: list[Path] = []
    for fold in folds:
        fp = TCN_CACHE_DIR / f"fold_{fold.fold_id:02d}.parquet"
        fold_paths.append(fp)
        if fp.exists():
            print(f"  [cache hit] F{fold.fold_id:02d} ({fold.test_year}) -> {fp.name}", flush=True)
            continue

        tf = time.perf_counter()
        vp = _purged_train_cutoff(all_dates, fold.val_start, purge_days=6)
        tr_idx = np.flatnonzero(
            can_open_all & y_ok & exit_nn
            & (dates_all >= np.datetime64(fold.train_start))
            & (dates_all <= np.datetime64(min(fold.train_end, vp)))
            & (exit_dt < np.datetime64(fold.val_start))
        )
        val_idx_raw = np.flatnonzero(
            can_open_all
            & (dates_all >= np.datetime64(fold.val_start))
            & (dates_all <= np.datetime64(fold.val_end))
        )
        test_idx_raw = np.flatnonzero(
            can_open_all
            & (dates_all >= np.datetime64(fold.test_start))
            & (dates_all <= np.datetime64(fold.test_end))
        )
        tr_groups, _ = _group_indices_by_date(tr_idx, dates_all)
        val_groups, val_slices = _group_indices_by_date(val_idx_raw, dates_all)
        test_groups, test_slices = _group_indices_by_date(test_idx_raw, dates_all, min_cs=1)
        val_idx = np.concatenate(val_groups)
        test_idx = np.concatenate(test_groups)
        scaler = StaticScaler.fit(x_stat[tr_idx])

        seed_val_std: list[np.ndarray] = []
        seed_test_std: list[np.ndarray] = []
        seed_ics: list[float] = []
        seed_eps: list[int] = []
        for sd in SEEDS:
            vic, bep, vp_arr, tp_arr = _train_single_seed(
                sd, best_dropout, tr_groups, val_idx, val_slices, r_res[val_idx], test_idx,
                store, x_stat, scaler, y_rank, device,
            )
            seed_ics.append(vic)
            seed_eps.append(bep)
            seed_val_std.append(standardize_np_by_slices(vp_arr, val_slices))
            seed_test_std.append(standardize_np_by_slices(tp_arr, test_slices))

        ens_val_raw = np.mean(np.stack(seed_val_std, axis=0), axis=0)
        ens_test_raw = np.mean(np.stack(seed_test_std, axis=0), axis=0)
        ens_val_ic = _mean_spearman_by_slices(ens_val_raw, r_res[val_idx], val_slices)
        ens_test_ic = _mean_spearman_by_slices(ens_test_raw, r_res[test_idx], test_slices)
        ens_test_z = standardize_np_by_slices(ens_test_raw, test_slices)

        out_f = pl.DataFrame(
            {
                "dlycaldt": dates_all[test_idx].astype("datetime64[D]"),
                "permno": store.permno[test_idx],
                "z_tcn": ens_test_z,
            }
        ).with_columns(pl.col("dlycaldt").cast(pl.Date))
        assert out_f["dlycaldt"].max() < date(2018, 1, 1)
        out_f.write_parquet(str(fp))

        logger.log({
            "stage": "phase3_tcn_wf_fold",
            "fold": fold.fold_id,
            "test_year": fold.test_year,
            "dropout": best_dropout,
            "seed_val_ics": seed_ics,
            "seed_best_epochs": seed_eps,
            "ens_val_ic": ens_val_ic,
            "ens_test_ic": ens_test_ic,
            "steps_per_epoch": STEPS_PER_EPOCH,
            "batch_dates": BATCH_DATES,
        })
        print(
            f"  F{fold.fold_id:02d} ({fold.test_year}): seeds={[round(x, 4) for x in seed_ics]} "
            f"eps={seed_eps} ens_val_IC={ens_val_ic:+.5f} test_IC={ens_test_ic:+.5f} ({time.perf_counter()-tf:.1f}s)",
            flush=True,
        )

    # Stitch 2005-2017 OOS z_tcn and join with frozen LGBM Fix #1 panel (free training arrays first)
    del store, x_stat, y_rank, r_res, exit_dt, exit_nn
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    df_tcn_oos = pl.concat([pl.read_parquet(str(fp)) for fp in fold_paths]).sort(["dlycaldt", "permno"])
    assert df_tcn_oos["dlycaldt"].max() < date(2018, 1, 1)
    df_lgbm = guard_phase2_dates(pl.read_parquet(str(LGBM_FIX1_PATH)), allow_locked_test=False)

    base_meta_cols = [c for c in df_lgbm.columns if c not in ("cal_beta", "mu")]
    joined = (
        df_lgbm.select(base_meta_cols)
        .rename({"z_std": "z_lgbm"})
        .join(df_tcn_oos, on=["dlycaldt", "permno"], how="left")
        .sort(["dlycaldt", "permno"])
    )
    corr_stats = _mean_daily_pred_corr(joined, "z_lgbm", "z_tcn")
    print(f"\nPrediction corr (z_tcn vs z_lgbm): pearson={corr_stats['mean_pearson']:+.4f}, spearman={corr_stats['mean_spearman']:+.4f}", flush=True)

    # Re-standardize TCN Solo and 50/50 Blend daily on can_open, then apply frozen Fix #1 calibration
    tcn_cal = calibrate_mu_causal(
        standardize_z_daily(joined.with_columns(pl.col("z_tcn").alias("__zt__")), "__zt__", "z_std").drop("__zt__"),
        target_type="y_rank", window=252, prior_window=756, purge_days=6, shrink=0.5,
    )
    tcn_sig_path = TCN_CACHE_DIR / "oos_tcn_ohlcv_comp_si.parquet"
    tcn_cal.write_parquet(str(tcn_sig_path))

    blend_raw = joined.with_columns(
        pl.when(pl.col("z_lgbm").is_not_null() & pl.col("z_tcn").is_not_null())
        .then(0.5 * pl.col("z_lgbm") + 0.5 * pl.col("z_tcn"))
        .otherwise(pl.col("z_lgbm"))
        .alias("__zb__")
    )
    blend_cal = calibrate_mu_causal(
        standardize_z_daily(blend_raw, "__zb__", "z_std").drop("__zb__"),
        target_type="y_rank", window=252, prior_window=756, purge_days=6, shrink=0.5,
    )
    blend_sig_path = TCN_CACHE_DIR / "oos_blend_50_50.parquet"
    blend_cal.write_parquet(str(blend_sig_path))

    # Daily Rank ICs & paired daily IC diff t-stats vs LGBM Solo
    ic_lgbm_df, ic_lgbm = compute_daily_rank_ic(df_lgbm, "z_std", "r_res", "can_open")
    ic_tcn_df, ic_tcn = compute_daily_rank_ic(tcn_cal, "z_std", "r_res", "can_open")
    ic_blend_df, ic_blend = compute_daily_rank_ic(blend_cal, "z_std", "r_res", "can_open")

    def _paired_ic_diff(ic_a: pl.DataFrame, ic_b: pl.DataFrame) -> dict[str, float]:
        j = ic_a.rename({"rank_ic": "a"}).join(ic_b.rename({"rank_ic": "b"}), on="dlycaldt", how="inner").sort("dlycaldt")
        diff = (j["a"] - j["b"]).to_numpy()
        return {"mean_diff": float(np.mean(diff)), "nw_t": newey_west_t_stat(diff, lags=5)}

    pdiff_tcn = _paired_ic_diff(ic_tcn_df, ic_lgbm_df)
    pdiff_blend = _paired_ic_diff(ic_blend_df, ic_lgbm_df)

    # Step 3: 4 parallel Clarabel backtests (frozen Phase 2 Fix #1 pen20 params)
    tasks = [
        {"key": "tcn_solo_is_htb", "sig_path": str(tcn_sig_path), "htb_col": "is_htb"},
        {"key": "tcn_solo_htb_si", "sig_path": str(tcn_sig_path), "htb_col": "htb_shortint"},
        {"key": "blend_50_50_is_htb", "sig_path": str(blend_sig_path), "htb_col": "is_htb"},
        {"key": "blend_50_50_htb_si", "sig_path": str(blend_sig_path), "htb_col": "htb_shortint"},
    ]
    print("\n=== Running 4 parallel 2005-2017 Clarabel backtests (frozen lam=2.0, rho=1.0, decay=1.0, pen=2.0x) ===", flush=True)
    tb = time.perf_counter()
    with ProcessPoolExecutor(max_workers=4, initializer=_init_bt_worker, initargs=(str(CLEAN_CACHE),)) as pool:
        bt_out = {k: (d, s) for k, d, s in pool.map(_worker_run_bt, tasks)}
    print(f"Clarabel backtests done in {time.perf_counter()-tb:.1f}s", flush=True)

    # Load frozen Phase 2 LGBM Solo daily P&L
    p2_daily = pl.read_parquet(str(P2_FREEZE_DAILY_PATH))
    lgbm_is_d = p2_daily.filter(pl.col("scenario") == "lgbm_all_to_ctrl_is_htb").sort("date")
    lgbm_si_d = p2_daily.filter(pl.col("scenario") == "lgbm_all_to_ctrl_htb_si").sort("date")

    # FF5 + UMD strictly < 2018-01-01
    ff5 = (
        pl.read_csv(str(FF5_PATH))
        .with_columns(pl.col("date").str.to_date("%Y-%m-%d"))
        .filter((pl.col("date") >= date(2005, 1, 1)) & (pl.col("date") < date(2018, 1, 1)))
        .sort("date")
    )

    def _ff5_for(d_arr: pl.DataFrame, dcol: str) -> dict[str, Any]:
        j = d_arr.select([pl.col(dcol).alias("date"), "net_ret"]).join(ff5, on="date", how="inner").sort("date")
        return _ols_nw_regression(j["net_ret"].to_numpy(), j, lags=5)

    # Export artifacts
    ic_map = {
        "tcn_solo_is_htb": ic_tcn_df,
        "tcn_solo_htb_si": ic_tcn_df,
        "blend_50_50_is_htb": ic_blend_df,
        "blend_50_50_htb_si": ic_blend_df,
    }
    daily_long = pl.concat([_format_daily_export(k, bt_out[k][0], ic_map[k]) for k in ic_map]).sort(["scenario", "date"])
    assert daily_long["date"].max() < date(2018, 1, 1)
    daily_long.write_parquet(str(ART_DIR / "daily_pnl.parquet"))

    # Log 4 OOS backtest trials
    for k in ("tcn_solo_is_htb", "tcn_solo_htb_si", "blend_50_50_is_htb", "blend_50_50_htb_si"):
        s = bt_out[k][1]
        d = s["diagnostics"]
        logger.log({
            "stage": "phase3_tcn_oos_backtest",
            "scenario": k,
            "lam": FROZEN_LAM,
            "rho": FROZEN_RHO,
            "linear_cost_decay": FROZEN_DECAY,
            "opt_linear_cost_mult": FROZEN_OPT_C_MULT,
            "net_sharpe": s["net_sharpe"],
            "gross_sharpe": s["gross_sharpe"],
            "ann_turnover": s["ann_turnover"],
            "max_drawdown": s["max_drawdown"],
            "n_infeasible": d["n_infeasible"],
            "n_failed": d["n_failed"],
        })

    # Block-bootstrap Net Sharpe deltas (50/50 Blend vs LGBM Solo)
    def _boot_vs_lgbm(blend_d: pl.DataFrame, lgbm_d: pl.DataFrame) -> dict[str, float]:
        j = blend_d.select([pl.col("dlycaldt").alias("date"), pl.col("net_ret").alias("rb")]).join(
            lgbm_d.select(["date", pl.col("net_ret").alias("rl")]), on="date", how="inner"
        ).sort("date")
        return moving_block_bootstrap_sharpe_delta_ci(j["rb"].to_numpy(), j["rl"].to_numpy(), block_len=20, n_boot=2000, seed=42)

    boot_is = _boot_vs_lgbm(bt_out["blend_50_50_is_htb"][0], lgbm_is_d)
    boot_si = _boot_vs_lgbm(bt_out["blend_50_50_htb_si"][0], lgbm_si_d)

    # Keep / Kill Verdict
    cond_solo_ic = (pdiff_tcn["mean_diff"] > 0.0) and (pdiff_tcn["nw_t"] >= 2.0)
    cond_blend_is = boot_is["ci_low"] > 0.0
    cond_blend_si = boot_si["ci_low"] > 0.0
    verdict = "KEEP" if (cond_solo_ic or cond_blend_is or cond_blend_si) else "KILL"

    rows_summary = [
        {
            "name": "LGBM Solo (Frozen P2)",
            "rank_ic": ic_lgbm,
            "ic_nw_t": newey_west_t_stat(ic_lgbm_df["rank_ic"].to_numpy(), lags=5),
            "paired_ic_diff": 0.0,
            "paired_ic_t": 0.0,
            "net_s_is_htb": _sharpe_ann(lgbm_is_d["net_ret"].to_numpy()),
            "net_s_htb_si": _sharpe_ann(lgbm_si_d["net_ret"].to_numpy()),
            "net_s_13_17_is": _subperiod_sharpe(lgbm_is_d, "date", 2013, 2017),
            "to_is_htb": float(lgbm_is_d["turnover_2w"].mean()),
            "dd_is_htb": _max_dd(lgbm_is_d["net_ret"].to_numpy()),
            "ff5_is_htb": _ff5_for(lgbm_is_d, "date"),
            "solver": "3271/0/0/0",
        },
        {
            "name": "TCN Solo",
            "rank_ic": ic_tcn,
            "ic_nw_t": newey_west_t_stat(ic_tcn_df["rank_ic"].to_numpy(), lags=5),
            "paired_ic_diff": pdiff_tcn["mean_diff"],
            "paired_ic_t": pdiff_tcn["nw_t"],
            "net_s_is_htb": bt_out["tcn_solo_is_htb"][1]["net_sharpe"],
            "net_s_htb_si": bt_out["tcn_solo_htb_si"][1]["net_sharpe"],
            "net_s_13_17_is": _subperiod_sharpe(bt_out["tcn_solo_is_htb"][0], "dlycaldt", 2013, 2017),
            "to_is_htb": bt_out["tcn_solo_is_htb"][1]["ann_turnover"],
            "dd_is_htb": bt_out["tcn_solo_is_htb"][1]["max_drawdown"],
            "ff5_is_htb": _ff5_for(bt_out["tcn_solo_is_htb"][0], "dlycaldt"),
            "solver": "{n_optimal}/{n_optimal_inaccurate}/{n_infeasible}/{n_failed}".format(**bt_out["tcn_solo_is_htb"][1]["diagnostics"]),
        },
        {
            "name": "50/50 Blend (LGBM+TCN)",
            "rank_ic": ic_blend,
            "ic_nw_t": newey_west_t_stat(ic_blend_df["rank_ic"].to_numpy(), lags=5),
            "paired_ic_diff": pdiff_blend["mean_diff"],
            "paired_ic_t": pdiff_blend["nw_t"],
            "net_s_is_htb": bt_out["blend_50_50_is_htb"][1]["net_sharpe"],
            "net_s_htb_si": bt_out["blend_50_50_htb_si"][1]["net_sharpe"],
            "net_s_13_17_is": _subperiod_sharpe(bt_out["blend_50_50_is_htb"][0], "dlycaldt", 2013, 2017),
            "to_is_htb": bt_out["blend_50_50_is_htb"][1]["ann_turnover"],
            "dd_is_htb": bt_out["blend_50_50_is_htb"][1]["max_drawdown"],
            "ff5_is_htb": _ff5_for(bt_out["blend_50_50_is_htb"][0], "dlycaldt"),
            "solver": "{n_optimal}/{n_optimal_inaccurate}/{n_infeasible}/{n_failed}".format(**bt_out["blend_50_50_is_htb"][1]["diagnostics"]),
        },
    ]

    report = {
        "oos_window": "2005-01-01..2017-12-31",
        "locked_test_untouched": True,
        "dropout_selected": best_dropout,
        "schedule": {"batch_dates": BATCH_DATES, "steps_per_epoch": STEPS_PER_EPOCH, "max_epochs": MAX_EPOCHS, "patience": PATIENCE, "seeds": list(SEEDS)},
        "pred_corr_tcn_vs_lgbm": corr_stats,
        "paired_ic_tcn_vs_lgbm": pdiff_tcn,
        "paired_ic_blend_vs_lgbm": pdiff_blend,
        "bootstrap_blend_vs_lgbm_is_htb": boot_is,
        "bootstrap_blend_vs_lgbm_htb_si": boot_si,
        "rows": rows_summary,
        "verdict": verdict,
        "trials_before": trials_before,
        "total_trials_cumulative": logger.count,
        "elapsed_seconds": round(time.perf_counter() - t_start, 2),
    }
    REPORT_JSON_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# Phase 3: Dilated Causal TCN + Static Fusion Ablation (`2005–2017` Dev OOS)",
        "",
        f"- **Window:** `2005-01-01..2017-12-31` (`allow_locked_test=False`, Locked Test `2018–2023` & Vault `2024–2025` untouched).",
        f"- **Architecture:** 5-block Dilated Causal TCN (`d=32, k=3, dilations=(1,2,4,8,16), RF=63, L=60, C_seq=8`) + static fusion MLP (`C_stat=39, hidden=32, dropout={best_dropout}`), `has_shortint` excluded.",
        f"- **Schedule (Option A):** `B_dates={BATCH_DATES}, steps/ep={STEPS_PER_EPOCH}, max_ep={MAX_EPOCHS}, patience={PATIENCE}, seeds={list(SEEDS)}, device={device}`.",
        f"- **Frozen Optimizer & Calibration:** Phase 2 Fix #1 (`252d->756d` prior), Clarabel `lam={FROZEN_LAM}, rho={FROZEN_RHO}, decay={FROZEN_DECAY}, opt_c_mult={FROZEN_OPT_C_MULT}, AUM=$25M`.",
        f"- **Cumulative trials (`phase2_trials.jsonl`):** `{trials_before} -> {logger.count}`.",
        f"- **Prediction correlation (`z_tcn` vs `z_lgbm`):** Pearson `{corr_stats['mean_pearson']:+.4f}`, Spearman `{corr_stats['mean_spearman']:+.4f}`.",
        "",
        "## Side-by-Side Comparison (`2005–2017` Dev OOS)",
        "",
        "| Model | Rank IC | NW t | Paired ΔIC vs LGBM (NW t) | Net S (`is_htb`) | Net S (`htb_si`) | 13–17 Net S | 2W TO | Max DD | FF5 α (NW t) | R² | Solver |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|---|---:|---|",
    ]
    for r in rows_summary:
        f = r["ff5_is_htb"]
        lines.append(
            f"| {r['name']} | {r['rank_ic']:+.5f} | {r['ic_nw_t']:.2f} "
            f"| {r['paired_ic_diff']:+.5f} ({r['paired_ic_t']:+.2f}) "
            f"| {r['net_s_is_htb']:+.3f} | {r['net_s_htb_si']:+.3f} | {r['net_s_13_17_is']:+.3f} "
            f"| {r['to_is_htb']:.1f}x | {r['dd_is_htb']:.2%} "
            f"| {f['alpha_ann']:+.2%} ({f['alpha_t_nw']:+.2f}) | {f['r2']:.4f} | {r['solver']} |"
        )
    lines.extend([
        "",
        "## 95% Block-Bootstrap Net Sharpe Delta (50/50 Blend − LGBM Solo, `block=20, n_boot=2000`)",
        f"- `is_htb`: **`{boot_is['point']:+.3f}`** `[{boot_is['ci_low']:+.3f}, {boot_is['ci_high']:+.3f}]`",
        f"- `htb_shortint`: **`{boot_si['point']:+.3f}`** `[{boot_si['ci_low']:+.3f}, {boot_si['ci_high']:+.3f}]`",
        "",
        f"## Explicit Verdict: **{verdict}**",
        f"- `TCN Solo` beats `LGBM` on paired daily IC (`t >= 2.0`): `{'PASS' if cond_solo_ic else 'FAIL'}` (`ΔIC={pdiff_tcn['mean_diff']:+.5f}, t={pdiff_tcn['nw_t']:+.2f}`)",
        f"- `50/50 Blend` 95% CI `> 0` over `LGBM Solo` (`is_htb`): `{'PASS' if cond_blend_is else 'FAIL'}`",
        f"- `50/50 Blend` 95% CI `> 0` over `LGBM Solo` (`htb_shortint`): `{'PASS' if cond_blend_si else 'FAIL'}`",
        "",
        f"Artifacts: `docs/reports/artifacts/phase3_tcn/daily_pnl.parquet` (`{len(daily_long):,}` rows). Elapsed: `{report['elapsed_seconds']:.1f}s`.",
    ])
    REPORT_MD_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"\n=== PHASE 3 TCN COMPLETE ({report['elapsed_seconds']:.1f}s) | VERDICT: {verdict} ===", flush=True)
    for r in rows_summary:
        print(
            f"  {r['name']:24s}: IC={r['rank_ic']:+.5f} (Δt={r['paired_ic_t']:+.2f}) | "
            f"NetS is_htb={r['net_s_is_htb']:+.3f}, htb_si={r['net_s_htb_si']:+.3f}, "
            f"13-17={r['net_s_13_17_is']:+.3f}, TO={r['to_is_htb']:.1f}x, DD={r['dd_is_htb']:.2%}",
            flush=True,
        )
    print(f"  Boot Blend-LGBM is_htb: {boot_is['point']:+.3f} [{boot_is['ci_low']:+.3f}, {boot_is['ci_high']:+.3f}]", flush=True)
    print(f"  Boot Blend-LGBM htb_si: {boot_si['point']:+.3f} [{boot_si['ci_low']:+.3f}, {boot_si['ci_high']:+.3f}]", flush=True)
    print(f"Report: {REPORT_MD_PATH}", flush=True)


if __name__ == "__main__":
    main()
