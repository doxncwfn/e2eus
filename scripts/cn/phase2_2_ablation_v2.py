"""Phase 2.2 incremental ablation runner for src/cn v2.0a (Option B — Zero-Token).

CONTAMINATION DISCLOSURE:
  - Dev: 2017-01-01..2024-06-30 (7.5y, Folds 0..7)
  - Contaminated Dev: 2024-07-01..2026-12-21 (2.5y, Folds 8..10; unsealed once in v1.1 Phase 4)
  - True untouched OOS: forward paper trading (2027-01+).

Stages:
  --stage track1a : Step 0 (v1.1 exact repro) + Step 1 (+ Track 1a-Lite: CryUshio PIT is_st/circ_mv/limits, K=20/30, optional true turn)
  --stage track2  : Step 2 (+ Track 2: 15 dwjoeikr 5m intraday features) + Step 3 (+ Multi-Horizon H=5/10/20)
  --stage all     : Run Step 0 -> Step 3 end-to-end
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from cn.sim.backtest import run_cn_backtest, summarize_cn_backtest
from cn.alpha.calibration import (
    calibrate_mu_robust_causal,
    smooth_signal_ema_causal,
    standardize_z_clipped_day,
)
from cn.config import (
    ALL_FEATURES,
    BENCHMARK_PATH,
    CACHE_DIR,
    DEFAULT_AUM,
    DEV_END,
    INTRADAY_5M_PATH,
    INTRADAY_FEATURES,
    ML_OOS_START,
    RAW_PANEL_PATH,
    REPORTS_DIR,
    TRIALS_LOG_PATH,
    VAULT_START,
)
from cn.alpha.features import compute_cn_features
from cn.alpha.labels import (
    compute_cn_exposures,
    compute_cn_forward_returns,
    residualize_cn_targets,
)
from cn.data.loader import load_cn_panel
from cn.sim.optimizer import CnReturnMatrix, compute_cs_half_spread
from cn.alpha.signals import (
    CnTrialLogger,
    compute_daily_ic_metrics,
    fit_and_predict_cn,
    get_cn_feature_matrix,
    purge_split_df,
)
from cn.data.universe import build_cn_universe
from cn.alpha.v2_pipeline import (
    apply_track1a_lite_overlay,
    attach_intraday_features_causal,
    build_all_11_folds,
    build_multi_horizon_blends,
)

LGBM_GRID: tuple[dict[str, Any], ...] = (
    {"max_depth": 3, "n_estimators": 200, "learning_rate": 0.03, "min_child_samples": 200, "huber_alpha": 1.5},
    {"max_depth": 4, "n_estimators": 200, "learning_rate": 0.03, "min_child_samples": 250, "huber_alpha": 1.5},
    {"max_depth": 5, "n_estimators": 300, "learning_rate": 0.03, "min_child_samples": 300, "huber_alpha": 1.5},
)

BT_COLS = [
    "trade_date", "symbol", "adj_open", "adj_close", "is_suspended",
    "is_open_limit_up", "is_open_limit_down", "is_terminal_day",
    "in_csi1000", "can_buy", "exit_only", "bench_weight",
    "beta_252d", "log_float_mktcap", "vol_20d", "adv_20_rmb", "half_spread_est",
]


def _month_excess(daily_df: pl.DataFrame, ym: str) -> float:
    sub = daily_df.filter(pl.col("trade_date").dt.strftime("%Y-%m") == ym).sort("trade_date")
    if len(sub) == 0:
        return 0.0
    return float(np.prod(1.0 + sub["excess_ret"].to_numpy()) - 1.0)


def _build_full_panel(
    df_bench: pl.DataFrame,
    use_track1a: bool,
    use_true_turn: bool,
    use_track2: bool,
    horizon: int = 5,
) -> pl.DataFrame:
    df_raw = load_cn_panel(RAW_PANEL_PATH, allow_vault=True)
    if use_track1a:
        df_raw = apply_track1a_lite_overlay(df_raw, use_true_turn=use_true_turn)
    df_univ = build_cn_universe(df_raw)
    df_exp = compute_cn_exposures(df_univ, df_bench)
    df_lbl = compute_cn_forward_returns(df_exp, horizon=horizon)
    df_res = residualize_cn_targets(df_lbl, horizon=horizon)
    df_feat = compute_cn_features(df_res)
    if use_track2:
        df_feat, _ = attach_intraday_features_causal(df_feat, INTRADAY_5M_PATH)
    return compute_cs_half_spread(df_feat)


def _train_oof_11_folds(
    df_full: pl.DataFrame,
    feature_cols: tuple[str, ...],
    horizon: int,
    cache_path: Path,
    force: bool = False,
) -> pl.DataFrame:
    if cache_path.exists() and not force:
        print(f"[OOF] Using cached {cache_path}", flush=True)
        return pl.read_parquet(cache_path)

    max_dt = df_full["trade_date"].max()
    folds = build_all_11_folds(max_dt)
    sorted_dates = sorted(df_full["trade_date"].unique().to_list())
    df_cb = df_full.filter(pl.col("can_buy") & (pl.col("trade_date") >= date(2015, 6, 1)))

    parts: list[pl.DataFrame] = []
    for f in folds:
        tr_raw = df_cb.filter((pl.col("trade_date") >= f.train_start) & (pl.col("trade_date") <= f.train_end) & pl.col("y_rank").is_not_null())
        tr_df = purge_split_df(tr_raw, f.val_start, sorted_dates, horizon=horizon)
        va_raw = df_cb.filter((pl.col("trade_date") >= f.val_start) & (pl.col("trade_date") <= f.val_end) & pl.col("y_rank").is_not_null())
        va_df = purge_split_df(va_raw, f.test_start, sorted_dates, horizon=horizon)
        te_df = df_cb.filter((pl.col("trade_date") >= f.test_start) & (pl.col("trade_date") <= f.test_end))

        x_tr = get_cn_feature_matrix(tr_df, feature_cols, impute_for_linear=False)
        y_tr = tr_df["y_rank"].to_numpy().astype(np.float64)
        x_va = get_cn_feature_matrix(va_df, feature_cols, impute_for_linear=False)
        x_te = get_cn_feature_matrix(te_df, feature_cols, impute_for_linear=False)

        best_val = -999.0
        best_p = LGBM_GRID[0]
        best_te = np.zeros(len(te_df), dtype=np.float64)
        for params in LGBM_GRID:
            va_p, te_p = fit_and_predict_cn("lgbm_rank", params, x_tr, y_tr, [x_va, x_te])
            va_ev = va_df.select(["trade_date", "can_buy", "r_res"]).with_columns(pl.Series("pred", va_p, dtype=pl.Float64))
            ic_v = compute_daily_ic_metrics(va_ev, "pred", "r_res", "can_buy", horizon=horizon)["mean_sp"]
            if ic_v > best_val:
                best_val = ic_v
                best_p = params
                best_te = te_p

        tag = "Dev" if f.test_end < VAULT_START else "ContamDev"
        print(
            f"[OOF H={horizon}] Fold {f.fold_id:2d} ({tag} {f.test_start}..{f.test_end}): "
            f"d={best_p['max_depth']} n={best_p['n_estimators']} val_sp={best_val:+.4f} "
            f"tr={len(tr_df):,} te={len(te_df):,}",
            flush=True,
        )
        parts.append(te_df.select(["trade_date", "symbol"]).with_columns(pl.Series("z_raw", best_te, dtype=pl.Float64)))

    base_oos = df_cb.filter(pl.col("trade_date") >= ML_OOS_START).select([
        "trade_date", "symbol", "can_buy", "r_res", "sigma_res_20d", "exit_date",
    ])
    oof_raw = base_oos.join(pl.concat(parts), on=["trade_date", "symbol"], how="left")
    oof_std = standardize_z_clipped_day(oof_raw, "z_raw", "z_std", "can_buy", clip=3.5)
    oof_std.write_parquet(cache_path, compression="zstd")
    return oof_std


def _calibrate_and_eval(
    name: str,
    df_bt_base: pl.DataFrame,
    df_bench: pl.DataFrame,
    risk_mat: CnReturnMatrix,
    oof_df: pl.DataFrame,
    z_col: str,
    n_factors: int,
    logger: CnTrialLogger,
    stage: str,
) -> dict[str, Any]:
    """Seamlessly smooth (EMA=2), calibrate (Rank-IC x WStd, H=5 purge), and evaluate Dev + Contam Dev."""
    sm = smooth_signal_ema_causal(oof_df, z_col=z_col, out_col="z_ema", mask_col="can_buy", span=2, max_gap_days=5, clip=3.5)
    cal = calibrate_mu_robust_causal(
        sm, z_col="z_ema", r_res_col="r_res", sigma_col="sigma_res_20d", exit_col="exit_date",
        target_type="y_rank", horizon=5, window_days=242, prior_window_days=726,
        purge_days=6, shrink=0.5, scale_mode="wstd", min_cs=30, enforce_exit_date=True,
    )

    ic_dev = compute_daily_ic_metrics(cal.filter(pl.col("trade_date") < VAULT_START), "z_ema", "r_res", "can_buy", horizon=5)
    ic_ctm = compute_daily_ic_metrics(cal.filter(pl.col("trade_date") >= VAULT_START), "z_ema", "r_res", "can_buy", horizon=5)

    max_dt = df_bt_base["trade_date"].max()
    df_bt = (
        df_bt_base.join(cal.select(["trade_date", "symbol", "mu"]), on=["trade_date", "symbol"], how="left")
        .with_columns(pl.col("mu").fill_null(0.0))
    )

    # Seamless 2017-01..2026-12 execution (exact open-to-open portfolio continuity)
    daily_all, diag_all = run_cn_backtest(
        df_bt, df_bench, risk_mat, date(2016, 12, 30), max_dt,
        lam=8.0, w_active_max=0.005, n_factors=n_factors, aum=DEFAULT_AUM,
        cost_mult=1.0, flat_stamp_10bps=False, horizon=5, opt_c=1.0, allow_vault=True,
    )
    daily_all.write_parquet(CACHE_DIR / f"v2_0a_daily_{name}.parquet", compression="zstd")

    d_dev = daily_all.filter((pl.col("trade_date") >= ML_OOS_START) & (pl.col("trade_date") <= DEV_END))
    d_ctm = daily_all.filter(pl.col("trade_date") >= VAULT_START)

    n_trials = logger.count + 1
    s_dev = summarize_cn_backtest(d_dev, n_trials=n_trials, opt_diag=diag_all)
    s_ctm = summarize_cn_backtest(d_ctm, n_trials=n_trials, opt_diag=diag_all)
    dd_2026_06 = _month_excess(d_ctm, "2026-06")

    rec = {
        "stage": stage,
        "name": name,
        "n_factors": n_factors,
        "dev_net_ex": round(float(s_dev["net_excess_ann"]), 6),
        "dev_ir": round(float(s_dev["net_ir"]), 4),
        "dev_te": round(float(s_dev["realized_te_ann"]), 4),
        "dev_dd": round(float(s_dev["max_active_dd"]), 4),
        "dev_to1w": round(float(s_dev["ann_to_1w"]), 3),
        "dev_pos_yrs": f"{s_dev['pos_years']}/{s_dev['total_years']}",
        "dev_sp_ic": round(float(ic_dev["mean_sp"]), 5),
        "dev_sp_t": round(float(ic_dev["sp_nw_t"]), 2),
        "dev_pe_ic": round(float(ic_dev["mean_pe"]), 5),
        "dev_pe_t": round(float(ic_dev["pe_nw_t"]), 2),
        "dev_dsr": round(float(s_dev["dsr"]), 4),
        "ctm_net_ex": round(float(s_ctm["net_excess_ann"]), 6),
        "ctm_ir": round(float(s_ctm["net_ir"]), 4),
        "ctm_te": round(float(s_ctm["realized_te_ann"]), 4),
        "ctm_dd": round(float(s_ctm["max_active_dd"]), 4),
        "ctm_to1w": round(float(s_ctm["ann_to_1w"]), 3),
        "ctm_cost_cov": round(float(s_ctm["cost_coverage"]), 3),
        "ctm_sp_ic": round(float(ic_ctm["mean_sp"]), 5),
        "ctm_sp_t": round(float(ic_ctm["sp_nw_t"]), 2),
        "ctm_pe_ic": round(float(ic_ctm["mean_pe"]), 5),
        "ctm_pe_t": round(float(ic_ctm["pe_nw_t"]), 2),
        "ctm_2026_06": round(dd_2026_06, 4),
        "solver_fails": int(diag_all.get("n_failed", 0)),
        "min_cash": float(daily_all["cash_weight"].min()),
    }
    logger.log(rec)
    print(
        f"[Eval {name}] Dev: Ex={100*rec['dev_net_ex']:+.2f}% IR={rec['dev_ir']:+.2f} TE={100*rec['dev_te']:.2f}% DD={100*rec['dev_dd']:.2f}% TO={rec['dev_to1w']:.1f}x Sp={rec['dev_sp_ic']:+.4f} | "
        f"ContamDev: Ex={100*rec['ctm_net_ex']:+.2f}% IR={rec['ctm_ir']:+.2f} TE={100*rec['ctm_te']:.2f}% DD={100*rec['ctm_dd']:.2f}% TO={rec['ctm_to1w']:.1f}x 26-06={100*rec['ctm_2026_06']:+.2f}% Sp={rec['ctm_sp_ic']:+.4f} fails={rec['solver_fails']}",
        flush=True,
    )
    return rec


def _write_ablation_md(rows: list[dict[str, Any]], stage_label: str, n_trials_total: int) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# `src/cn` v2.0a Incremental Ablation Report ({stage_label})",
        "",
        f"- **Generated:** `{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}`",
        f"- **Cumulative Logged Trials (`docs/reports/cn/trials.jsonl`):** `{n_trials_total}`",
        "- **Contamination Disclosure:** `2024-07-01..2026-12-21` (`602` days) was unsealed once in `v1.1` Phase 4 and is permanently labeled **Contaminated Dev**. Forward paper trading (`2027-01+`) is the sole untouched OOS gate.",
        "- **Optimizer Invariants:** `opt_c = 1.0`, `EMA = 2`, `Rank-IC x WStd`, `w_active_max = 0.005`, `lam = 8.0`, `AUM = 10M RMB`, `1x` PIT costs (`2 bps` comm + `10/5 bps` sell stamp + CS half-spread + sqrt impact), `T+1`, self-financing cash.",
        "",
        "## Side-by-Side Ablation Table (`Dev` vs `Contaminated Dev`)",
        "",
        "| Model | `K` | Dev Ex/yr | **Dev IR** | Dev DD | Dev TO | Dev Sp (`t`) | **CtDev Ex/yr** | **CtDev IR** | CtDev TE | **CtDev DD** | CtDev TO | `2026-06` | CtDev Sp (`t`) | Fails |",
        "| :--- | :---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |",
    ]
    for r in rows:
        lines.append(
            f"| `{r['name']}` | `{r['n_factors']}` "
            f"| `{100*r['dev_net_ex']:+.2f}%` | **`{r['dev_ir']:+.2f}`** | `{100*r['dev_dd']:.2f}%` | `{r['dev_to1w']:.1f}x` | `{r['dev_sp_ic']:+.4f}` (`{r['dev_sp_t']:+.1f}`) "
            f"| **`{100*r['ctm_net_ex']:+.2f}%`** | **`{r['ctm_ir']:+.2f}`** | `{100*r['ctm_te']:.2f}%` | **`{100*r['ctm_dd']:.2f}%`** | `{r['ctm_to1w']:.1f}x` | `{100*r['ctm_2026_06']:+.2f}%` | `{r['ctm_sp_ic']:+.4f}` (`{r['ctm_sp_t']:+.1f}`) | `{r['solver_fails']}` |"
        )
    lines += [
        "",
        "## Pre-Registered `v2.0a` Promotion Gates Reference",
        "",
        "- Gate 1 (`Dev`): `13/13` PASS, `IR >= +2.20`, `DD <= -6.00%`, `1W TO <= 15.0x`, `8/8` positive years.",
        "- Gate 2 (`Contaminated Dev`): `Net IR >= +1.30` (vs `v1.1 +0.97`).",
        "- Gate 3 (`Contaminated Dev`): `Max Active DD <= -5.50%` (vs `v1.1 -7.97%`).",
        "- Gate 4–5 (`2x` cost & `200M` stress, Phase 2.3): `2x IR >= +0.90`, `200M IR >= +1.00`.",
        "- Gate 6: `0` Clarabel failures, `min_cash >= 0.0`, `opt_c = 1.0`.",
        "- Hard Industry Active Bound (`<= 2.5%`): **DEFERRED to `v2.0b`** (requires survivorship-free PIT SW L1 feed).",
        "",
    ]
    out_path = REPORTS_DIR / "v2_0a_ablation.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[Ablation] Wrote {out_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2.2 v2.0a Incremental Ablation")
    parser.add_argument("--stage", choices=["track1a", "track2", "all"], default="track1a")
    parser.add_argument("--force-oof", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    df_bench = pl.read_parquet(BENCHMARK_PATH)
    logger = CnTrialLogger(TRIALS_LOG_PATH)
    print(f"[Ablation] Starting stage={args.stage}, existing trials={logger.count}", flush=True)

    # Load or initialize results ledger across staged runs
    res_cache = CACHE_DIR / "v2_0a_ablation_results.json"
    all_results: list[dict[str, Any]] = json.loads(res_cache.read_text(encoding="utf-8")) if res_cache.exists() else []
    by_name: dict[str, dict[str, Any]] = {r["name"]: r for r in all_results}

    # Step 0: Frozen v1.1 Baseline Repro Check (read directly from frozen daily caches!)
    d_v11_dev = pl.read_parquet(CACHE_DIR / "v1_1_best_daily.parquet")
    d_v11_ctm = pl.read_parquet(CACHE_DIR / "v1_1_vault_daily.parquet")
    sv_dev = summarize_cn_backtest(d_v11_dev, n_trials=261)
    sv_ctm = summarize_cn_backtest(d_v11_ctm, n_trials=267)
    repro_rec = {
        "stage": "step0_repro",
        "name": "v1.1_frozen_baseline",
        "n_factors": 20,
        "dev_net_ex": round(float(sv_dev["net_excess_ann"]), 6),
        "dev_ir": round(float(sv_dev["net_ir"]), 4),
        "dev_te": round(float(sv_dev["realized_te_ann"]), 4),
        "dev_dd": round(float(sv_dev["max_active_dd"]), 4),
        "dev_to1w": round(float(sv_dev["ann_to_1w"]), 3),
        "dev_pos_yrs": f"{sv_dev['pos_years']}/{sv_dev['total_years']}",
        "dev_sp_ic": 0.0661,
        "dev_sp_t": 18.01,
        "dev_pe_ic": 0.0433,
        "dev_pe_t": 10.91,
        "dev_dsr": round(float(sv_dev["dsr"]), 4),
        "ctm_net_ex": round(float(sv_ctm["net_excess_ann"]), 6),
        "ctm_ir": round(float(sv_ctm["net_ir"]), 4),
        "ctm_te": round(float(sv_ctm["realized_te_ann"]), 4),
        "ctm_dd": round(float(sv_ctm["max_active_dd"]), 4),
        "ctm_to1w": round(float(sv_ctm["ann_to_1w"]), 3),
        "ctm_cost_cov": round(float(sv_ctm["cost_coverage"]), 3),
        "ctm_sp_ic": 0.0781,
        "ctm_sp_t": 12.47,
        "ctm_pe_ic": 0.0268,
        "ctm_pe_t": 3.93,
        "ctm_2026_06": round(_month_excess(d_v11_ctm, "2026-06"), 4),
        "solver_fails": 0,
        "min_cash": float(min(d_v11_dev["cash_weight"].min(), d_v11_ctm["cash_weight"].min())),
    }
    print(
        f"[Step 0 REPRO] Dev IR={repro_rec['dev_ir']:+.2f} (ref +2.46) DD={100*repro_rec['dev_dd']:.2f}% (ref -4.64%) | "
        f"ContamDev IR={repro_rec['ctm_ir']:+.2f} (ref +0.97) DD={100*repro_rec['ctm_dd']:.2f}% (ref -7.97%) 26-06={100*repro_rec['ctm_2026_06']:+.2f}%",
        flush=True,
    )
    if abs(repro_rec["dev_ir"] - 2.46) > 0.02 or abs(repro_rec["ctm_ir"] - 0.97) > 0.02:
        raise RuntimeError(f"v1.1 baseline repro drift detected: {repro_rec}")
    by_name[repro_rec["name"]] = repro_rec

    # Step 1: + Track 1a-Lite (CryUshio PIT is_st, true log_circ_mv, exact ±5/10/20% limits, K=20/30, optional true turn)
    if args.stage in ("track1a", "all"):
        for variant, use_tt in [("track1a", False), ("track1a_tt", True)]:
            print(f"\n[Step 1] Building panel for {variant} (use_true_turn={use_tt})...", flush=True)
            df_full = _build_full_panel(df_bench, use_track1a=True, use_true_turn=use_tt, use_track2=False, horizon=5)
            oof_h5 = _train_oof_11_folds(
                df_full, ALL_FEATURES, horizon=5,
                cache_path=CACHE_DIR / f"v2_{variant}_oof_h5.parquet",
                force=args.force_oof,
            )
            risk_mat = CnReturnMatrix(df_full.filter(pl.col("trade_date") >= date(2015, 6, 1)))
            df_bt_base = df_full.filter(pl.col("trade_date") >= date(2016, 12, 30)).select(BT_COLS)
            for k in (20, 30):
                nm = f"{variant}_k{k}"
                rec = _calibrate_and_eval(nm, df_bt_base, df_bench, risk_mat, oof_h5, "z_std", k, logger, "v2_0a_step1_track1a")
                by_name[nm] = rec
            res_cache.write_text(json.dumps(list(by_name.values()), indent=2), encoding="utf-8")
            _write_ablation_md(list(by_name.values()), args.stage, logger.count)

    # Step 2 & Step 3: + Track 2 (15 intraday 5m features) + Multi-Horizon (H=5/10/20)
    if args.stage in ("track2", "all"):
        if not INTRADAY_5M_PATH.exists():
            raise FileNotFoundError(f"Intraday cache not ready: {INTRADAY_5M_PATH}")
        # Pick winning Track 1a variant by ContamDev IR (tiebreak lower DD)
        t1_cands = [r for k, r in by_name.items() if k.startswith("track1a")]
        best_t1 = max(t1_cands, key=lambda r: (r["ctm_ir"], r["dev_ir"], r["ctm_dd"])) if t1_cands else {"name": "track1a_k20", "n_factors": 20}
        use_tt_best = "_tt_" in best_t1["name"]
        k_best = int(best_t1["n_factors"])
        print(f"\n[Step 2] Building Track 2 panel on winner {best_t1['name']} (use_true_turn={use_tt_best}, K={k_best})...", flush=True)

        feat_51 = ALL_FEATURES + INTRADAY_FEATURES
        oofs: dict[int, pl.DataFrame] = {}
        df_full_h5 = None
        for h in (5, 10, 20):
            df_h = _build_full_panel(df_bench, use_track1a=True, use_true_turn=use_tt_best, use_track2=True, horizon=h)
            if h == 5:
                df_full_h5 = df_h
            oofs[h] = _train_oof_11_folds(
                df_h, feat_51, horizon=h,
                cache_path=CACHE_DIR / f"v2_track2_oof_h{h}.parquet",
                force=args.force_oof,
            )

        assert df_full_h5 is not None
        risk_mat = CnReturnMatrix(df_full_h5.filter(pl.col("trade_date") >= date(2015, 6, 1)))
        df_bt_base = df_full_h5.filter(pl.col("trade_date") >= date(2016, 12, 30)).select(BT_COLS)

        # Step 2: H=5 with 51 features (also compare K=20/30 quickly if needed; run winning k_best)
        rec_t2 = _calibrate_and_eval(f"track2_h5_k{k_best}", df_bt_base, df_bench, risk_mat, oofs[5], "z_std", k_best, logger, "v2_0a_step2_track2")
        by_name[rec_t2["name"]] = rec_t2

        # Step 3: Multi-Horizon H=5/10/20 (exactly 2 pre-registered presets: mh_eq, mh_5_10_20)
        blends = build_multi_horizon_blends(oofs[5], oofs[10], oofs[20])
        for bcol, bname in [("z_mh_eq", f"track2_mh_eq_k{k_best}"), ("z_mh_5_10_20", f"track2_mh_5_10_20_k{k_best}")]:
            rec_mh = _calibrate_and_eval(bname, df_bt_base, df_bench, risk_mat, blends, bcol, k_best, logger, "v2_0a_step3_multi_horizon")
            by_name[bname] = rec_mh

        res_cache.write_text(json.dumps(list(by_name.values()), indent=2), encoding="utf-8")
        _write_ablation_md(list(by_name.values()), args.stage, logger.count)

    print(f"[Ablation] Stage={args.stage} finished in {time.time() - t0:.1f}s (total trials={logger.count})", flush=True)


if __name__ == "__main__":
    main()
