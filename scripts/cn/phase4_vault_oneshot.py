"""Phase 4: ONE-SHOT Untouched Vault Evaluation (2024-07-01..2026-12-21) for Frozen src/cn v1.1.

STRICT RULES:
  - Frozen v1.1 config: lgbm_rank H=5, EMA=2, Rank-IC x WStd, w_active_max=0.005, lam=8.0, K=20, opt_c=1.0, AUM=10M RMB.
  - ZERO re-tuning or modification after viewing Vault results.
"""

from __future__ import annotations

import time
from datetime import date
from typing import Any

import numpy as np
import polars as pl

from cn.sim.backtest import (
    run_cn_backtest,
    run_cn_equal_weight_baseline,
    summarize_cn_backtest,
)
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

# Exact same 3-config LGBM grid as Phase 2 (zero changes)
LGBM_GRID: tuple[dict[str, Any], ...] = (
    {"max_depth": 3, "n_estimators": 200, "learning_rate": 0.03, "min_child_samples": 200, "huber_alpha": 1.5},
    {"max_depth": 4, "n_estimators": 200, "learning_rate": 0.03, "min_child_samples": 250, "huber_alpha": 1.5},
    {"max_depth": 5, "n_estimators": 300, "learning_rate": 0.03, "min_child_samples": 300, "huber_alpha": 1.5},
)

# Frozen v1.1 Dev reference (docs/reports/cn/v1_1_backtest.md)
DEV_V1_1_REF = {
    "gross_excess_ann": 0.1453,
    "net_excess_ann": 0.1126,
    "net_ir": 2.46,
    "realized_te_ann": 0.0458,
    "max_active_dd": -0.0464,
    "ann_to_1w": 13.38,
    "cost_coverage": 4.44,
    "pos_years": "8/8",
    "beta_act": 0.0003,
    "size_act": 0.0003,
    "sp_ic_t": "+18.01",
    "pe_ic_t": "+10.91",
}


def _period_table(daily_df: pl.DataFrame) -> list[str]:
    rows = [
        "| Period | Days | Net Excess | Bench Ret | Port Net | Realized TE | Net IR | Max Act DD | 1W TO | `|β_act|` | `|size_act|` | Blocked B/S |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    ann_sq = float(np.sqrt(242.0))
    p_col = pl.when(pl.col("trade_date") < date(2025, 1, 1)).then(pl.lit("2024H2")).otherwise(pl.col("trade_date").dt.year().cast(pl.String)).alias("period")
    tmp = daily_df.with_columns(p_col)
    for per in sorted(tmp["period"].unique().to_list()):
        sub = tmp.filter(pl.col("period") == per).sort("trade_date")
        ex = sub["excess_ret"].to_numpy().astype(np.float64)
        bm = sub["bench_ret"].to_numpy().astype(np.float64)
        pn = sub["net_ret"].to_numpy().astype(np.float64)
        sd = float(np.std(ex, ddof=1)) if len(ex) > 1 else 0.0
        ir = float(np.mean(ex) / sd * ann_sq) if sd > 1e-12 else 0.0
        eq = np.cumprod(1.0 + ex)
        pk = np.maximum.accumulate(np.concatenate(([1.0], eq)))[1:]
        mdd = float(np.min(eq / np.where(pk > 0.0, pk, 1.0) - 1.0))
        to1 = float(sub["turnover_1w"].mean() * 242.0)
        ba = float(np.mean(np.abs(sub["beta_active"].to_numpy())))
        sa = float(np.mean(np.abs(sub["size_active"].to_numpy())))
        bb = int(sub["n_blocked_buy"].sum())
        bs = int(sub["n_blocked_sell"].sum())
        rows.append(
            f"| `{per}` | {len(sub)} | `{100*(eq[-1]-1.0):+.2f}%` | `{100*(float(np.prod(1+bm))-1.0):+.2f}%` "
            f"| `{100*(float(np.prod(1+pn))-1.0):+.2f}%` | `{100*sd*ann_sq:.2f}%` | `{ir:+.2f}` "
            f"| `{100*mdd:.2f}%` | `{to1:.1f}x` | `{ba:.4f}` | `{sa:.4f}` | `{bb}/{bs}` |"
        )
    return rows


def _monthly_table(daily_df: pl.DataFrame) -> list[str]:
    rows = [
        "| Month | Days | Net Excess | Bench Ret | Port Net | 1W TO | Blocked B/S |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    tmp = daily_df.with_columns(pl.col("trade_date").dt.strftime("%Y-%m").alias("ym"))
    for ym in sorted(tmp["ym"].unique().to_list()):
        sub = tmp.filter(pl.col("ym") == ym).sort("trade_date")
        ex_c = float(np.prod(1.0 + sub["excess_ret"].to_numpy()) - 1.0)
        bm_c = float(np.prod(1.0 + sub["bench_ret"].to_numpy()) - 1.0)
        pn_c = float(np.prod(1.0 + sub["net_ret"].to_numpy()) - 1.0)
        to1 = float(sub["turnover_1w"].mean() * 242.0)
        bb = int(sub["n_blocked_buy"].sum())
        bs = int(sub["n_blocked_sell"].sum())
        rows.append(f"| `{ym}` | {len(sub)} | `{100*ex_c:+.2f}%` | `{100*bm_c:+.2f}%` | `{100*pn_c:+.2f}%` | `{to1:.1f}x` | `{bb}/{bs}` |")
    return rows


def main() -> None:
    t0 = time.time()
    logger = CnTrialLogger(TRIALS_LOG_PATH, resume=True)

    print(f"[Phase 4 VAULT] UNSEALING {VAULT_START}..2026-12-21 ONE-SHOT (Frozen v1.1)...", flush=True)
    df_raw = load_cn_panel(RAW_PANEL_PATH, allow_vault=True)
    df_bench = pl.read_parquet(BENCHMARK_PATH)

    # Full causal pipeline (strictly <= close_t)
    print("[Phase 4 VAULT] Building full causal panel (universe, exposures, H=5 labels, QR, 36 features, CS spread)...", flush=True)
    df_univ = build_cn_universe(df_raw)
    df_exp = compute_cn_exposures(df_univ, df_bench=df_bench)
    df_lbl = compute_cn_forward_returns(df_exp, horizon=5)
    df_res = residualize_cn_targets(df_lbl, horizon=5)
    df_feat = compute_cn_features(df_res)
    df_full = compute_cs_half_spread(df_feat)

    # Vault sanity checks
    v_sub = df_full.filter(pl.col("trade_date") >= VAULT_START)
    max_vault_dt = v_sub["trade_date"].max()
    n_bj = int(v_sub.filter(pl.col("symbol").str.starts_with("BJ")).height)
    v_csi = v_sub.filter(pl.col("in_csi1000"))
    w_daily = v_csi.group_by("trade_date").agg(
        pl.len().alias("n_names"),
        pl.col("bench_weight").sum().alias("w_sum"),
    )
    min_wsum = float(w_daily["w_sum"].min())
    avg_names = float(w_daily["n_names"].mean())
    v_dates = set(v_csi["trade_date"].unique().to_list())
    b_dates = set(df_bench.filter(pl.col("trade_date") >= VAULT_START)["trade_date"].unique().to_list())
    missing_b = sorted(v_dates - b_dates)
    print(f"[Phase 4 VAULT] Sanity: max_dt={max_vault_dt}, days={len(v_dates)}, avg_names={avg_names:.1f}, min_wsum={min_wsum:.4f}, BJ={n_bj}, missing_bench={len(missing_b)}", flush=True)
    if min_wsum < 0.99:
        low_d = w_daily.filter(pl.col("w_sum") < 0.99).sort("w_sum").head(5)
        print(f"[Phase 4 VAULT] Days with w_sum < 0.99 (renormalized inside optimizer): {low_d.to_dicts()}", flush=True)
    if n_bj != 0 or missing_b or min_wsum < 0.85:
        raise RuntimeError(f"Vault data sanity check failed: BJ={n_bj}, missing_bench={missing_b[:5]}, min_wsum={min_wsum}")

    sorted_dates = sorted(df_full["trade_date"].unique().to_list())

    # 3 strictly purged Vault folds (exact same LGBM_GRID & purge rule as Phase 2)
    vault_folds = [
        (8, date(2018, 1, 1), date(2022, 12, 31), date(2023, 1, 1), date(2023, 12, 31), date(2024, 7, 1), date(2024, 12, 31)),
        (9, date(2019, 1, 1), date(2023, 12, 31), date(2024, 1, 1), date(2024, 12, 31), date(2025, 1, 1), date(2025, 12, 31)),
        (10, date(2020, 1, 1), date(2024, 12, 31), date(2025, 1, 1), date(2025, 12, 31), date(2026, 1, 1), max_vault_dt),
    ]

    df_cb = df_full.filter(pl.col("can_buy"))
    oof_vault_parts: list[pl.DataFrame] = []
    fold_summary: list[str] = []

    for fid, trs, tre, vs, ve, tes, tee in vault_folds:
        tr_raw = df_cb.filter((pl.col("trade_date") >= trs) & (pl.col("trade_date") <= tre) & pl.col("y_rank").is_not_null())
        tr_df = purge_split_df(tr_raw, vs, sorted_dates, horizon=5)
        va_raw = df_cb.filter((pl.col("trade_date") >= vs) & (pl.col("trade_date") <= ve) & pl.col("y_rank").is_not_null())
        va_df = purge_split_df(va_raw, tes, sorted_dates, horizon=5)
        te_df = df_cb.filter((pl.col("trade_date") >= tes) & (pl.col("trade_date") <= tee))

        x_tr = get_cn_feature_matrix(tr_df, ALL_FEATURES, impute_for_linear=False)
        y_tr = tr_df["y_rank"].to_numpy().astype(np.float64)
        x_va = get_cn_feature_matrix(va_df, ALL_FEATURES, impute_for_linear=False)
        x_te = get_cn_feature_matrix(te_df, ALL_FEATURES, impute_for_linear=False)

        best_val = -999.0
        best_p: dict[str, Any] = LGBM_GRID[0]
        best_te = np.zeros(len(te_df), dtype=np.float64)
        for params in LGBM_GRID:
            va_p, te_p = fit_and_predict_cn("lgbm_rank", params, x_tr, y_tr, [x_va, x_te])
            va_ev = va_df.select(["trade_date", "can_buy", "r_res"]).with_columns(pl.Series("pred", va_p, dtype=pl.Float64))
            ic_v = compute_daily_ic_metrics(va_ev, "pred", "r_res", "can_buy", horizon=5)["mean_sp"]
            if ic_v > best_val:
                best_val = ic_v
                best_p = params
                best_te = te_p

        fold_summary.append(f"Fold {fid} ({tes}..{tee}): best depth={best_p['max_depth']}, n_est={best_p['n_estimators']}, val_sp_ic={best_val:+.4f}, n_train={len(tr_df):,}, n_test={len(te_df):,}")
        print(f"[Phase 4 VAULT] {fold_summary[-1]}", flush=True)
        oof_vault_parts.append(te_df.select(["trade_date", "symbol"]).with_columns(pl.Series("z_raw", best_te, dtype=pl.Float64)))

    # Standardize Vault OOS predictions per day
    v_base_cb = df_cb.filter(pl.col("trade_date") >= VAULT_START).select(["trade_date", "symbol", "can_buy", "r_res", "sigma_res_20d", "exit_date"])
    v_oof_std = standardize_z_clipped_day(
        v_base_cb.select(["trade_date", "symbol", "can_buy"]).join(pl.concat(oof_vault_parts), on=["trade_date", "symbol"], how="left"),
        z_col="z_raw", out_col="z_lgbm_rank", mask_col="can_buy", clip=3.5,
    ).select(["trade_date", "symbol", "z_lgbm_rank"])
    v_oof_full = v_base_cb.join(v_oof_std, on=["trade_date", "symbol"], how="left")

    # Concatenate chronologically with Dev OOS (2017-01..2024-06) -> seamless causal EMA & cal_beta state!
    dev_oof = pl.read_parquet(CACHE_DIR / "cn_dev_oof_h5.parquet").select(
        ["trade_date", "symbol", "can_buy", "r_res", "sigma_res_20d", "exit_date", "z_lgbm_rank"]
    )
    all_oof = pl.concat([dev_oof, v_oof_full]).sort(["trade_date", "symbol"])

    print("[Phase 4 VAULT] Running seamless causal EMA=2 + Rank-IC x WStd calibration across Dev+Vault...", flush=True)
    sm_all = smooth_signal_ema_causal(all_oof, z_col="z_lgbm_rank", out_col="z_ema", mask_col="can_buy", span=2, max_gap_days=5, clip=3.5)
    cal_all = calibrate_mu_robust_causal(
        sm_all, z_col="z_ema", r_res_col="r_res", sigma_col="sigma_res_20d", exit_col="exit_date",
        target_type="y_rank", horizon=5, window_days=242, prior_window_days=726,
        purge_days=6, shrink=0.5, scale_mode="wstd", min_cs=30, enforce_exit_date=True,
    )

    # Vault IC & calibration freeze diagnostics
    v_cal = cal_all.filter(pl.col("trade_date") >= VAULT_START)
    ic_v = compute_daily_ic_metrics(v_cal, "z_ema", "r_res", "can_buy", horizon=5)
    cal_days_v = v_cal.group_by("trade_date").agg(pl.col("cal_beta").first().alias("cb")).sort("trade_date")
    zero_cb_v = 100.0 * float((cal_days_v["cb"] <= 1e-12).mean()) if len(cal_days_v) > 0 else 0.0
    mean_cb_v = float(cal_days_v["cb"].mean()) if len(cal_days_v) > 0 else 0.0

    # Prepare backtest dataframe starting 2024-06-28 (first executed Vault day = 2024-07-01)
    bt_cols = [
        "trade_date", "symbol", "adj_open", "adj_close", "is_suspended",
        "is_open_limit_up", "is_open_limit_down", "is_terminal_day",
        "in_csi1000", "can_buy", "exit_only", "bench_weight",
        "beta_252d", "log_float_mktcap", "vol_20d", "adv_20_rmb", "half_spread_est",
    ]
    eval_start = date(2024, 6, 28)
    risk_mat = CnReturnMatrix(df_full.filter(pl.col("trade_date") >= date(2023, 1, 1)))
    df_bt = (
        df_full.filter(pl.col("trade_date") >= eval_start)
        .select(bt_cols)
        .join(cal_all.select(["trade_date", "symbol", "mu"]), on=["trade_date", "symbol"], how="left")
        .with_columns(pl.col("mu").fill_null(0.0))
    )

    # 1. Primary Frozen v1.1 Backtest
    print("[Phase 4 VAULT] Running Frozen v1.1 primary backtest (10M RMB, 1x PIT costs)...", flush=True)
    v_daily, v_diag = run_cn_backtest(
        df_bt, df_bench, risk_mat, eval_start, max_vault_dt,
        lam=8.0, w_active_max=0.005, n_factors=20, aum=DEFAULT_AUM,
        cost_mult=1.0, flat_stamp_10bps=False, horizon=5, opt_c=1.0, allow_vault=True,
    )
    v_sum = summarize_cn_backtest(v_daily, n_trials=logger.count + 1, opt_diag=v_diag)
    logger.log({"stage": "phase4_vault_oneshot", "name": "v1_1_frozen_primary", "horizon": 5, **{k: v for k, v in v_sum.items() if isinstance(v, (int, float))}})
    v_daily.write_parquet(CACHE_DIR / "v1_1_vault_daily.parquet")
    print(f"  PRIMARY: NetEx={100*v_sum['net_excess_ann']:+.2f}%, IR={v_sum['net_ir']:+.2f}, TE={100*v_sum['realized_te_ann']:.2f}%, DD={100*v_sum['max_active_dd']:.2f}%, 1W TO={v_sum['ann_to_1w']:.1f}x, fails={v_sum['n_solver_fail']}", flush=True)

    # 2. Naive 1/N PIT CSI 1000 baseline on Vault
    ew_daily, ew_diag = run_cn_equal_weight_baseline(
        df_bt, df_bench, eval_start, max_vault_dt, rebalance_every=20, aum=DEFAULT_AUM, allow_vault=True
    )
    ew_sum = summarize_cn_backtest(ew_daily, n_trials=logger.count + 1, opt_diag=ew_diag)
    logger.log({"stage": "phase4_vault_oneshot", "name": "equal_weight_m20_vault", "horizon": 5, **{k: v for k, v in ew_sum.items() if isinstance(v, (int, float))}})
    print(f"  1/N EW:  NetEx={100*ew_sum['net_excess_ann']:+.2f}%, IR={ew_sum['net_ir']:+.2f}, TE={100*ew_sum['realized_te_ann']:.2f}%, DD={100*ew_sum['max_active_dd']:.2f}%", flush=True)

    # 3. 4 Stress & Capacity Tests on Vault
    stress_specs = [
        ("2x_cost_10M", {"cost_mult": 2.0, "flat_stamp_10bps": False, "aum": 10_000_000.0}),
        ("flat_stamp_10bps_10M", {"cost_mult": 1.0, "flat_stamp_10bps": True, "aum": 10_000_000.0}),
        ("cap_50M_RMB", {"cost_mult": 1.0, "flat_stamp_10bps": False, "aum": 50_000_000.0}),
        ("cap_200M_RMB", {"cost_mult": 1.0, "flat_stamp_10bps": False, "aum": 200_000_000.0}),
    ]
    stress_lines = [
        "| Scenario | Net Ex Ann | Net IR | TE | Max Act DD | 1W TO | TC Ann | Cost Cov | Fails |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    stress_res: dict[str, dict[str, Any]] = {}
    for sname, kw in stress_specs:
        sd, sdiag = run_cn_backtest(
            df_bt, df_bench, risk_mat, eval_start, max_vault_dt,
            lam=8.0, w_active_max=0.005, n_factors=20, horizon=5, opt_c=1.0, allow_vault=True, **kw,
        )
        ss = summarize_cn_backtest(sd, n_trials=logger.count + 1, opt_diag=sdiag)
        stress_res[sname] = ss
        logger.log({"stage": "phase4_vault_stress", "name": f"v1_1_vault_{sname}", "horizon": 5, **{k: v for k, v in ss.items() if isinstance(v, (int, float))}})
        stress_lines.append(
            f"| `{sname}` | `{100*ss['net_excess_ann']:+.2f}%` | `{ss['net_ir']:+.2f}` "
            f"| `{100*ss['realized_te_ann']:.2f}%` | `{100*ss['max_active_dd']:.2f}%` "
            f"| `{ss['ann_to_1w']:.1f}x` | `{100*ss['tc_ann']:.2f}%` | `{ss['cost_coverage']:.2f}x` | `{ss['n_solver_fail']}` |"
        )
        print(f"  STRESS {sname}: NetEx={100*ss['net_excess_ann']:+.2f}%, IR={ss['net_ir']:+.2f}, TC={100*ss['tc_ann']:.2f}%, fails={ss['n_solver_fail']}", flush=True)

    # Verdict
    if v_sum["net_ir"] >= 1.0 and v_sum["net_excess_ann"] > 0.05 and v_sum["net_ir"] > ew_sum["net_ir"] and stress_res["2x_cost_10M"]["net_ir"] > 0.5:
        verdict = "**STRONG PASS — Genuine Untouched Out-of-Sample Alpha Confirmed**"
    elif v_sum["net_ir"] > 0.0 and v_sum["net_excess_ann"] > 0.0:
        verdict = "**PARTIAL / POSITIVE — Positive OOS Excess (Decay vs Dev — Monitor Live Paper)**"
    else:
        verdict = "**FAIL / HARD KILL — Vault Excess <= 0**"

    tot_port_ret = float(np.prod(1.0 + v_daily["net_ret"].to_numpy()) - 1.0)
    tot_bench_ret = float(np.prod(1.0 + v_daily["bench_ret"].to_numpy()) - 1.0)

    md = [
        "# Phase 4 — One-Shot Untouched Vault Evaluation (`src/cn/` Frozen `v1.1`)",
        "",
        f"- **Frozen Config:** `lgbm_rank H=5`, `EMA=2`, `Rank-IC × WStd`, `w_active_max=0.005`, `lam=8.0`, `K=20`, `opt_c=1.0`, `AUM=10M RMB`, `1x` PIT costs (`2 bps` comm + `5 bps` sell stamp + CS half-spread + sqrt impact)",
        f"- **Vault Window:** `2024-07-01` → `{max_vault_dt}` (`{v_sum['n_days']}` trading days, `~2.5y`, **ONE-SHOT, ZERO RE-TUNING**)",
        f"- **Vault Sanity:** `avg_names={avg_names:.1f}`, `min_wsum={min_wsum:.4f}`, `BJ=0`, `missing_bench=0`",
        f"- **Cumulative Logged Trials:** `{logger.count}` (`docs/reports/cn/trials.jsonl`) | **Elapsed:** `{time.time()-t0:.1f}s`",
        f"- **Final Verdict:** {verdict}",
        "",
        "## 1. Dev (`2017-01..2024-06`) vs. Untouched One-Shot Vault (`2024-07..2026-12`)",
        "",
        "| Metric | Dev `v1.1` (`7.5y`) | **Vault `v1.1` (`2.5y`, One-Shot)** | Vault `1/N EW` (`m20`) |",
        "|---|---:|---:|---:|",
        f"| Cum Excess Return | — | **`{100*v_sum['cum_excess_ret']:+.2f}%`** | `{100*ew_sum['cum_excess_ret']:+.2f}%` |",
        f"| Cum Port / Bench | — | `{100*tot_port_ret:+.2f}%` / `{100*tot_bench_ret:+.2f}%` | — |",
        f"| Gross Excess Ann | `{100*DEV_V1_1_REF['gross_excess_ann']:+.2f}%` | `{100*v_sum['gross_excess_ann']:+.2f}%` | `{100*ew_sum['gross_excess_ann']:+.2f}%` |",
        f"| **Net Excess Ann (`1x`)** | `{100*DEV_V1_1_REF['net_excess_ann']:+.2f}%` | **`{100*v_sum['net_excess_ann']:+.2f}%`** | `{100*ew_sum['net_excess_ann']:+.2f}%` |",
        f"| **Net IR (`1x`)** | `{DEV_V1_1_REF['net_ir']:+.2f}` | **`{v_sum['net_ir']:+.2f}`** | `{ew_sum['net_ir']:+.2f}` |",
        f"| Realized TE | `{100*DEV_V1_1_REF['realized_te_ann']:.2f}%` | `{100*v_sum['realized_te_ann']:.2f}%` | `{100*ew_sum['realized_te_ann']:.2f}%` |",
        f"| **Max Active DD** | `{100*DEV_V1_1_REF['max_active_dd']:.2f}%` | **`{100*v_sum['max_active_dd']:.2f}%`** | `{100*ew_sum['max_active_dd']:.2f}%` |",
        f"| Ann 1-Way TO | `{DEV_V1_1_REF['ann_to_1w']:.2f}x` | `{v_sum['ann_to_1w']:.2f}x` | `{ew_sum['ann_to_1w']:.2f}x` |",
        f"| Cost Coverage | `{DEV_V1_1_REF['cost_coverage']:.2f}x` | `{v_sum['cost_coverage']:.2f}x` | `{ew_sum['cost_coverage']:.2f}x` |",
        f"| Spearman IC (`t`) | `({DEV_V1_1_REF['sp_ic_t']})` | **`{ic_v['mean_sp']:+.4f}` (`{ic_v['sp_nw_t']:+.2f}`)** | — |",
        f"| Pearson IC (`t`) | `({DEV_V1_1_REF['pe_ic_t']})` | **`{ic_v['mean_pe']:+.4f}` (`{ic_v['pe_nw_t']:+.2f}`)** | — |",
        f"| `cal_beta == 0` % | `~0.7%` | `{zero_cb_v:.2f}%` (mean `{mean_cb_v:.4f}`) | — |",
        f"| `|β_act|` / `|sz_act|` | `0.0003 / 0.0003` | `{v_sum['mean_abs_beta_active']:.4f} / {v_sum['mean_abs_size_active']:.4f}` | `{ew_sum['mean_abs_beta_active']:.4f} / {ew_sum['mean_abs_size_active']:.4f}` |",
        f"| Clarabel Fails / `min_cash` | `0 / 0.0000` | `{v_sum['n_solver_fail']} / {v_sum['min_cash_weight']:.6f}` | `0 / {ew_sum['min_cash_weight']:.6f}` |",
        "",
        "## 2. Vault Fold Training Summary",
        "",
        *[f"- {ln}" for ln in fold_summary],
        "",
        "## 3. Vault Stress & Capacity Tests (Frozen `v1.1`)",
        "",
        *stress_lines,
        "",
        "## 4. Per-Period Vault Breakdown (`2024H2`, `2025`, `2026`)",
        "",
        *_period_table(v_daily),
        "",
        "## 5. Monthly Vault Excess Return Summary",
        "",
        *_monthly_table(v_daily),
        "",
    ]

    report_path = REPORTS_DIR / "v1_1_vault_oneshot.md"
    report_path.write_text("\n".join(md), encoding="utf-8")
    print(f"[Phase 4 VAULT] Wrote {report_path}", flush=True)
    print("\n".join(md), flush=True)


if __name__ == "__main__":
    main()
