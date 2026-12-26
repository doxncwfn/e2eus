"""Phase 3 runner: lambda calibration, Clarabel Long-Only Index-Enhanced sweep & 13 Kill Gates."""

from __future__ import annotations

import time
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from cn.sim.backtest import (
    run_cn_backtest,
    run_cn_equal_weight_baseline,
    summarize_cn_backtest,
)
from cn.alpha.calibration import calibrate_mu_robust_causal, smooth_signal_ema_causal
from cn.config import (
    BENCHMARK_PATH,
    CACHE_DIR,
    DEFAULT_AUM,
    DEV_END,
    DEV_PANEL_H5_PATH,
    ML_OOS_START,
    REPORTS_DIR,
    TRIALS_LOG_PATH,
    VAULT_START,
)
from cn.data.loader import assert_vault_locked
from cn.sim.optimizer import CnReturnMatrix, compute_cs_half_spread
from cn.alpha.signals import CnTrialLogger, compute_daily_ic_metrics


def _prepare_signal_panel(
    df_base: pl.DataFrame,
    df_oof: pl.DataFrame,
    z_col: str,
    target_type: str,
    ema_span: int,
    horizon: int = 5,
) -> pl.DataFrame:
    """Attach causally smoothed & calibrated ``mu`` strictly inside Dev (< 2024-07-01)."""
    assert_vault_locked(df_oof, "trade_date", VAULT_START)
    sm = smooth_signal_ema_causal(
        df_oof.select(["trade_date", "symbol", "can_buy", "r_res", "sigma_res_20d", "exit_date", z_col]),
        z_col=z_col, out_col="z_ema", mask_col="can_buy", span=ema_span, max_gap_days=5, clip=3.5,
    )
    cal = calibrate_mu_robust_causal(
        sm, z_col="z_ema", r_res_col="r_res", sigma_col="sigma_res_20d", exit_col="exit_date",
        target_type=target_type, horizon=horizon, window_days=242, prior_window_days=726,
        purge_days=horizon + 1, shrink=0.5, scale_mode="wstd", min_cs=30, enforce_exit_date=True,
    )
    joined = df_base.join(
        cal.select(["trade_date", "symbol", "mu", "z_ema", "cal_beta"]),
        on=["trade_date", "symbol"],
        how="left",
    ).with_columns(pl.col("mu").fill_null(0.0))
    return joined


def _yearly_table(daily_df: pl.DataFrame) -> list[str]:
    rows = [
        "| Year | Days | Net Excess | Bench Ret | Realized TE | Net IR | Max Active DD | 1W TO | `|β_act|` | `|size_act|` | Blocked B/S |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    yrs = sorted(daily_df["trade_date"].dt.year().unique().to_list())
    ann_sq = float(np.sqrt(242.0))
    for y in yrs:
        sub = daily_df.filter(pl.col("trade_date").dt.year() == y)
        ex = sub["excess_ret"].to_numpy().astype(np.float64)
        bm = sub["bench_ret"].to_numpy().astype(np.float64)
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
            f"| {y} | {len(sub)} | `{100*(eq[-1]-1.0):+.2f}%` | `{100*(float(np.prod(1+bm))-1.0):+.2f}%` "
            f"| `{100*sd*ann_sq:.2f}%` | `{ir:+.2f}` | `{100*mdd:.2f}%` | `{to1:.1f}x` | `{ba:.3f}` | `{sa:.3f}` | `{bb}/{bs}` |"
        )
    return rows


def main() -> None:
    t0 = time.time()
    logger = CnTrialLogger(TRIALS_LOG_PATH, resume=True)

    print("[Phase 3] Loading strictly Vault-locked Dev panels (< 2024-07-01)...", flush=True)
    df_dev = pl.read_parquet(DEV_PANEL_H5_PATH)
    df_oof = pl.read_parquet(CACHE_DIR / "cn_dev_oof_h5.parquet")
    df_bench = pl.read_parquet(BENCHMARK_PATH).filter(pl.col("trade_date") < pl.lit(VAULT_START))
    assert_vault_locked(df_dev, "trade_date", VAULT_START)
    assert_vault_locked(df_oof, "trade_date", VAULT_START)
    assert_vault_locked(df_bench, "trade_date", VAULT_START)

    # Filter panel from 2016-01-01 onward for PCA warmup (242d) while keeping exact full causal half-spread
    print("[Phase 3] Computing causal Corwin-Schultz half-spread & trailing PCA return matrix...", flush=True)
    df_cs = compute_cs_half_spread(df_dev)
    risk_mat = CnReturnMatrix(df_cs)

    base_cols = [
        "trade_date", "symbol", "adj_open", "adj_close", "is_suspended",
        "is_open_limit_up", "is_open_limit_down", "is_terminal_day",
        "in_csi1000", "can_buy", "exit_only", "bench_weight",
        "beta_252d", "log_float_mktcap", "vol_20d", "adv_20_rmb", "half_spread_est",
    ]
    df_base = df_cs.filter(pl.col("trade_date") >= date(2016, 12, 1)).select(base_cols)

    # --- Step A: Naive 1/N PIT CSI 1000 (monthly rebalance) ---
    print("[Phase 3] Running naive 1/N PIT CSI 1000 baseline...", flush=True)
    ew_df, ew_diag = run_cn_equal_weight_baseline(
        df_base, df_bench, ML_OOS_START, DEV_END, rebalance_every=20, aum=DEFAULT_AUM
    )
    ew_sum = summarize_cn_backtest(ew_df, n_trials=logger.count + 1, opt_diag=ew_diag)
    logger.log({"stage": "phase3_ew", "name": "equal_weight_m20", "horizon": 5, **{k: v for k, v in ew_sum.items() if isinstance(v, (int, float))}})
    print(f"  1/N EW: Net Excess={100*ew_sum['net_excess_ann']:+.2f}%, TE={100*ew_sum['realized_te_ann']:.2f}%, Net IR={ew_sum['net_ir']:+.2f}, 1W TO={ew_sum['ann_to_1w']:.1f}x", flush=True)

    # --- Step B: Lambda Calibration on 2017 ONLY (targeting 5-7% ex-ante TE) ---
    print("[Phase 3] Calibrating lambda on 2017 ONLY (lgbm_rank H=5, EMA=3)...", flush=True)
    df_cal_lam = _prepare_signal_panel(df_base, df_oof, "z_lgbm_rank", "y_rank", ema_span=3, horizon=5)
    lam_grid = (0.5, 1.0, 2.0, 4.0, 8.0)
    lam_rows: list[str] = []
    lam_results: list[tuple[float, float, float]] = []
    for lam in lam_grid:
        ld, ldiag = run_cn_backtest(
            df_cal_lam, df_bench, risk_mat, date(2017, 1, 1), date(2017, 12, 31),
            lam=lam, aum=DEFAULT_AUM, opt_c=1.0, horizon=5,
        )
        ls = summarize_cn_backtest(ld, n_trials=logger.count + 1, opt_diag=ldiag)
        logger.log({"stage": "phase3_lam_2017", "name": f"lam_{lam}", "horizon": 5, "lam": lam, "ex_ante_te": ls["mean_ex_ante_te"], "net_ir": ls["net_ir"]})
        lam_rows.append(
            f"| `{lam}` | `{100*ls['mean_ex_ante_te']:.2f}%` | `{100*ls['realized_te_ann']:.2f}%` "
            f"| `{100*ls['net_excess_ann']:+.2f}%` | `{ls['net_ir']:+.2f}` | `{ls['ann_to_1w']:.1f}x` | `{ls['n_solver_fail']}` |"
        )
        lam_results.append((lam, ls["mean_ex_ante_te"], ls["realized_te_ann"]))
        print(f"  lam={lam}: ex_ante_TE={100*ls['mean_ex_ante_te']:.2f}%, real_TE={100*ls['realized_te_ann']:.2f}%, IR={ls['net_ir']:+.2f}, fails={ls['n_solver_fail']}", flush=True)

    # Pick lambda closest to 6.0% ex-ante TE (preferring inside [5%, 7%])
    in_band = [x for x in lam_results if 0.05 <= x[1] <= 0.07]
    pool = in_band if in_band else lam_results
    lam_star = min(pool, key=lambda x: abs(x[1] - 0.06))[0]
    print(f"[Phase 3] Selected lam_star = {lam_star}", flush=True)

    # --- Step C: Full Dev OOS Sweep (2017-01..2024-06) ---
    configs = [
        ("lgbm_rank", "z_lgbm_rank", "y_rank", 1),
        ("lgbm_rank", "z_lgbm_rank", "y_rank", 3),
        ("lgbm_rank", "z_lgbm_rank", "y_rank", 5),
        ("lgbm_huber", "z_lgbm_huber", "y_huber", 1),
        ("lgbm_huber", "z_lgbm_huber", "y_huber", 3),
        ("lgbm_huber", "z_lgbm_huber", "y_huber", 5),
    ]
    sweep_rows: list[str] = []
    best_ir = -999.0
    best_bundle: tuple[str, str, str, int, pl.DataFrame, pl.DataFrame, dict[str, Any], dict[str, Any]] | None = None

    for mname, zcol, ttype, span in configs:
        df_sig = _prepare_signal_panel(df_base, df_oof, zcol, ttype, ema_span=span, horizon=5)
        bt_df, bt_diag = run_cn_backtest(
            df_sig, df_bench, risk_mat, ML_OOS_START, DEV_END,
            lam=lam_star, aum=DEFAULT_AUM, cost_mult=1.0, flat_stamp_10bps=False, horizon=5, opt_c=1.0,
        )
        sm = summarize_cn_backtest(bt_df, n_trials=logger.count + 1, opt_diag=bt_diag)
        logger.log({
            "stage": "phase3_sweep", "name": f"{mname}_h5_ema{span}_lam{lam_star}",
            "horizon": 5, "lam": lam_star, "ema_span": span,
            **{k: v for k, v in sm.items() if isinstance(v, (int, float))},
        })
        sweep_rows.append(
            f"| `{mname}` | {span} | `{100*sm['gross_excess_ann']:+.2f}%` | `{100*sm['net_excess_ann']:+.2f}%` "
            f"| `{sm['net_ir']:+.2f}` | `{100*sm['realized_te_ann']:.2f}%` | `{100*sm['max_active_dd']:.2f}%` "
            f"| `{sm['ann_to_1w']:.1f}x` | `{sm['cost_coverage']:.2f}x` | `{sm['pos_years']}/{sm['total_years']}` | `{sm['n_solver_fail']}` |"
        )
        print(
            f"  {mname} EMA={span}: NetEx={100*sm['net_excess_ann']:+.2f}%, IR={sm['net_ir']:+.2f}, "
            f"TE={100*sm['realized_te_ann']:.2f}%, DD={100*sm['max_active_dd']:.2f}%, "
            f"1W TO={sm['ann_to_1w']:.1f}x, fails={sm['n_solver_fail']}",
            flush=True,
        )
        if sm["net_ir"] > best_ir:
            best_ir = sm["net_ir"]
            best_bundle = (mname, zcol, ttype, span, df_sig, bt_df, sm, bt_diag)

    assert best_bundle is not None
    b_name, b_zcol, b_ttype, b_span, b_df_sig, b_daily, b_sum, b_diag = best_bundle

    # --- Step D: Stress Tests on Winning Config ---
    stress_specs = [
        ("2x_cost_10M", {"cost_mult": 2.0, "flat_stamp_10bps": False, "aum": 10_000_000.0}),
        ("flat_stamp_10bps_10M", {"cost_mult": 1.0, "flat_stamp_10bps": True, "aum": 10_000_000.0}),
        ("cap_50M_RMB", {"cost_mult": 1.0, "flat_stamp_10bps": False, "aum": 50_000_000.0}),
        ("cap_200M_RMB", {"cost_mult": 1.0, "flat_stamp_10bps": False, "aum": 200_000_000.0}),
    ]
    stress_rows: list[str] = []
    stress_sums: dict[str, dict[str, Any]] = {}
    for sname, kw in stress_specs:
        sd_df, s_diag = run_cn_backtest(
            b_df_sig, df_bench, risk_mat, ML_OOS_START, DEV_END,
            lam=lam_star, horizon=5, opt_c=1.0, **kw,
        )
        ss = summarize_cn_backtest(sd_df, n_trials=logger.count + 1, opt_diag=s_diag)
        stress_sums[sname] = ss
        logger.log({
            "stage": "phase3_stress", "name": f"{b_name}_ema{b_span}_{sname}",
            "horizon": 5, "lam": lam_star, "ema_span": b_span,
            **{k: v for k, v in ss.items() if isinstance(v, (int, float))},
        })
        stress_rows.append(
            f"| `{sname}` | `{100*ss['net_excess_ann']:+.2f}%` | `{ss['net_ir']:+.2f}` "
            f"| `{100*ss['realized_te_ann']:.2f}%` | `{100*ss['max_active_dd']:.2f}%` "
            f"| `{ss['ann_to_1w']:.1f}x` | `{100*ss['tc_ann']:.2f}%` | `{ss['cost_coverage']:.2f}x` | `{ss['n_solver_fail']}` |"
        )
        print(f"  STRESS {sname}: NetEx={100*ss['net_excess_ann']:+.2f}%, IR={ss['net_ir']:+.2f}, TC={100*ss['tc_ann']:.2f}%, fails={ss['n_solver_fail']}", flush=True)

    # Recompute final DSR/DIR & IC using cumulative trials
    n_tot_trials = logger.count
    b_sum = summarize_cn_backtest(b_daily, n_trials=n_tot_trials, opt_diag=b_diag)
    b_ic_df = b_df_sig.filter((pl.col("trade_date") >= ML_OOS_START) & (pl.col("trade_date") <= DEV_END)).join(
        df_oof.select(["trade_date", "symbol", "r_res"]), on=["trade_date", "symbol"], how="left"
    )
    ic_m = compute_daily_ic_metrics(b_ic_df, "z_ema", "r_res", "can_buy", horizon=5)

    # Save best daily artifact
    out_daily_p = CACHE_DIR / "phase3_best_daily.parquet"
    b_daily.write_parquet(out_daily_p)

    # --- Step E: Score ALL 13 Pre-Registered Kill Gates (docs/specs/cn/v1_0.md Sec 7) ---
    s2x = stress_sums["2x_cost_10M"]
    gates = [
        ("1. Net Excess Ann Return (1x)", "`>= +8.0%`", f"`{100*b_sum['net_excess_ann']:+.2f}%`", b_sum["net_excess_ann"] >= 0.08),
        ("2. Net Information Ratio (1x)", "`>= 1.50`", f"`{b_sum['net_ir']:+.2f}`", b_sum["net_ir"] >= 1.50),
        ("3. 2x Cost Stress Net IR", "`>= 0.75`", f"`{s2x['net_ir']:+.2f}`", s2x["net_ir"] >= 0.75),
        ("4. Cost Coverage (Gross/TC)", "`>= 2.0x`", f"`{b_sum['cost_coverage']:.2f}x`", b_sum["cost_coverage"] >= 2.0),
        ("5. Realized Ann Tracking Error", "`3.5% - 8.0%`", f"`{100*b_sum['realized_te_ann']:.2f}%`", 0.035 <= b_sum["realized_te_ann"] <= 0.080),
        ("6. Max Active Drawdown", "`<= 8.0%`", f"`{100*b_sum['max_active_dd']:.2f}%`", abs(b_sum["max_active_dd"]) <= 0.08),
        ("7. Ann 1-Way Turnover", "`<= 15.0x`", f"`{b_sum['ann_to_1w']:.2f}x`", b_sum["ann_to_1w"] <= 15.0),
        ("8. Positive Calendar Years", "`>= 75%` (`>=6/8`)", f"`{b_sum['pos_years']}/{b_sum['total_years']}` (`{b_sum['pos_years_pct']:.1f}%`)", b_sum["pos_years_pct"] >= 75.0),
        ("9. Beats Naive 1/N PIT CSI1000", f"`> {ew_sum['net_ir']:+.2f}`", f"`{b_sum['net_ir']:+.2f}`", b_sum["net_ir"] > ew_sum["net_ir"]),
        ("10. Active Exposure Audit", "`|β|<=0.05, |sz|<=0.20` (ind N/A v1.0)", f"`|β|={b_sum['mean_abs_beta_active']:.4f}, |sz|={b_sum['mean_abs_size_active']:.4f}`", b_sum["mean_abs_beta_active"] <= 0.05 and b_sum["mean_abs_size_active"] <= 0.20),
        ("11. Sp & Pe IC NW `t` (`lags=4`)", "`both >0 & t>=3.0`", f"`Sp t={ic_m['sp_nw_t']:+.2f}, Pe t={ic_m['pe_nw_t']:+.2f}`", ic_m["mean_sp"] > 0 and ic_m["mean_pe"] > 0 and ic_m["sp_nw_t"] >= 3.0 and ic_m["pe_nw_t"] >= 3.0),
        ("12. Deflated IR (`DSR/DIR`)", "`>= 0.95`", f"`{b_sum['dsr']:.4f}` (`N={n_tot_trials}`)", b_sum["dsr"] >= 0.95),
        ("13. Clarabel & Self-Financing", "`0 fails, cash>=0`", f"`{b_sum['n_solver_fail']} fails, min_cash={b_sum['min_cash_weight']:.6f}`", b_sum["n_solver_fail"] == 0 and b_sum["min_cash_weight"] >= -1e-9),
    ]
    n_pass = sum(1 for _, _, _, ok in gates if ok)

    md = [
        "# Phase 3 Backtest & 13 Pre-Registered Kill Gates — `src/cn/` v1.0",
        "",
        f"- **Winning Config:** `{b_name} H=5`, `EMA={b_span}`, `Rank-IC × WStd`, `lam={lam_star}`, `opt_c=1.0`, `AUM=10M RMB`",
        f"- **Eval Window:** `{ML_OOS_START}` → `{DEV_END}` (`{b_sum['n_days']}` trading days; **Vault `>= {VAULT_START}` STRICTLY LOCKED**)",
        f"- **Cumulative Logged Trials:** `{n_tot_trials}` (`docs/reports/cn/trials.jsonl`)",
        f"- **Gates Passed:** **`{n_pass} / 13`** | **Elapsed:** `{time.time()-t0:.1f}s`",
        "",
        "> **v1.0 Disclosure:** Pure Qlib + DoltHub CSI 1000 weights (no CSRC industry dummies in v1.0; latent sector risk controlled via trailing `242d` `K=20` PCA). Gate 10 `max |ind_active|` is N/A for v1.0.",
        "",
        "## 1. Validation `lambda` Calibration (`2017-01..2017-12` ONLY, `lgbm_rank H=5`, `EMA=3`)",
        "",
        "| `lambda` | Ex-Ante TE | Realized TE | Net Excess | Net IR | 1W TO | Fails |",
        "|---:|---:|---:|---:|---:|---:|---:|",
        *lam_rows,
        "",
        f"Selected **`lam_star = {lam_star}`**.",
        "",
        "## 2. Full Dev OOS Sweep (`2017-01..2024-06`, `10M RMB`, `1x` PIT Costs, `opt_c=1.0`)",
        "",
        "| Model | EMA | Gross Ex | Net Ex | Net IR | TE | Max Act DD | 1W TO | Cost Cov | Pos Yrs | Fails |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| `1/N PIT CSI1000` (m20) | — | `{100*ew_sum['gross_excess_ann']:+.2f}%` | `{100*ew_sum['net_excess_ann']:+.2f}%` | `{ew_sum['net_ir']:+.2f}` | `{100*ew_sum['realized_te_ann']:.2f}%` | `{100*ew_sum['max_active_dd']:.2f}%` | `{ew_sum['ann_to_1w']:.1f}x` | `{ew_sum['cost_coverage']:.2f}x` | `{ew_sum['pos_years']}/{ew_sum['total_years']}` | `0` |",
        *sweep_rows,
        "",
        f"## 3. Stress & Capacity Tests (`{b_name} H=5`, `EMA={b_span}`, `lam={lam_star}`)",
        "",
        "| Scenario | Net Ex Ann | Net IR | TE | Max Act DD | 1W TO | TC Ann | Cost Cov | Fails |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *stress_rows,
        "",
        f"## 4. Per-Year Breakdown (`{b_name} H=5`, `EMA={b_span}`, `lam={lam_star}`, `10M RMB`, `1x`)",
        "",
        *_yearly_table(b_daily),
        "",
        "## 5. Pre-Registered 13 Kill Gates Scorecard",
        "",
        "| Gate | Threshold | Result | Status |",
        "|---|---|---|---|",
    ]
    for gname, thr, val, ok in gates:
        md.append(f"| {gname} | {thr} | {val} | {'**PASS**' if ok else '**FAIL**'} |")
    md.append("")
    md.append(f"**Overall Verdict:** **`{n_pass} / 13` PASS** — **{'ELIGIBLE for Phase 4 One-Shot Vault Unseal (awaiting user approval)' if n_pass == 13 else 'HOLD — DO NOT UNSEAL VAULT without resolving failed gates'}**")
    md.append("")

    report_path = REPORTS_DIR / "phase3_backtest.md"
    report_path.write_text("\n".join(md), encoding="utf-8")
    print(f"[Phase 3] Wrote {report_path} ({n_pass}/13 PASS, {time.time()-t0:.1f}s)", flush=True)
    print("\n".join(md), flush=True)


if __name__ == "__main__":
    main()
