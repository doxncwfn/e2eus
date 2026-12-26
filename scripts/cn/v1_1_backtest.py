"""v1.1 Targeted Risk & Turnover Fix on Dev (parallel 4-worker sweep, Vault strictly locked)."""

from __future__ import annotations

import multiprocessing as mp
import shutil
import time
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from cn.sim.backtest import run_cn_backtest, summarize_cn_backtest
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

TMP_DIR = CACHE_DIR / "v1_1_tmp"

# Baseline v1.0 & naive 1/N references (verified in docs/reports/cn/phase3_backtest.md)
EW_NET_IR = 0.80
V1_0_REF = {
    "config": "`lgbm_rank H=5, EMA=1, lam=0.5, w_active_max=0.01, K=20`",
    "gross_excess_ann": 0.1640,
    "net_excess_ann": 0.1096,
    "net_ir": 1.72,
    "realized_te_ann": 0.0636,
    "max_active_dd": -0.0881,
    "ann_to_1w": 20.66,
    "cost_coverage": 3.02,
    "pos_years": "8/8",
    "dsr": 0.9719,
    "n_gates": 11,
}

# Worker global state (populated once per spawned worker)
_W_RISK: CnReturnMatrix | None = None
_W_BENCH: pl.DataFrame | None = None
_W_SIGS: dict[int, pl.DataFrame] = {}


def _init_worker(tmp_dir_s: str) -> None:
    global _W_RISK, _W_BENCH, _W_SIGS
    td = Path(tmp_dir_s)
    df_ret = pl.read_parquet(td / "ret_src.parquet")
    _W_RISK = CnReturnMatrix(df_ret)
    _W_BENCH = pl.read_parquet(td / "bench.parquet")
    _W_SIGS = {
        2: pl.read_parquet(td / "sig_ema2.parquet"),
        3: pl.read_parquet(td / "sig_ema3.parquet"),
    }


def _run_one_job(job: dict[str, Any]) -> dict[str, Any]:
    assert _W_RISK is not None and _W_BENCH is not None
    span = int(job["ema_span"])
    df_sig = _W_SIGS[span]
    bt_df, diag = run_cn_backtest(
        df_sig,
        _W_BENCH,
        _W_RISK,
        ML_OOS_START,
        DEV_END,
        lam=float(job["lam"]),
        w_active_max=float(job["w_active_max"]),
        n_factors=int(job["n_factors"]),
        aum=float(job.get("aum", DEFAULT_AUM)),
        cost_mult=float(job.get("cost_mult", 1.0)),
        flat_stamp_10bps=bool(job.get("flat_stamp_10bps", False)),
        horizon=5,
        opt_c=1.0,
    )
    sm = summarize_cn_backtest(bt_df, n_trials=1, opt_diag=diag)
    out_daily = TMP_DIR / f"daily_{job['tag']}.parquet"
    bt_df.write_parquet(out_daily)
    return {
        "job": job,
        "summary": sm,
        "diag": diag,
        "daily_path": str(out_daily),
    }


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
    n_prior_trials = logger.count
    print(f"[v1.1] Starting with N_prior = {n_prior_trials} logged trials", flush=True)

    # Strict Vault-locked preparation
    df_dev = pl.read_parquet(DEV_PANEL_H5_PATH)
    df_oof = pl.read_parquet(CACHE_DIR / "cn_dev_oof_h5.parquet")
    df_bench = pl.read_parquet(BENCHMARK_PATH).filter(pl.col("trade_date") < pl.lit(VAULT_START))
    assert_vault_locked(df_dev, "trade_date", VAULT_START)
    assert_vault_locked(df_oof, "trade_date", VAULT_START)
    assert_vault_locked(df_bench, "trade_date", VAULT_START)

    print("[v1.1] Preparing Corwin-Schultz half-spread & EMA={2,3} calibrated signals...", flush=True)
    df_cs = compute_cs_half_spread(df_dev)
    if TMP_DIR.exists():
        shutil.rmtree(TMP_DIR)
    TMP_DIR.mkdir(parents=True, exist_ok=True)

    df_cs.select(["trade_date", "symbol", "adj_close", "is_suspended"]).write_parquet(TMP_DIR / "ret_src.parquet")
    df_bench.write_parquet(TMP_DIR / "bench.parquet")

    base_cols = [
        "trade_date", "symbol", "adj_open", "adj_close", "is_suspended",
        "is_open_limit_up", "is_open_limit_down", "is_terminal_day",
        "in_csi1000", "can_buy", "exit_only", "bench_weight",
        "beta_252d", "log_float_mktcap", "vol_20d", "adv_20_rmb", "half_spread_est",
    ]
    df_base = df_cs.filter(pl.col("trade_date") >= date(2016, 12, 1)).select(base_cols)

    ic_by_span: dict[int, dict[str, Any]] = {}
    for span in (2, 3):
        sm = smooth_signal_ema_causal(
            df_oof.select(["trade_date", "symbol", "can_buy", "r_res", "sigma_res_20d", "exit_date", "z_lgbm_rank"]),
            z_col="z_lgbm_rank", out_col="z_ema", mask_col="can_buy", span=span, max_gap_days=5, clip=3.5,
        )
        cal = calibrate_mu_robust_causal(
            sm, z_col="z_ema", r_res_col="r_res", sigma_col="sigma_res_20d", exit_col="exit_date",
            target_type="y_rank", horizon=5, window_days=242, prior_window_days=726,
            purge_days=6, shrink=0.5, scale_mode="wstd", min_cs=30, enforce_exit_date=True,
        )
        ic_by_span[span] = compute_daily_ic_metrics(cal, "z_ema", "r_res", "can_buy", horizon=5)
        sig_df = df_base.join(
            cal.select(["trade_date", "symbol", "mu"]),
            on=["trade_date", "symbol"],
            how="left",
        ).with_columns(pl.col("mu").fill_null(0.0))
        sig_df.write_parquet(TMP_DIR / f"sig_ema{span}.parquet")

    # Exact 12-config pre-registered risk/turnover grid
    jobs: list[dict[str, Any]] = []
    for span in (2, 3):
        for w_act in (0.005, 0.0075):
            for lam in (2.0, 4.0, 8.0):
                jobs.append({
                    "tag": f"ema{span}_w{int(w_act*10000)}_lam{lam}_k20",
                    "ema_span": span,
                    "w_active_max": w_act,
                    "lam": lam,
                    "n_factors": 20,
                    "aum": DEFAULT_AUM,
                    "cost_mult": 1.0,
                    "flat_stamp_10bps": False,
                })

    print(f"[v1.1] Running {len(jobs)} configs in parallel (4 workers)...", flush=True)
    ctx = mp.get_context("spawn")
    results: list[dict[str, Any]] = []
    with ctx.Pool(processes=4, initializer=_init_worker, initargs=(str(TMP_DIR),)) as pool:
        for res in pool.imap_unordered(_run_one_job, jobs):
            j = res["job"]
            s = res["summary"]
            logger.log({
                "stage": "v1_1_sweep",
                "name": j["tag"],
                "horizon": 5,
                "ema_span": j["ema_span"],
                "w_active_max": j["w_active_max"],
                "lam": j["lam"],
                "n_factors": j["n_factors"],
                **{k: v for k, v in s.items() if isinstance(v, (int, float))},
            })
            print(
                f"  {j['tag']}: NetEx={100*s['net_excess_ann']:+.2f}%, IR={s['net_ir']:+.2f}, "
                f"TE={100*s['realized_te_ann']:.2f}%, DD={100*s['max_active_dd']:.2f}%, "
                f"1W TO={s['ann_to_1w']:.1f}x, fails={s['n_solver_fail']}",
                flush=True,
            )
            results.append(res)

    # Optional K=30 PCA check if NO K=20 config achieved |Max Active DD| <= 8.0%
    has_dd_pass = any(abs(r["summary"]["max_active_dd"]) <= 0.08 for r in results)
    ran_k30 = False
    if not has_dd_pass:
        ran_k30 = True
        print("[v1.1] No K=20 config passed Gate 6 (<=8.0% DD). Running optional K=30 PCA check...", flush=True)
        k30_jobs = [
            {"tag": f"ema{span}_w50_lam8.0_k30", "ema_span": span, "w_active_max": 0.005, "lam": 8.0, "n_factors": 30, "aum": DEFAULT_AUM, "cost_mult": 1.0, "flat_stamp_10bps": False}
            for span in (2, 3)
        ]
        with ctx.Pool(processes=2, initializer=_init_worker, initargs=(str(TMP_DIR),)) as pool:
            for res in pool.imap_unordered(_run_one_job, k30_jobs):
                j = res["job"]
                s = res["summary"]
                logger.log({
                    "stage": "v1_1_k30",
                    "name": j["tag"],
                    "horizon": 5,
                    "ema_span": j["ema_span"],
                    "w_active_max": j["w_active_max"],
                    "lam": j["lam"],
                    "n_factors": j["n_factors"],
                    **{k: v for k, v in s.items() if isinstance(v, (int, float))},
                })
                print(
                    f"  {j['tag']}: NetEx={100*s['net_excess_ann']:+.2f}%, IR={s['net_ir']:+.2f}, "
                    f"TE={100*s['realized_te_ann']:.2f}%, DD={100*s['max_active_dd']:.2f}%, "
                    f"1W TO={s['ann_to_1w']:.1f}x, fails={s['n_solver_fail']}",
                    flush=True,
                )
                results.append(res)

    # Sort deterministically for report table
    results.sort(key=lambda r: (r["job"]["n_factors"], r["job"]["ema_span"], r["job"]["w_active_max"], r["job"]["lam"]))

    # Select winning v1.1 config: among those passing Gates 5, 6 & 7, pick highest Net IR
    def _gate567_score(r: dict[str, Any]) -> tuple[int, float]:
        s = r["summary"]
        g5 = 0.035 <= s["realized_te_ann"] <= 0.080
        g6 = abs(s["max_active_dd"]) <= 0.080
        g7 = s["ann_to_1w"] <= 15.0
        return (int(g5) + int(g6) + int(g7), float(s["net_ir"]))

    winner = max(results, key=_gate567_score)
    wj = winner["job"]
    w_daily = pl.read_parquet(winner["daily_path"])
    out_best_p = CACHE_DIR / "v1_1_best_daily.parquet"
    w_daily.write_parquet(out_best_p)
    print(f"[v1.1] Winner: {wj['tag']} (score={_gate567_score(winner)})", flush=True)

    # Run 4 stress tests on winner in parallel (4 workers)
    stress_jobs = [
        {**wj, "tag": "stress_2x_cost_10M", "cost_mult": 2.0, "flat_stamp_10bps": False, "aum": 10_000_000.0},
        {**wj, "tag": "stress_flat_stamp_10bps_10M", "cost_mult": 1.0, "flat_stamp_10bps": True, "aum": 10_000_000.0},
        {**wj, "tag": "stress_cap_50M_RMB", "cost_mult": 1.0, "flat_stamp_10bps": False, "aum": 50_000_000.0},
        {**wj, "tag": "stress_cap_200M_RMB", "cost_mult": 1.0, "flat_stamp_10bps": False, "aum": 200_000_000.0},
    ]
    print("[v1.1] Running 4 stress/capacity tests in parallel (4 workers)...", flush=True)
    stress_res: dict[str, dict[str, Any]] = {}
    with ctx.Pool(processes=4, initializer=_init_worker, initargs=(str(TMP_DIR),)) as pool:
        for res in pool.imap_unordered(_run_one_job, stress_jobs):
            tag = res["job"]["tag"]
            ss = res["summary"]
            stress_res[tag] = ss
            logger.log({
                "stage": "v1_1_stress",
                "name": f"{wj['tag']}_{tag}",
                "horizon": 5,
                **{k: v for k, v in ss.items() if isinstance(v, (int, float))},
            })
            print(
                f"  {tag}: NetEx={100*ss['net_excess_ann']:+.2f}%, IR={ss['net_ir']:+.2f}, "
                f"TE={100*ss['realized_te_ann']:.2f}%, DD={100*ss['max_active_dd']:.2f}%, "
                f"TC={100*ss['tc_ann']:.2f}%, fails={ss['n_solver_fail']}",
                flush=True,
            )

    # Recompute final DSR/DIR using full cumulative N_total
    n_tot_trials = logger.count
    w_sum = summarize_cn_backtest(w_daily, n_trials=n_tot_trials, opt_diag=winner["diag"])
    ic_m = ic_by_span[int(wj["ema_span"])]
    s2x = stress_res["stress_2x_cost_10M"]

    gates = [
        ("1. Net Excess Ann Return (1x)", "`>= +8.0%`", f"`{100*w_sum['net_excess_ann']:+.2f}%`", w_sum["net_excess_ann"] >= 0.08),
        ("2. Net Information Ratio (1x)", "`>= 1.50`", f"`{w_sum['net_ir']:+.2f}`", w_sum["net_ir"] >= 1.50),
        ("3. 2x Cost Stress Net IR", "`>= 0.75`", f"`{s2x['net_ir']:+.2f}`", s2x["net_ir"] >= 0.75),
        ("4. Cost Coverage (Gross/TC)", "`>= 2.0x`", f"`{w_sum['cost_coverage']:.2f}x`", w_sum["cost_coverage"] >= 2.0),
        ("5. Realized Ann Tracking Error", "`3.5% - 8.0%`", f"`{100*w_sum['realized_te_ann']:.2f}%`", 0.035 <= w_sum["realized_te_ann"] <= 0.080),
        ("6. Max Active Drawdown", "`<= 8.0%`", f"`{100*w_sum['max_active_dd']:.2f}%`", abs(w_sum["max_active_dd"]) <= 0.08),
        ("7. Ann 1-Way Turnover", "`<= 15.0x`", f"`{w_sum['ann_to_1w']:.2f}x`", w_sum["ann_to_1w"] <= 15.0),
        ("8. Positive Calendar Years", "`>= 75%` (`>=6/8`)", f"`{w_sum['pos_years']}/{w_sum['total_years']}` (`{w_sum['pos_years_pct']:.1f}%`)", w_sum["pos_years_pct"] >= 75.0),
        ("9. Beats Naive 1/N PIT CSI1000", f"`> +{EW_NET_IR:.2f}`", f"`{w_sum['net_ir']:+.2f}`", w_sum["net_ir"] > EW_NET_IR),
        ("10. Active Exposure Audit", "`|β|<=0.05, |sz|<=0.20` (ind N/A v1.1)", f"`|β|={w_sum['mean_abs_beta_active']:.4f}, |sz|={w_sum['mean_abs_size_active']:.4f}`", w_sum["mean_abs_beta_active"] <= 0.05 and w_sum["mean_abs_size_active"] <= 0.20),
        ("11. Sp & Pe IC NW `t` (`lags=4`)", "`both >0 & t>=3.0`", f"`Sp t={ic_m['sp_nw_t']:+.2f}, Pe t={ic_m['pe_nw_t']:+.2f}`", ic_m["mean_sp"] > 0 and ic_m["mean_pe"] > 0 and ic_m["sp_nw_t"] >= 3.0 and ic_m["pe_nw_t"] >= 3.0),
        ("12. Deflated IR (`DSR/DIR`)", "`>= 0.95`", f"`{w_sum['dsr']:.4f}` (`N={n_tot_trials}`)", w_sum["dsr"] >= 0.95),
        ("13. Clarabel & Self-Financing", "`0 fails, cash>=0`", f"`{w_sum['n_solver_fail']} fails, min_cash={w_sum['min_cash_weight']:.6f}`", w_sum["n_solver_fail"] == 0 and w_sum["min_cash_weight"] >= -1e-9),
    ]
    n_pass = sum(1 for _, _, _, ok in gates if ok)

    sweep_lines = [
        "| EMA | `w_act_max` | `lam` | `K` | Gross Ex | Net Ex | Net IR | TE | Max Act DD | 1W TO | Cost Cov | Pos Yrs | Fails |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        j = r["job"]
        s = r["summary"]
        mark = " **★**" if j["tag"] == wj["tag"] else ""
        sweep_lines.append(
            f"| {j['ema_span']} | `{j['w_active_max']:.4f}` | `{j['lam']}` | {j['n_factors']} | `{100*s['gross_excess_ann']:+.2f}%` "
            f"| `{100*s['net_excess_ann']:+.2f}%` | `{s['net_ir']:+.2f}`{mark} | `{100*s['realized_te_ann']:.2f}%` "
            f"| `{100*s['max_active_dd']:.2f}%` | `{s['ann_to_1w']:.1f}x` | `{s['cost_coverage']:.2f}x` "
            f"| `{s['pos_years']}/{s['total_years']}` | `{s['n_solver_fail']}` |"
        )

    stress_lines = [
        "| Scenario | Net Ex Ann | Net IR | TE | Max Act DD | 1W TO | TC Ann | Cost Cov | Fails |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label in ("stress_2x_cost_10M", "stress_flat_stamp_10bps_10M", "stress_cap_50M_RMB", "stress_cap_200M_RMB"):
        ss = stress_res[label]
        stress_lines.append(
            f"| `{label.replace('stress_', '')}` | `{100*ss['net_excess_ann']:+.2f}%` | `{ss['net_ir']:+.2f}` "
            f"| `{100*ss['realized_te_ann']:.2f}%` | `{100*ss['max_active_dd']:.2f}%` "
            f"| `{ss['ann_to_1w']:.1f}x` | `{100*ss['tc_ann']:.2f}%` | `{ss['cost_coverage']:.2f}x` | `{ss['n_solver_fail']}` |"
        )

    md = [
        "# `v1.1` Targeted Risk & Turnover Fix Report — `src/cn/` (Dev Only, Vault Locked)",
        "",
        f"- **Winning `v1.1` Config:** `lgbm_rank H=5`, `EMA={wj['ema_span']}`, `Rank-IC × WStd`, `w_active_max={wj['w_active_max']}`, `lam={wj['lam']}`, `K={wj['n_factors']}`, `opt_c=1.0`, `AUM=10M RMB`",
        f"- **Eval Window:** `{ML_OOS_START}` → `{DEV_END}` (`{w_sum['n_days']}` days; **Vault `>= {VAULT_START}` STRICTLY LOCKED**)",
        f"- **Cumulative Trials:** `N_prior={n_prior_trials}` → **`N_total={n_tot_trials}`** (`+{n_tot_trials - n_prior_trials}` logged in `docs/reports/cn/trials.jsonl`)",
        f"- **Optional `K=30` Triggered:** `{'YES' if ran_k30 else 'NO'}`",
        f"- **Gates Passed:** **`{n_pass} / 13`** | **Elapsed:** `{time.time()-t0:.1f}s`",
        "",
        "## 1. Before / After Comparison (`v1.0` → `v1.1`)",
        "",
        "| Metric | `v1.0` (`EMA=1, lam=0.5, w=1.0%`) | `v1.1` Winner | Delta |",
        "|---|---:|---:|---:|",
        f"| Gross Excess Ann | `{100*V1_0_REF['gross_excess_ann']:+.2f}%` | `{100*w_sum['gross_excess_ann']:+.2f}%` | `{100*(w_sum['gross_excess_ann']-V1_0_REF['gross_excess_ann']):+.2f}%` |",
        f"| Net Excess Ann (`1x`) | `{100*V1_0_REF['net_excess_ann']:+.2f}%` | `{100*w_sum['net_excess_ann']:+.2f}%` | `{100*(w_sum['net_excess_ann']-V1_0_REF['net_excess_ann']):+.2f}%` |",
        f"| **Net IR (`1x`)** | `{V1_0_REF['net_ir']:+.2f}` | **`{w_sum['net_ir']:+.2f}`** | `{w_sum['net_ir']-V1_0_REF['net_ir']:+.2f}` |",
        f"| Realized TE | `{100*V1_0_REF['realized_te_ann']:.2f}%` | `{100*w_sum['realized_te_ann']:.2f}%` | `{100*(w_sum['realized_te_ann']-V1_0_REF['realized_te_ann']):+.2f}%` |",
        f"| **Max Active DD** | `{100*V1_0_REF['max_active_dd']:.2f}%` | **`{100*w_sum['max_active_dd']:.2f}%`** | `{100*(w_sum['max_active_dd']-V1_0_REF['max_active_dd']):+.2f}%` |",
        f"| **Ann 1-Way TO** | `{V1_0_REF['ann_to_1w']:.2f}x` | **`{w_sum['ann_to_1w']:.2f}x`** | `{w_sum['ann_to_1w']-V1_0_REF['ann_to_1w']:+.2f}x` |",
        f"| Cost Coverage | `{V1_0_REF['cost_coverage']:.2f}x` | `{w_sum['cost_coverage']:.2f}x` | `{w_sum['cost_coverage']-V1_0_REF['cost_coverage']:+.2f}x` |",
        f"| Deflated IR (`DSR`) | `{V1_0_REF['dsr']:.4f}` (`N=245`) | `{w_sum['dsr']:.4f}` (`N={n_tot_trials}`) | `{w_sum['dsr']-V1_0_REF['dsr']:+.4f}` |",
        f"| Kill Gates | **`{V1_0_REF['n_gates']}/13`** | **`{n_pass}/13`** | `{n_pass-V1_0_REF['n_gates']:+d}` |",
        "",
        "## 2. Full `v1.1` Risk & Turnover Sweep (`lgbm_rank H=5`, `10M RMB`, `1x`, `opt_c=1.0`)",
        "",
        *sweep_lines,
        "",
        f"## 3. Stress & Capacity Tests (`{wj['tag']}`)",
        "",
        *stress_lines,
        "",
        f"## 4. Per-Year Breakdown (`{wj['tag']}`, `10M RMB`, `1x`)",
        "",
        *_yearly_table(w_daily),
        "",
        "## 5. Updated 13 Pre-Registered Kill Gates Scorecard",
        "",
        "| Gate | Threshold | Result | Status |",
        "|---|---|---|---|",
    ]
    for gname, thr, val, ok in gates:
        md.append(f"| {gname} | {thr} | {val} | {'**PASS**' if ok else '**FAIL**'} |")
    md.append("")
    verdict = (
        "ELIGIBLE for Phase 4 One-Shot Vault Unseal (`2024-07-01..2026-12-21`) — awaiting explicit user approval"
        if n_pass == 13
        else "HOLD — DO NOT UNSEAL VAULT without resolving remaining failed gates"
    )
    md.append(f"**Overall Verdict:** **`{n_pass} / 13` PASS** — **{verdict}**")
    md.append("")

    report_path = REPORTS_DIR / "v1_1_backtest.md"
    report_path.write_text("\n".join(md), encoding="utf-8")

    # Clean up temporary worker cache
    if TMP_DIR.exists():
        shutil.rmtree(TMP_DIR)

    print(f"[v1.1] Wrote {report_path} ({n_pass}/13 PASS, {time.time()-t0:.1f}s)", flush=True)
    print("\n".join(md), flush=True)


if __name__ == "__main__":
    main()
