"""Spec v3.3 one-shot runner: linear cost |w - 0.8*w_old| in optimizer only (2005-2017, <2018)."""

from __future__ import annotations

import json
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import polars as pl

from e2eus.config import DEFAULT_AUM, PHASE2_DEFAULT_END_DATE
from e2eus.gates import evaluate_research_gates
from e2eus.loader import guard_phase2_dates
from e2eus.optimizer import DailyReturnMatrix, run_optimized_backtest
from e2eus.signals import compute_daily_rank_ic

CLEAN_CACHE = "data/cache/phase2_clean_aux_1992_2017_univ.parquet"
MODEL_PREDS = "data/cache/phase2_oos_model_preds_2005_2017.parquet"
REVMOM_PREDS = "data/cache/phase2_sig_tmp/oos_factor_rev_mom.parquet"

_W_CLEAN: pl.DataFrame | None = None
_W_RM: DailyReturnMatrix | None = None


def _init_worker(clean_path: str) -> None:
    global _W_CLEAN, _W_RM
    warnings.filterwarnings("ignore")
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    _W_CLEAN = guard_phase2_dates(pl.read_parquet(clean_path), allow_locked_test=False)
    _W_RM = DailyReturnMatrix(_W_CLEAN)


def _run_task(task: dict[str, Any]) -> tuple[str, pl.DataFrame, dict[str, Any]]:
    sig_df = guard_phase2_dates(pl.read_parquet(task["sig_path"]), allow_locked_test=False)
    assert _W_CLEAN is not None and _W_RM is not None
    daily_df, summ, _ = run_optimized_backtest(
        df_sig=sig_df,
        df_clean_aux=_W_CLEAN,
        risk_matrix=_W_RM,
        lam=1.0,
        rho=1.0,
        eval_start=date(2005, 1, 1),
        eval_end=PHASE2_DEFAULT_END_DATE,
        aum=DEFAULT_AUM,
        cost_mode="quoted",
        cost_mult=float(task.get("cost_mult", 1.0)),
        linear_cost_decay=0.8,
    )
    return task["key"], daily_df, summ


def _yearly_table(daily_df: pl.DataFrame) -> list[dict[str, Any]]:
    rows = []
    for yr in range(2005, 2018):
        sub = daily_df.filter(pl.col("dlycaldt").dt.year() == yr)
        nr = sub["net_ret"].to_numpy()
        gr = sub["gross_ret"].to_numpy()
        net_ret = float(np.prod(1.0 + nr) - 1.0)
        gross_ret = float(np.prod(1.0 + gr) - 1.0)
        mean_daily_to = float(sub["turnover"].mean())
        ann_to = mean_daily_to * 252.0
        avg_gross = float(sub["gross_leverage"].mean())
        avg_hold = (2.0 * avg_gross / mean_daily_to) if mean_daily_to > 1e-12 else float("inf")
        rows.append(
            {
                "year": yr,
                "net_ret": net_ret,
                "gross_ret": gross_ret,
                "ann_turnover": ann_to,
                "avg_holding_days": avg_hold,
                "avg_gross_exposure": avg_gross,
            }
        )
    return rows


def main() -> None:
    t0 = time.perf_counter()
    tasks = [
        {"key": "model_25M", "sig_path": MODEL_PREDS, "cost_mult": 1.0},
        {"key": "factor_rev_mom", "sig_path": REVMOM_PREDS, "cost_mult": 1.0},
        {"key": "stress_2x_costs", "sig_path": MODEL_PREDS, "cost_mult": 2.0},
    ]
    print("Running spec v3.3 (linear_cost_decay=0.8) OOS 2005-2017 (3 parallel runs) ...", flush=True)
    with ProcessPoolExecutor(max_workers=3, initializer=_init_worker, initargs=(CLEAN_CACHE,)) as pool:
        out = {k: (d, s) for k, d, s in pool.map(_run_task, tasks)}

    bt_model_d, bt_model_s = out["model_25M"]
    bt_bench_d, bt_bench_s = out["factor_rev_mom"]
    bt_2x_d, bt_2x_s = out["stress_2x_costs"]

    # 2013-2017 net Sharpe check (must be >= 0.5)
    sub_13_17 = bt_model_d.filter((pl.col("dlycaldt").dt.year() >= 2013) & (pl.col("dlycaldt").dt.year() <= 2017))
    nr_13_17 = sub_13_17["net_ret"].to_numpy()
    sd_13_17 = float(np.std(nr_13_17, ddof=1))
    sharpe_13_17 = float(np.mean(nr_13_17) / sd_13_17 * np.sqrt(252.0)) if sd_13_17 > 1e-12 else 0.0

    # Research Gates (all 5)
    df_oos_model = guard_phase2_dates(pl.read_parquet(MODEL_PREDS), allow_locked_test=False)
    ic_full_df, _ = compute_daily_rank_ic(df_oos_model, "z_std", label_col="r_res", mask_col="can_open")
    top500 = (
        df_oos_model.filter(pl.col("can_open"))
        .sort(["dlycaldt", "adv_20", "permno"], descending=[False, True, False])
        .with_columns(pl.col("permno").cum_count().over("dlycaldt").alias("__adv_r__"))
        .filter(pl.col("__adv_r__") <= 500)
    )
    ic_top500_df, _ = compute_daily_rank_ic(top500, "z_std", label_col="r_res", mask_col="can_open")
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

    yearly = _yearly_table(bt_model_d)
    report = {
        "spec_version": "v3.3",
        "linear_cost_decay": 0.8,
        "oos_window": "2005-01-01..2017-12-31",
        "locked_test_untouched": True,
        "rho": 1.0,
        "lam": 1.0,
        "model_25M": bt_model_s,
        "factor_rev_mom_25M": bt_bench_s,
        "stress_2x_costs_25M": bt_2x_s,
        "net_sharpe_2013_2017": sharpe_13_17,
        "pass_2013_2017_sharpe_0_5": bool(sharpe_13_17 >= 0.5),
        "research_gates": gates,
        "by_year": yearly,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }

    out_path = Path("docs/reports/phase2_v3_3_report.json")
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # Log new trial in docs/reports/phase2_trials.jsonl
    trials_path = Path("docs/reports/phase2_trials.jsonl")
    existing = sum(1 for _ in trials_path.open("r", encoding="utf-8"))
    trial_rec = {
        "trial_id": existing + 1,
        "stage": "spec_v3_3_linear_cost_decay",
        "spec_version": "v3.3",
        "linear_cost_decay": 0.8,
        "rho": 1.0,
        "lam": 1.0,
        "oos_window": "2005-01-01..2017-12-31",
        "net_sharpe": bt_model_s["net_sharpe"],
        "gross_sharpe": bt_model_s["gross_sharpe"],
        "net_sharpe_2013_2017": sharpe_13_17,
        "stress_2x_net_sharpe": bt_2x_s["net_sharpe"],
        "all_gates_passed": gates["all_gates_passed"],
    }
    with trials_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(trial_rec) + "\n")

    print(f"\n=== SPEC v3.3 SUMMARY ({report['elapsed_seconds']}s, trial #{existing+1}) ===", flush=True)
    d = bt_model_s["diagnostics"]
    print(f"Model ($25M): net_S={bt_model_s['net_sharpe']:+.3f}, gross_S={bt_model_s['gross_sharpe']:+.3f}, to={bt_model_s['ann_turnover']:.1f}x, dd={bt_model_s['max_drawdown']:.2%}, vol={bt_model_s['ann_vol']:.2%}, inacc={d['n_optimal_inaccurate']}, infeas={d['n_infeasible']}, fail={d['n_failed']}", flush=True)
    print(f"rev_mom ($25M): net_S={bt_bench_s['net_sharpe']:+.3f}, gross_S={bt_bench_s['gross_sharpe']:+.3f}", flush=True)
    d2 = bt_2x_s["diagnostics"]
    print(f"2x costs ($25M): net_S={bt_2x_s['net_sharpe']:+.3f}, gross_S={bt_2x_s['gross_sharpe']:+.3f}, to={bt_2x_s['ann_turnover']:.1f}x, dd={bt_2x_s['max_drawdown']:.2%}, vol={bt_2x_s['ann_vol']:.2%}, inacc={d2['n_optimal_inaccurate']}, infeas={d2['n_infeasible']}, fail={d2['n_failed']}", flush=True)
    print(f"2013-2017 Net Sharpe: {sharpe_13_17:+.3f} ({'PASS' if sharpe_13_17 >= 0.5 else 'FAIL'} vs >= 0.5)", flush=True)

    print("\n=== RESEARCH GATES (v3.3) ===", flush=True)
    for gk in ("gate_1_rank_ic", "gate_2_annual_consistency", "gate_3_top500_retention", "gate_4_cost_coverage", "gate_5_marginal_sharpe_bootstrap"):
        g = gates[gk]
        print(f"  {gk:34s}: {'PASS' if g['pass'] else 'FAIL'} | { {k:v for k,v in g.items() if k != 'annual_ic'} }", flush=True)
    print(f"  OVERALL: {'PASS' if gates['all_gates_passed'] else 'FAIL'}", flush=True)

    print("\n=== BY YEAR (v3.3, $25M) ===", flush=True)
    print(f"{'Yr':>4} {'NetRet':>8} {'GrsRet':>8} {'2W_TO':>7} {'HoldD':>7} {'Gross':>7}", flush=True)
    for r in yearly:
        print(f"{r['year']:4d} {r['net_ret']:+8.2%} {r['gross_ret']:+8.2%} {r['ann_turnover']:6.1f}x {r['avg_holding_days']:7.2f} {r['avg_gross_exposure']:7.3f}", flush=True)
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
