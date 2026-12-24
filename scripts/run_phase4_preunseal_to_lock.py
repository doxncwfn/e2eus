"""Phase 4 Step 0: Pre-unseal turnover lock (strictly on 2005-2017, < 2018-01-01)."""

from __future__ import annotations

import json
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path
from typing import Any

import polars as pl

from e2eus.config import DEFAULT_AUM, PHASE2_DEFAULT_END_DATE
from e2eus.loader import guard_phase2_dates
from e2eus.optimizer import DailyReturnMatrix, run_optimized_backtest
from e2eus.signals import TrialLogger

CLEAN_CACHE = Path("data/cache/phase2_clean_aux_1992_2017_univ.parquet")
SIG_FIX1 = Path("data/cache/phase2_ablation_tmp/oos_lgbm_ohlcv_comp_si_fix1.parquet")
OUT_DIR = Path("data/cache/phase4_locked")
TRIALS_LOG_PATH = Path("docs/reports/phase2_trials.jsonl")

_W_CLEAN: pl.DataFrame | None = None
_W_RM: DailyReturnMatrix | None = None


def _init_worker(clean_path: str) -> None:
    global _W_CLEAN, _W_RM
    warnings.filterwarnings("ignore")
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    _W_CLEAN = guard_phase2_dates(pl.read_parquet(clean_path), allow_locked_test=False)
    _W_RM = DailyReturnMatrix(_W_CLEAN)


def _run_mult(mult: float) -> tuple[float, dict[str, Any]]:
    sig_df = guard_phase2_dates(pl.read_parquet(str(SIG_FIX1)), allow_locked_test=False)
    assert _W_CLEAN is not None and _W_RM is not None
    _, summ, _ = run_optimized_backtest(
        df_sig=sig_df,
        df_clean_aux=_W_CLEAN,
        risk_matrix=_W_RM,
        lam=2.0,
        rho=1.0,
        eval_start=date(2005, 1, 1),
        eval_end=PHASE2_DEFAULT_END_DATE,
        aum=DEFAULT_AUM,
        cost_mode="quoted",
        htb_col="is_htb",
        linear_cost_decay=1.0,
        opt_linear_cost_mult=float(mult),
    )
    return float(mult), summ


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    logger = TrialLogger(TRIALS_LOG_PATH, resume=True)

    print("=== Pre-Unseal Turnover Lock (2005-2017 ONLY, < 2018-01-01) ===", flush=True)
    with ProcessPoolExecutor(max_workers=2, initializer=_init_worker, initargs=(str(CLEAN_CACHE),)) as pool:
        res = dict(pool.map(_run_mult, [2.5, 3.0]))

    if res[3.0]["ann_turnover"] > 40.0:
        print("  3.0x still > 40x TO -> running 3.5x ...", flush=True)
        with ProcessPoolExecutor(max_workers=1, initializer=_init_worker, initargs=(str(CLEAN_CACHE),)) as pool:
            m, s = next(pool.map(_run_mult, [3.5]))
            res[m] = s

    m_locked: float | None = None
    rows: list[dict[str, Any]] = []
    for mult in sorted(res.keys()):
        s = res[mult]
        d = s["diagnostics"]
        print(
            f"  opt_c_mult={mult:.1f}x -> TO={s['ann_turnover']:.2f}x, NetS={s['net_sharpe']:+.3f}, "
            f"GrsS={s['gross_sharpe']:+.3f}, Vol={s['ann_vol']:.2%}, DD={s['max_drawdown']:.2%}, "
            f"Solver={d['n_optimal']}/{d['n_optimal_inaccurate']}/{d['n_infeasible']}/{d['n_failed']}",
            flush=True,
        )
        logger.log(
            {
                "stage": "phase4_preunseal_to_lock",
                "model_type": "lgbm",
                "feature_set": "ohlcv_comp_si",
                "window": "2005-2017",
                "lam": 2.0,
                "rho": 1.0,
                "linear_cost_decay": 1.0,
                "opt_linear_cost_mult": mult,
                "htb_col": "is_htb",
                "net_sharpe": s["net_sharpe"],
                "gross_sharpe": s["gross_sharpe"],
                "ann_turnover": s["ann_turnover"],
                "max_drawdown": s["max_drawdown"],
                "n_infeasible": d["n_infeasible"],
                "n_failed": d["n_failed"],
            }
        )
        rows.append({"opt_linear_cost_mult": mult, "ann_turnover": s["ann_turnover"], "net_sharpe": s["net_sharpe"], "max_drawdown": s["max_drawdown"]})
        if m_locked is None and s["ann_turnover"] <= 40.0:
            m_locked = float(mult)

    payload = {
        "m_locked": m_locked,
        "window": "2005-01-01..2017-12-31",
        "results": rows,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    out_path = OUT_DIR / "m_locked.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {out_path}: M_locked={m_locked} ({payload['elapsed_seconds']}s)", flush=True)
    if m_locked is None:
        raise RuntimeError("Even 3.5x failed to reach <= 40x TO on 2005-2017")


if __name__ == "__main__":
    main()
