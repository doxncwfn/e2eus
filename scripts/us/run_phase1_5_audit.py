"""Phase 1.5 Audit runner: PIT Compustat + Short Interest merge (1992-2017, strictly < 2018-01-01)."""

from __future__ import annotations

import json
import time
from datetime import date
from pathlib import Path

import polars as pl

from e2eus.config import (
    COMP_RAW_FEATURE_COLUMNS,
    DEFAULT_CCM_PATH,
    DEFAULT_DATA_PATH,
    DEFAULT_FF48_PATH,
    DEFAULT_FUNDQ_PATH,
    DEFAULT_SHORTINT_PATH,
    PHASE2_DEFAULT_END_DATE,
    SHORTINT_RAW_FEATURE_COLUMNS,
    START_DATE,
)
from e2eus.loader import guard_phase2_dates
from e2eus.pipeline import run_phase1_5_features_and_exposures


def main() -> None:
    t0 = time.perf_counter()
    print("Running Phase 1.5 PIT integration (1992-01-01 .. 2017-12-31, locked 2018+ blocked) ...", flush=True)
    df, pit_audit = run_phase1_5_features_and_exposures(
        parquet_path=DEFAULT_DATA_PATH,
        ff48_path=DEFAULT_FF48_PATH,
        ccm_path=DEFAULT_CCM_PATH,
        fundq_path=DEFAULT_FUNDQ_PATH,
        shortint_path=DEFAULT_SHORTINT_PATH,
        start_date=START_DATE,
        end_date=PHASE2_DEFAULT_END_DATE,
        allow_locked_test=False,
        return_pit_audit=True,
    )
    df = guard_phase2_dates(df, allow_locked_test=False)

    cache_path = Path("data/cache/phase1_5_panel_1992_2017.parquet")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(str(cache_path))

    # Yearly Coverage & Hygiene Audit (1993-2017, strictly can_open universe)
    sub = df.filter(
        pl.col("can_open")
        & (pl.col("dlycaldt") >= date(1993, 1, 1))
        & (pl.col("dlycaldt") <= PHASE2_DEFAULT_END_DATE)
    ).with_columns(pl.col("dlycaldt").dt.year().alias("year"))

    any_comp = pl.any_horizontal([pl.col(c).is_not_null() for c in COMP_RAW_FEATURE_COLUMNS])
    daily_htb = (
        sub.group_by(["year", "dlycaldt"])
        .agg(
            pl.col("is_htb").sum().alias("n_htb_p1"),
            pl.col("htb_shortint").sum().alias("n_htb_si"),
        )
        .group_by("year")
        .agg(
            pl.col("n_htb_p1").median().alias("med_htb_p1"),
            pl.col("n_htb_si").median().alias("med_htb_si"),
        )
    )

    by_yr = (
        sub.group_by("year")
        .agg(
            pl.len().alias("n_rows"),
            any_comp.mean().alias("comp_any_cov"),
            pl.col("bm").is_not_null().mean().alias("bm_cov"),
            pl.col("ey").is_not_null().mean().alias("ey_cov"),
            pl.col("gpa").is_not_null().mean().alias("gpa_cov"),
            pl.col("roa").is_not_null().mean().alias("roa_cov"),
            pl.col("asset_growth").is_not_null().mean().alias("asset_growth_cov"),
            pl.col("sales_growth").is_not_null().mean().alias("sales_growth_cov"),
            pl.col("sue").is_not_null().mean().alias("sue_cov"),
            (pl.col("has_shortint") == 1).mean().alias("si_cov"),
            pl.col("dtc").is_not_null().mean().alias("dtc_cov"),
            pl.col("d_sir_1m").is_not_null().mean().alias("d_sir_1m_cov"),
            pl.col("d_sir_3m").is_not_null().mean().alias("d_sir_3m_cov"),
            pl.col("comp_is_rdq_fallback").sum().alias("n_univ_rows_rdq_fallback"),
        )
        .join(daily_htb, on="year", how="left")
        .sort("year")
    )

    overall = sub.select(
        pl.len().alias("n_rows"),
        any_comp.mean().alias("comp_any_cov"),
        pl.col("bm").is_not_null().mean().alias("bm_cov"),
        pl.col("gpa").is_not_null().mean().alias("gpa_cov"),
        pl.col("sue").is_not_null().mean().alias("sue_cov"),
        (pl.col("has_shortint") == 1).mean().alias("si_cov"),
        pl.col("comp_is_rdq_fallback").sum().alias("n_univ_rows_rdq_fallback"),
    ).row(0, named=True)

    # Confirm shortintadj never leaked into output schema
    assert "shortintadj" not in df.columns
    assert "splitadjdate" not in df.columns

    report = {
        "window": "1993-01-01..2017-12-31",
        "locked_test_untouched": True,
        "panel_rows": len(df),
        "panel_cols": len(df.columns),
        "comp_raw_features": list(COMP_RAW_FEATURE_COLUMNS),
        "shortint_raw_features": list(SHORTINT_RAW_FEATURE_COLUMNS),
        "pit_audit": pit_audit,
        "overall_1993_2017": overall,
        "by_year": by_yr.to_dicts(),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }

    out_path = Path("docs/reports/phase1_5_audit.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"\n=== PHASE 1.5 COVERAGE & HYGIENE AUDIT (1993-2017, {report['elapsed_seconds']}s) ===")
    print(f"PIT Audit: {json.dumps(pit_audit)}")
    print(f"Overall: {json.dumps(overall)}")
    print(f"\n{'Yr':>4} {'CompAny':>8} {'BM':>7} {'GPA':>7} {'SUE':>7} {'SI':>7} {'dSIR1m':>7} {'HTB_P1':>7} {'HTB_SI':>7} {'RDQ_fb':>8}")
    for r in by_yr.to_dicts():
        print(
            f"{r['year']:4d} {r['comp_any_cov']:8.2%} {r['bm_cov']:7.2%} {r['gpa_cov']:7.2%} "
            f"{r['sue_cov']:7.2%} {r['si_cov']:7.2%} {r['d_sir_1m_cov']:7.2%} "
            f"{r['med_htb_p1']:7.1f} {r['med_htb_si']:7.1f} {r['n_univ_rows_rdq_fallback']:8d}"
        )
    print(f"\nSaved cache: {cache_path}")
    print(f"Saved audit: {out_path}")


if __name__ == "__main__":
    main()
