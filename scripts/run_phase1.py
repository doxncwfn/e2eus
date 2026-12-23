"""CLI entrypoint to run the full Phase 1 (1993-2025) Data Audit."""

from __future__ import annotations

import json
import time
from pathlib import Path

from e2eus.config import DEFAULT_DATA_PATH, DEFAULT_FF48_PATH, START_DATE
from e2eus.pipeline import run_phase1_full


def main() -> None:
    t0 = time.perf_counter()
    df_final, audit = run_phase1_full(
        parquet_path=DEFAULT_DATA_PATH,
        ff48_path=DEFAULT_FF48_PATH,
        start_date=START_DATE,
    )
    elapsed = time.perf_counter() - t0
    audit["panel_rows"] = len(df_final)
    audit["panel_cols"] = len(df_final.columns)
    audit["elapsed_seconds"] = round(elapsed, 2)

    out_dir = Path("docs/reports")
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "phase1_audit.json"
    report_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")

    print("=== PHASE 1 DATA AUDIT SUMMARY ===")
    print(json.dumps(audit, indent=2))
    print(f"Saved audit JSON to {report_path}")


if __name__ == "__main__":
    main()
