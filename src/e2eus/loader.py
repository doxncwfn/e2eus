"""Phase 2 data loader with hard guard blocking locked test dates & exit dates >= 2018-01-01."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import polars as pl

from e2eus.config import (
    DEFAULT_DATA_PATH,
    DEFAULT_FF48_PATH,
    HORIZON,
    LOCKED_TEST_START,
    PHASE2_DEFAULT_END_DATE,
    START_DATE,
)
from e2eus.labels import STATUS_CENSORED
from e2eus.pipeline import run_phase1_full

_LABEL_COLS = ("fwd_ret_5d", "r_res", "y_rank", "y_win", "y_vol")


def drop_locked_exit_labels(
    df: pl.DataFrame,
    cutoff: date = LOCKED_TEST_START,
) -> pl.DataFrame:
    """Drop/mask any label whose ``label_exit_date >= cutoff`` (Phase 2 Step 0.2)."""
    if "label_exit_date" not in df.columns or len(df) == 0:
        return df

    bad_exit = pl.col("label_exit_date").is_not_null() & (pl.col("label_exit_date") >= pl.lit(cutoff))
    exprs: list[pl.Expr] = []
    for c in _LABEL_COLS:
        if c in df.columns:
            exprs.append(
                pl.when(bad_exit)
                .then(pl.lit(None, dtype=pl.Float64))
                .otherwise(pl.col(c))
                .alias(c)
            )
    if "label_status" in df.columns:
        exprs.append(
            pl.when(bad_exit).then(pl.lit("censored")).otherwise(pl.col("label_status")).alias("label_status")
        )
    if "label_status_code" in df.columns:
        exprs.append(
            pl.when(bad_exit)
            .then(pl.lit(STATUS_CENSORED, dtype=pl.Int8))
            .otherwise(pl.col("label_status_code"))
            .alias("label_status_code")
        )
    if "label_censored" in df.columns:
        exprs.append(
            pl.when(bad_exit).then(pl.lit(True)).otherwise(pl.col("label_censored")).alias("label_censored")
        )
    exprs.append(
        pl.when(bad_exit)
        .then(pl.lit(None, dtype=pl.Date))
        .otherwise(pl.col("label_exit_date"))
        .alias("label_exit_date")
    )

    out = df.with_columns(exprs)
    # Hard verification: zero non-null labels may exit on/after cutoff
    remaining = out.filter(
        pl.col("label_exit_date").is_not_null() & (pl.col("label_exit_date") >= pl.lit(cutoff))
    )
    if len(remaining) > 0:
        raise AssertionError(f"Found {len(remaining)} labels exiting >= {cutoff} after masking")
    return out


def guard_phase2_dates(
    df: pl.DataFrame,
    allow_locked_test: bool = False,
    date_col: str = "dlycaldt",
) -> pl.DataFrame:
    """Assert no locked test dates (>= 2018-01-01) and drop any labels exiting >= 2018-01-01."""
    if allow_locked_test or len(df) == 0:
        return df
    max_dt = df[date_col].max()
    if max_dt is not None and max_dt >= LOCKED_TEST_START:
        raise ValueError(
            f"Locked test period blocked in Phase 2 loader: found {date_col}={max_dt} "
            f">= {LOCKED_TEST_START}. Pass allow_locked_test=True only for final one-shot test."
        )
    return drop_locked_exit_labels(df, cutoff=LOCKED_TEST_START)


def load_phase2_panel(
    parquet_path: str | Path = DEFAULT_DATA_PATH,
    ff48_path: str | Path = DEFAULT_FF48_PATH,
    start_date: date = START_DATE,
    end_date: date | None = None,
    horizon: int = HORIZON,
    allow_locked_test: bool = False,
    delist_stress_100pct: bool = False,
    delist_reasons_path: str | Path | None = None,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Load Phase 1 panel for Phase 2 development, blocking dates & exit labels >= 2018-01-01 by default."""
    if not allow_locked_test:
        if end_date is not None and end_date >= LOCKED_TEST_START:
            raise ValueError(
                f"Locked test period blocked in Phase 2 loader: requested end_date={end_date} "
                f">= {LOCKED_TEST_START}. Pass allow_locked_test=True only for final one-shot test."
            )
        effective_end = PHASE2_DEFAULT_END_DATE if end_date is None else end_date
    else:
        effective_end = end_date

    df_panel, audit = run_phase1_full(
        parquet_path=parquet_path,
        ff48_path=ff48_path,
        start_date=start_date,
        end_date=effective_end,
        horizon=horizon,
        delist_stress_100pct=delist_stress_100pct,
        delist_reasons_path=delist_reasons_path,
    )
    df_panel = guard_phase2_dates(df_panel, allow_locked_test=allow_locked_test)
    return df_panel, audit
