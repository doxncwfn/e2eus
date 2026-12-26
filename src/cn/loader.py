"""Strict temporal Vault guard & loader for src/cn (Vault >= 2024-07-01 locked)."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import polars as pl

from cn.config import RAW_PANEL_PATH, VAULT_START


def assert_vault_locked(
    df: pl.DataFrame,
    date_col: str = "trade_date",
    cutoff: date = VAULT_START,
) -> None:
    """Raise ValueError if any date in ``df[date_col]`` reaches or exceeds ``cutoff``."""
    if len(df) == 0 or date_col not in df.columns:
        return
    mx = df[date_col].max()
    if mx is not None and mx >= cutoff:
        raise ValueError(f"CN VAULT VIOLATION: max({date_col})={mx} >= cutoff={cutoff}")


def drop_vault_exit_labels(
    df: pl.DataFrame,
    exit_col: str = "exit_date",
    cutoff: date = VAULT_START,
    label_cols: tuple[str, ...] = ("fwd_ret", "r_res", "y_huber", "y_rank"),
) -> pl.DataFrame:
    """Null out forward labels whose realized ``exit_date`` crosses into the locked Vault (>= cutoff)."""
    if exit_col not in df.columns or len(df) == 0:
        return df
    cut_lit = pl.lit(cutoff, dtype=df.schema[exit_col])
    ok_exit = pl.col(exit_col).is_null() | (pl.col(exit_col) < cut_lit)
    exprs: list[pl.Expr] = []
    for c in label_cols:
        if c in df.columns:
            exprs.append(
                pl.when(ok_exit).then(pl.col(c)).otherwise(pl.lit(None, dtype=pl.Float64)).alias(c)
            )
    exprs.append(
        pl.when(ok_exit)
        .then(pl.col(exit_col))
        .otherwise(pl.lit(None, dtype=df.schema[exit_col]))
        .alias(exit_col)
    )
    if "label_censored" in df.columns:
        exprs.append(
            pl.when(ok_exit).then(pl.col("label_censored")).otherwise(pl.lit(True)).alias("label_censored")
        )
    if "label_status" in df.columns:
        exprs.append(
            pl.when(ok_exit).then(pl.col("label_status")).otherwise(pl.lit("censored")).alias("label_status")
        )
    return df.with_columns(exprs)


def load_cn_panel(
    path: str | Path = RAW_PANEL_PATH,
    start_date: date | None = None,
    end_date: date | None = None,
    allow_vault: bool = False,
    symbols: list[str] | None = None,
    columns: list[str] | None = None,
) -> pl.DataFrame:
    """Load China A-share daily panel with hard Vault guard (>= 2024-07-01 blocked)."""
    if not allow_vault:
        if end_date is not None and end_date >= VAULT_START:
            raise ValueError(
                f"CN VAULT LOCKED: end_date={end_date} >= VAULT_START={VAULT_START}. "
                "Pass allow_vault=True only in Phase 4 one-shot evaluation."
            )

    lf = pl.scan_parquet(str(path))
    if not allow_vault:
        lf = lf.filter(pl.col("trade_date") < pl.lit(VAULT_START))
    if start_date is not None:
        lf = lf.filter(pl.col("trade_date") >= pl.lit(start_date))
    if end_date is not None and (allow_vault or end_date < VAULT_START):
        lf = lf.filter(pl.col("trade_date") <= pl.lit(end_date))
    if symbols is not None:
        lf = lf.filter(pl.col("symbol").is_in(symbols))
    if columns is not None:
        lf = lf.select(columns)

    df = lf.collect().sort(["trade_date", "symbol"])
    if not allow_vault:
        assert_vault_locked(df, "trade_date", VAULT_START)
    return df
