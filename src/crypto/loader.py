"""Strict temporal Vault guard & loader for src/crypto (Vault >= 2025-07-01 locked)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import polars as pl

from crypto.config import RAW_PANEL_PATH, VAULT_START


def _ensure_utc(ts: datetime) -> datetime:
    if ts.tzinfo is None:
        return ts.replace(tzinfo=UTC)
    return ts.astimezone(UTC)


def assert_vault_locked(df: pl.DataFrame, ts_col: str = "bar_open_ts", cutoff: datetime = VAULT_START) -> None:
    """Raise ValueError if any timestamp in ``df[ts_col]`` reaches or exceeds ``cutoff``."""
    if len(df) == 0:
        return
    mx = df[ts_col].max()
    if mx is None:
        return
    mx_utc = _ensure_utc(mx) if isinstance(mx, datetime) else mx
    cut_utc = _ensure_utc(cutoff)
    if mx_utc >= cut_utc:
        raise ValueError(f"CRYPTO VAULT VIOLATION: max({ts_col})={mx_utc} >= cutoff={cut_utc}")


def drop_vault_exit_labels(
    df: pl.DataFrame,
    exit_col: str = "exit_ts",
    cutoff: datetime = VAULT_START,
    label_cols: tuple[str, ...] = ("fwd_ret_total", "r_res", "y_huber", "y_rank"),
) -> pl.DataFrame:
    """Null out forward labels whose ``exit_ts`` crosses into the locked Vault (>= cutoff)."""
    if exit_col not in df.columns:
        return df
    cut_lit = pl.lit(_ensure_utc(cutoff)).cast(df.schema[exit_col])
    ok_exit = pl.col(exit_col).is_null() | (pl.col(exit_col) < cut_lit)
    exprs = []
    for c in label_cols:
        if c in df.columns:
            exprs.append(pl.when(ok_exit).then(pl.col(c)).otherwise(pl.lit(None, dtype=pl.Float64)).alias(c))
    exprs.append(pl.when(ok_exit).then(pl.col(exit_col)).otherwise(pl.lit(None, dtype=df.schema[exit_col])).alias(exit_col))
    return df.with_columns(exprs)


def load_um_8h_panel(
    path: str | Path = RAW_PANEL_PATH,
    start_ts: datetime | None = None,
    end_ts: datetime | None = None,
    allow_vault: bool = False,
    symbols: list[str] | None = None,
    columns: list[str] | None = None,
) -> pl.DataFrame:
    """Load Binance USD-M 8h bar panel with hard Vault guard (>= 2025-07-01 blocked)."""
    vault_utc = _ensure_utc(VAULT_START)
    if not allow_vault:
        if end_ts is None:
            end_ts = vault_utc
        else:
            end_utc = _ensure_utc(end_ts)
            if end_utc >= vault_utc:
                raise ValueError(
                    f"CRYPTO VAULT LOCKED: end_ts={end_utc} >= VAULT_START={vault_utc}. Pass allow_vault=True only in Phase 4."
                )

    lf = pl.scan_parquet(str(path))
    ts_dtype = lf.collect_schema()["bar_open_ts"]
    if not allow_vault:
        lf = lf.filter(pl.col("bar_open_ts") < pl.lit(vault_utc).cast(ts_dtype))
    if start_ts is not None:
        lf = lf.filter(pl.col("bar_open_ts") >= pl.lit(_ensure_utc(start_ts)).cast(ts_dtype))
    if end_ts is not None and (allow_vault or _ensure_utc(end_ts) < vault_utc):
        lf = lf.filter(pl.col("bar_open_ts") <= pl.lit(_ensure_utc(end_ts)).cast(ts_dtype))
    if symbols is not None:
        lf = lf.filter(pl.col("symbol").is_in(symbols))
    if columns is not None:
        lf = lf.select(columns)

    df = lf.collect().sort(["bar_open_ts", "symbol"])
    if not allow_vault:
        assert_vault_locked(df, "bar_open_ts", vault_utc)
    return df
