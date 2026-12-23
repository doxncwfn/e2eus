"""Fama-French 48 (FF48) industry classification parser & SIC mapper."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import polars as pl

_HEADER_RE = re.compile(r"^\s*(\d+)\s+([A-Za-z0-9]+)\s+(.*)$")
_RANGE_RE = re.compile(r"^\s*(\d{4})-(\d{4})\b")

FF48_OTHER_ID = 48
_MAX_SIC = 10000


def parse_siccodes48(path: str | Path) -> tuple[list[tuple[int, int, int]], dict[int, str]]:
    """Parse Ken French ``Siccodes48.txt`` into SIC ranges and industry short names.

    Returns:
        ranges: List of ``(sic_low, sic_high, industry_id)`` tuples with ``industry_id`` in 1..48.
        names: Mapping from ``industry_id`` -> short name (e.g. ``1 -> 'Agric'``).
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"FF48 SIC mapping file not found: {p}")

    ranges: list[tuple[int, int, int]] = []
    names: dict[int, str] = {}
    current_id: int | None = None

    with p.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            range_match = _RANGE_RE.match(line)
            if range_match and current_id is not None:
                lo = int(range_match.group(1))
                hi = int(range_match.group(2))
                ranges.append((lo, hi, current_id))
                continue

            header_match = _HEADER_RE.match(line)
            if header_match:
                ind_id = int(header_match.group(1))
                short_name = header_match.group(2)
                if 1 <= ind_id <= 48:
                    current_id = ind_id
                    names[ind_id] = short_name

    if len(names) != 48:
        raise ValueError(f"Expected 48 FF48 industries in {p}, found {len(names)}")
    return ranges, names


def build_ff48_lookup_table(path: str | Path) -> pl.DataFrame:
    """Build a complete SIC (0..9999) -> FF48 (1..48) Polars lookup table.

    Per Option B: ``siccd == 0`` or any unmapped SIC code maps to 48 ('Other').
    """
    ranges, _ = parse_siccodes48(path)
    lut = np.full(_MAX_SIC, FF48_OTHER_ID, dtype=np.int16)
    for lo, hi, ind_id in ranges:
        lo_c = max(0, lo)
        hi_c = min(_MAX_SIC - 1, hi)
        lut[lo_c : hi_c + 1] = ind_id
    return pl.DataFrame(
        {
            "siccd": np.arange(_MAX_SIC, dtype=np.int32),
            "ff48": lut,
        }
    )


def map_sic_to_ff48(
    df: pl.DataFrame,
    ff48_path: str | Path,
    sic_col: str = "siccd",
    out_col: str = "ff48",
) -> pl.DataFrame:
    """Attach non-null ``ff48`` industry ID (1..48) column via deterministic lookup join.

    ``null``, ``0``, negative, or out-of-range SIC codes map to 48 ('Other').
    """
    lut_df = build_ff48_lookup_table(ff48_path)
    key_col = "__sic_lut_key__"
    out = (
        df.with_columns(
            pl.when(pl.col(sic_col).is_not_null() & (pl.col(sic_col) >= 0) & (pl.col(sic_col) < _MAX_SIC))
            .then(pl.col(sic_col).cast(pl.Int32))
            .otherwise(pl.lit(0, dtype=pl.Int32))
            .alias(key_col)
        )
        .join(lut_df.rename({"siccd": key_col, "ff48": out_col}), on=key_col, how="left")
        .with_columns(pl.col(out_col).fill_null(FF48_OTHER_ID).cast(pl.Int16))
        .drop(key_col)
    )
    return out


def map_sic_to_ff48_expr(ff48_path: str | Path, col_name: str = "siccd") -> pl.Expr:
    """Return a Polars expression mapping ``col_name`` directly to FF48 ID (1..48).

    Unmapped, zero, or null values map to 48 ('Other').
    """
    ranges, _ = parse_siccodes48(ff48_path)
    expr: pl.Expr = pl.lit(FF48_OTHER_ID, dtype=pl.Int16)
    col = pl.col(col_name)
    for lo, hi, ind_id in reversed(ranges):
        if ind_id == FF48_OTHER_ID:
            continue
        expr = pl.when(col.is_not_null() & (col >= lo) & (col <= hi)).then(
            pl.lit(ind_id, dtype=pl.Int16)
        ).otherwise(expr)
    return expr
