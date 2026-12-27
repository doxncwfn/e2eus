"""Section 1: CRSP CIZ (dsf_v2) ingestion, delisting hygiene, and Nasdaq volume adjustment."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import polars as pl

from e2eus.config import (
    CIZ_PERF_DELACTION_TYPES,
    CIZ_PERF_DELREASON_TYPES,
    DELIST_FALLBACK_NASDAQ,
    DELIST_FALLBACK_NYSE_AMEX,
    DELIST_STRESS_RETURN,
    ELIGIBLE_CONDITIONAL_TYPES,
    ELIGIBLE_ISSUER_TYPES,
    ELIGIBLE_TRADING_STATUS,
    NASDAQ_DIV_2002_2003,
    NASDAQ_DIV_CUTOFF_1,
    NASDAQ_DIV_CUTOFF_2,
    NASDAQ_DIV_CUTOFF_3,
    NASDAQ_DIV_FEB_DEC2001,
    NASDAQ_DIV_POST_2003,
    NASDAQ_DIV_PRE_FEB2001,
    REQUIRED_CIZ_COLUMNS,
    START_DATE,
)

_DECIMAL_FLOAT_COLS = (
    "dlyprc",
    "dlyopen",
    "dlyhigh",
    "dlylow",
    "dlyclose",
    "dlybid",
    "dlyask",
    "dlyret",
    "dlyvol",
    "shrout",
    "dlycap",
    "dlyprevcap",
    "dlyfacprc",
)


def nasdaq_vol_divisor_expr(
    date_col: str = "dlycaldt",
    exch_col: str = "eff_primaryexch",
) -> pl.Expr:
    """Return pre-2004 Nasdaq volume divisor expression (Gao & Ritter 2010 / Anderson & Dyl 2005).

    Breakpoints (applied strictly when ``exch_col == 'Q'``):
      - ``< 2001-02-01``: 2.0
      - ``2001-02-01 .. 2001-12-31``: 1.8
      - ``2002-01-01 .. 2003-12-31``: 1.6
      - ``>= 2004-01-01``: 1.0
    """
    dt = pl.col(date_col)
    is_nasdaq = pl.col(exch_col) == "Q"
    return (
        pl.when(is_nasdaq & (dt < pl.lit(NASDAQ_DIV_CUTOFF_1)))
        .then(pl.lit(NASDAQ_DIV_PRE_FEB2001))
        .when(is_nasdaq & (dt < pl.lit(NASDAQ_DIV_CUTOFF_2)))
        .then(pl.lit(NASDAQ_DIV_FEB_DEC2001))
        .when(is_nasdaq & (dt < pl.lit(NASDAQ_DIV_CUTOFF_3)))
        .then(pl.lit(NASDAQ_DIV_2002_2003))
        .otherwise(pl.lit(NASDAQ_DIV_POST_2003))
    )


def perf_delist_expr(columns: list[str] | set[str]) -> tuple[pl.Expr, str]:
    """Map CIZ delisting flags/reasons to legacy SIZ 500-599 performance-related delistings.

    When ``delactiontype`` and ``delreasontype`` (from CIZ ``stkdelists``) are present,
    matches explicitly against ``CIZ_PERF_DELACTION_TYPES`` / ``CIZ_PERF_DELREASON_TYPES``
    (never imputing non-performance reasons such as ``MRG``, ``EXG``, ``MVE``).

    When running on bare ``dsf_v2`` (which lacks ``stkdelists`` reason fields), uses the
    documented Option B proxy: ``dlydelflg == 'Y' & dlyprcflg IN ('DP', 'DM') & dlydistretflg == 'NO'``.
    """
    if "delactiontype" in columns and "delreasontype" in columns:
        expr = (pl.col("dlydelflg") == "Y") & (
            pl.col("delactiontype").is_in(list(CIZ_PERF_DELACTION_TYPES))
            | pl.col("delreasontype").is_in(list(CIZ_PERF_DELREASON_TYPES))
        )
        return expr.fill_null(False), "ciz_reason_codes"

    expr = (
        (pl.col("dlydelflg") == "Y")
        & pl.col("dlyprcflg").is_in(["DP", "DM"])
        & (pl.col("dlydistretflg") == "NO")
    )
    return expr.fill_null(False), "dsf_v2_proxy"


def apply_ciz_hygiene(
    df: pl.DataFrame,
    delist_stress_100pct: bool = False,
) -> pl.DataFrame:
    """Apply Section 1 CIZ hygiene rules to a raw/filtered dsf_v2 DataFrame.

    Rules implemented (strictly point-in-time, no look-ahead):
      1. Cast Decimal price/return/volume/cap/factor columns to Float64.
      2. Sort deterministically by ``['permno', 'dlycaldt']``.
      3. Enforce security & status eligibility: ``sharetype == 'NS'``, ``securitytype == 'EQTY'``,
         ``securitysubtype == 'COM'``, ``usincflg == 'Y'``, ``issuertype IN ('ACOR', 'CORP')``,
         ``primaryexch IN ('N', 'A', 'Q')``, ``conditionaltype == 'RW'``, ``tradingstatusflg == 'A'``.
      4. Carry forward ``primaryexch``, eligibility, and ``ticker`` from the prior trading day
         on ``dlydelflg == 'Y'`` rows (CIZ sets them to 'X' / 'N/A' / null on delisting rows).
      5. Preserve non-null ``dlyret`` verbatim (zero double-counting of delisting returns).
      6. Impute performance-related missing delisting returns (SIZ 500-599 equivalent):
         - Default: ``-30%`` (NYSE/AMEX) or ``-55%`` (Nasdaq).
         - Stress (``delist_stress_100pct=True``): ``-100%`` for all imputed cases.
      7. Apply pre-2004 Nasdaq volume divisor to obtain ``adj_vol`` and ``adj_dollar_vol``.
      8. Convert ``dlycap`` / ``dlyprevcap`` from ``$thousands`` to dollars.
    """
    cast_exprs = [pl.col(c).cast(pl.Float64) for c in _DECIMAL_FLOAT_COLS if c in df.columns]

    is_common_expr = (
        (pl.col("sharetype") == "NS")
        & (pl.col("securitytype") == "EQTY")
        & (pl.col("securitysubtype") == "COM")
        & (pl.col("usincflg") == "Y")
        & pl.col("issuertype").is_in(list(ELIGIBLE_ISSUER_TYPES))
        & pl.col("primaryexch").is_in(["N", "A", "Q"])
        & pl.col("conditionaltype").is_in(list(ELIGIBLE_CONDITIONAL_TYPES))
        & pl.col("tradingstatusflg").is_in(list(ELIGIBLE_TRADING_STATUS))
    )

    perf_expr, perf_mode = perf_delist_expr(df.columns)
    has_ticker = "ticker" in df.columns

    nyse_amex_fallback = DELIST_STRESS_RETURN if delist_stress_100pct else DELIST_FALLBACK_NYSE_AMEX
    nasdaq_fallback = DELIST_STRESS_RETURN if delist_stress_100pct else DELIST_FALLBACK_NASDAQ

    carry_exprs = [
        pl.when(pl.col("dlydelflg") == "Y")
        .then(pl.col("primaryexch").shift(1).over("permno"))
        .otherwise(pl.col("primaryexch"))
        .alias("eff_primaryexch"),
        pl.when(pl.col("dlydelflg") == "Y")
        .then(pl.col("is_common_raw").shift(1).over("permno").fill_null(False))
        .otherwise(pl.col("is_common_raw"))
        .alias("eff_is_common"),
    ]
    if has_ticker:
        carry_exprs.append(
            pl.when(pl.col("dlydelflg") == "Y")
            .then(pl.col("ticker").shift(1).over("permno"))
            .otherwise(pl.col("ticker"))
            .alias("eff_ticker")
        )
    else:
        carry_exprs.append(pl.lit(None, dtype=pl.String).alias("eff_ticker"))

    out = (
        df.with_columns(cast_exprs)
        .sort(["permno", "dlycaldt"])
        .with_columns(
            is_common_expr.fill_null(False).alias("is_common_raw"),
            perf_expr.alias("is_perf_delist"),
            pl.lit(perf_mode).alias("delist_reason_mode"),
        )
        .with_columns(carry_exprs)
        .with_columns(
            (
                pl.col("is_perf_delist")
                & pl.col("dlyret").is_null()
                & pl.col("eff_primaryexch").is_in(["N", "A", "Q"])
            ).alias("is_delist_imputed"),
        )
        .with_columns(
            pl.when(pl.col("dlyret").is_not_null())
            .then(pl.col("dlyret"))
            .when(pl.col("is_delist_imputed") & pl.col("eff_primaryexch").is_in(["N", "A"]))
            .then(pl.lit(nyse_amex_fallback))
            .when(pl.col("is_delist_imputed") & (pl.col("eff_primaryexch") == "Q"))
            .then(pl.lit(nasdaq_fallback))
            .otherwise(pl.lit(None, dtype=pl.Float64))
            .alias("dlyret_clean"),
            nasdaq_vol_divisor_expr().alias("nasdaq_vol_divisor"),
        )
        .with_columns(
            (pl.col("dlyvol") / pl.col("nasdaq_vol_divisor")).alias("adj_vol"),
            (pl.col("dlyprc") * (pl.col("dlyvol") / pl.col("nasdaq_vol_divisor"))).alias(
                "adj_dollar_vol"
            ),
            # Verified against US.parquet: dlyprc * shrout / dlycap == 1.0 -> dlycap is $thousands
            (pl.col("dlycap") * 1000.0).alias("mktcap"),
            (pl.col("dlyprevcap") * 1000.0).alias("prev_mktcap"),
            # Verified against AAPL 2015-03-13: shrout * 1000 = raw shares matching raw shortint
            (
                (pl.col("shrout") * 1000.0).alias("shares_out")
                if "shrout" in df.columns
                else pl.lit(None, dtype=pl.Float64).alias("shares_out")
            ),
        )
    )
    return out


def _load_delist_reasons(delist_reasons_path: str | Path) -> pl.DataFrame | None:
    """Load optional CIZ stkdelists reason table (parquet or csv) normalized to (permno, dlycaldt)."""
    rp = Path(delist_reasons_path)
    if not rp.exists():
        return None
    if rp.suffix.lower() == ".csv":
        rdf = pl.read_csv(str(rp), try_parse_dates=True)
    else:
        rdf = pl.read_parquet(str(rp))

    if "dlycaldt" not in rdf.columns:
        if "deldlydt" in rdf.columns:
            rdf = rdf.rename({"deldlydt": "dlycaldt"})
        elif "delistingdt" in rdf.columns:
            rdf = rdf.rename({"delistingdt": "dlycaldt"})
    required = {"permno", "dlycaldt", "delactiontype", "delreasontype"}
    if not required.issubset(set(rdf.columns)):
        raise ValueError(
            f"delist_reasons_path={rp} missing required columns: {sorted(required - set(rdf.columns))}"
        )
    return rdf.select(
        pl.col("permno").cast(pl.Int32),
        pl.col("dlycaldt").cast(pl.Date),
        pl.col("delactiontype").cast(pl.String),
        pl.col("delreasontype").cast(pl.String),
    ).unique(subset=["permno", "dlycaldt"], keep="last")


def load_and_clean_ciz(
    parquet_path: str | Path,
    start_date: date = START_DATE,
    end_date: date | None = None,
    permnos: list[int] | None = None,
    delist_stress_100pct: bool = False,
    delist_reasons_path: str | Path | None = None,
) -> pl.DataFrame:
    """Load CRSP CIZ ``dsf_v2`` Parquet with projection pushdown and apply Section 1 hygiene.

    If ``delist_reasons_path`` is supplied and exists, left-joins CIZ ``delactiontype`` and
    ``delreasontype`` onto ``['permno', 'dlycaldt']`` prior to hygiene. Otherwise uses the
    documented ``dsf_v2`` proxy and records ``delist_reason_mode='dsf_v2_proxy'``.
    """
    p = Path(parquet_path)
    if not p.exists():
        raise FileNotFoundError(f"CRSP CIZ parquet not found: {p}")

    lf = pl.scan_parquet(str(p)).select(list(REQUIRED_CIZ_COLUMNS))

    cond = pl.col("dlycaldt") >= pl.lit(start_date)
    if end_date is not None:
        cond = cond & (pl.col("dlycaldt") <= pl.lit(end_date))
    if permnos is not None:
        cond = cond & pl.col("permno").is_in(permnos)

    raw_df = lf.filter(cond).collect()
    if delist_reasons_path is not None:
        reasons_df = _load_delist_reasons(delist_reasons_path)
        if reasons_df is not None:
            raw_df = raw_df.join(reasons_df, on=["permno", "dlycaldt"], how="left")
    return apply_ciz_hygiene(raw_df, delist_stress_100pct=delist_stress_100pct)
