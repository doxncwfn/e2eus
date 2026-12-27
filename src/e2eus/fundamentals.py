"""Phase 1.5: Strictly point-in-time Compustat Quarterly (fundq) alignment & feature engineering."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import numpy as np
import polars as pl

from e2eus.config import (
    COMP_RAW_FEATURE_COLUMNS,
    FUNDQ_RDQ_FALLBACK_CAL_DAYS,
    FUNDQ_STALENESS_CAL_DAYS,
)
from e2eus.features import compute_gauss_rank_cross_sectional

_FAR_FUTURE_DATE = date(9999, 12, 31)
_COMP_STALE_COLS = (
    "ceqq",
    "niq_ttm",
    "gpa",
    "roa",
    "asset_growth",
    "sales_growth",
    "sue",
)


def shift_dates_by_trading_days(
    dates_int: np.ndarray,
    trading_calendar_int: np.ndarray,
    n_days: int,
) -> np.ndarray:
    """Shift each epoch-day date forward by ``n_days`` trading days strictly after the date.

    If ``n_days == 0``, returns ``dates_int`` unchanged.
    If the shifted trading day falls after ``trading_calendar_int[-1]``, returns ``-1`` (null)
    so truncated-prefix runs never see future effective dates.
    """
    if n_days == 0:
        return dates_int.astype(np.int32, copy=True)
    out = np.full(len(dates_int), -1, dtype=np.int32)
    cal = np.asarray(trading_calendar_int, dtype=np.int32)
    if len(cal) == 0 or len(dates_int) == 0:
        return out
    valid = dates_int >= 0
    if not np.any(valid):
        return out
    idx = np.searchsorted(cal, dates_int[valid], side="right") + (n_days - 1)
    in_bounds = idx < len(cal)
    valid_pos = np.flatnonzero(valid)
    out[valid_pos[in_bounds]] = cal[idx[in_bounds]]
    return out


def prepare_compustat_pit(
    fundq_df: pl.DataFrame,
    ccm_df: pl.DataFrame,
    trading_calendar: np.ndarray,
    end_date: date | None = None,
    rdq_fallback_cal_days: int = FUNDQ_RDQ_FALLBACK_CAL_DAYS,
    leak_align_datadate: bool = False,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Link Compustat ``fundq`` to CRSP ``permno`` via CCM strictly point-in-time.

    Rules:
      - NOTE (Restatement Caveat): standard Compustat ``comp.fundq`` contains final restated values,
        NOT as-first-reported Compustat Snapshot (``co_afnd``). If a ``pointdate`` column is present,
        rows with ``pointdate > end_date`` are strictly filtered out when ``end_date`` is provided.
      - Filter ``indfmt='INDL'``, ``datafmt='STD'``, ``popsrc='D'``, ``consol='C'``, ``curcdq='USD'``.
      - Effective date: ``rdq + 1 trading day`` when ``rdq`` is valid (non-null and ``>= datadate``);
        otherwise conservative fallback ``datadate + 90 calendar days``.
      - When ``end_date`` is provided, strictly drop any row with ``effective_date > end_date``.
      - Link via CCM: ``linktype in ('LU', 'LC')``, ``linkprim in ('P', 'C')``,
        ``linkdt <= effective_date <= linkenddt`` (null ``linkenddt`` treated as far future).
      - Deduplicate ``(permno, effective_date)`` deterministically (latest ``datadate``,
        ``linkprim == 'P'`` over ``'C'``, ``linktype == 'LC'`` over ``'LU'``, ``gvkey`` asc).
      - Enforce monotonically increasing ``datadate`` along ``(permno, effective_date)`` so late-arriving
        older quarters never overwrite fresher quarters or break prefix-invariance.
    """
    # 1) Standard Compustat filters (+ optional Snapshot pointdate guard when present)
    fq = fundq_df
    if end_date is not None and "pointdate" in fq.columns:
        fq = fq.filter(pl.col("pointdate").cast(pl.Date) <= pl.lit(end_date))
    fq = fq.filter(
        (pl.col("indfmt") == "INDL")
        & (pl.col("datafmt") == "STD")
        & (pl.col("popsrc") == "D")
        & (pl.col("consol") == "C")
        & (pl.col("curcdq") == "USD")
        & pl.col("gvkey").is_not_null()
        & pl.col("datadate").is_not_null()
    )

    n_filtered = len(fq)
    if n_filtered == 0:
        empty = pl.DataFrame(
            schema={
                "permno": pl.Int32,
                "effective_date": pl.Date,
                "comp_datadate": pl.Date,
                "is_rdq_fallback": pl.Boolean,
                "ceqq": pl.Float64,
                "niq_ttm": pl.Float64,
                "gpa": pl.Float64,
                "roa": pl.Float64,
                "asset_growth": pl.Float64,
                "sales_growth": pl.Float64,
                "sue": pl.Float64,
            }
        )
        return empty, {"n_filtered": 0, "n_rdq_fallback": 0, "n_linked": 0, "n_pit_rows": 0}

    # 2) Effective date (rdq + 1 trading day, or datadate + 90 calendar days fallback)
    if leak_align_datadate:
        # Deliberate planted-leak mode ONLY for tests/test_leakage.py
        fq = fq.with_columns(
            pl.col("datadate").cast(pl.Date).alias("effective_date"),
            pl.lit(False).alias("is_rdq_fallback"),
        )
        n_rdq_fallback = 0
        n_rdq_lt_dd = 0
    else:
        cal_list = trading_calendar.tolist() if isinstance(trading_calendar, np.ndarray) else list(trading_calendar)
        cal_int = np.asarray(
            pl.Series(cal_list, dtype=pl.Date).to_physical().to_numpy(),
            dtype=np.int32,
        )
        cal_int = np.unique(cal_int)

        dd_date = fq["datadate"].cast(pl.Date)
        rdq_date = fq["rdq"].cast(pl.Date)
        valid_rdq_mask = (rdq_date.is_not_null() & (rdq_date >= dd_date)).fill_null(False)
        n_rdq_lt_dd = int((rdq_date.is_not_null() & (rdq_date < dd_date)).fill_null(False).sum())

        rdq_int = np.where(
            valid_rdq_mask.to_numpy(),
            rdq_date.to_physical().fill_null(-1).to_numpy().astype(np.int32),
            -1,
        )
        rdq_plus1_int = shift_dates_by_trading_days(rdq_int, cal_int, n_days=1)

        fq = fq.with_columns(
            pl.Series("__rdq_p1_int__", rdq_plus1_int, dtype=pl.Int32),
            (~valid_rdq_mask).alias("is_rdq_fallback"),
        ).with_columns(
            pl.when(~pl.col("is_rdq_fallback"))
            .then(
                pl.when(pl.col("__rdq_p1_int__") >= 0)
                .then(pl.col("__rdq_p1_int__").cast(pl.Date))
                .otherwise(pl.lit(None, dtype=pl.Date))
            )
            .otherwise(pl.col("datadate") + timedelta(days=rdq_fallback_cal_days))
            .alias("effective_date")
        ).drop("__rdq_p1_int__")
        n_rdq_fallback = int(fq["is_rdq_fallback"].sum())

    fq = fq.filter(pl.col("effective_date").is_not_null())
    if end_date is not None:
        fq = fq.filter(pl.col("effective_date") <= pl.lit(end_date))

    # 3) Filter CCM link table
    ccm = (
        ccm_df.filter(
            pl.col("linktype").is_in(["LU", "LC"])
            & pl.col("linkprim").is_in(["P", "C"])
            & pl.col("lpermno").is_not_null()
            & pl.col("gvkey").is_not_null()
        )
        .select(
            pl.col("gvkey").cast(pl.String),
            pl.col("lpermno").cast(pl.Int32).alias("permno"),
            pl.col("linktype").cast(pl.String),
            pl.col("linkprim").cast(pl.String),
            pl.col("linkdt").cast(pl.Date).fill_null(date(1900, 1, 1)),
            pl.col("linkenddt").cast(pl.Date).fill_null(_FAR_FUTURE_DATE),
        )
    )

    # 4) Link fundq -> permno on gvkey with strict date bounds
    linked = (
        fq.with_columns(pl.col("gvkey").cast(pl.String))
        .join(ccm, on="gvkey", how="inner")
        .filter(
            (pl.col("effective_date") >= pl.col("linkdt"))
            & (pl.col("effective_date") <= pl.col("linkenddt"))
        )
    )
    n_linked = len(linked)
    if n_linked == 0:
        empty = pl.DataFrame(
            schema={
                "permno": pl.Int32,
                "effective_date": pl.Date,
                "comp_datadate": pl.Date,
                "is_rdq_fallback": pl.Boolean,
                "ceqq": pl.Float64,
                "niq_ttm": pl.Float64,
                "gpa": pl.Float64,
                "roa": pl.Float64,
                "asset_growth": pl.Float64,
                "sales_growth": pl.Float64,
                "sue": pl.Float64,
            }
        )
        return empty, {
            "n_filtered": n_filtered,
            "n_rdq_fallback": n_rdq_fallback,
            "n_rdq_lt_datadate": n_rdq_lt_dd,
            "n_linked": 0,
            "n_pit_rows": 0,
        }

    # 5) Deterministic dedup on (permno, effective_date):
    #    prefer latest datadate, linkprim='P' > 'C', linktype='LC' > 'LU', non-fallback rdq,
    #    non-null niq/ceqq, latest fyr (handles fiscal year-end change duplicates), fqtr, gvkey asc
    has_fyr = "fyr" in linked.columns
    has_fqtr = "fqtr" in linked.columns
    linked = (
        linked.with_columns(
            pl.when(pl.col("linkprim") == "P").then(1).otherwise(0).alias("__lp_rk__"),
            pl.when(pl.col("linktype") == "LC").then(1).otherwise(0).alias("__lt_rk__"),
            pl.when(~pl.col("is_rdq_fallback")).then(1).otherwise(0).alias("__rdq_rk__"),
            pl.col("niq").is_not_null().cast(pl.Int8).alias("__has_niq__"),
            pl.col("ceqq").is_not_null().cast(pl.Int8).alias("__has_ceqq__"),
            (pl.col("fyr").fill_null(-1) if has_fyr else pl.lit(-1)).alias("__fyr_rk__"),
            (pl.col("fqtr").fill_null(-1) if has_fqtr else pl.lit(-1)).alias("__fqtr_rk__"),
        )
        .sort(
            [
                "permno",
                "effective_date",
                "datadate",
                "__lp_rk__",
                "__lt_rk__",
                "__rdq_rk__",
                "__has_niq__",
                "__has_ceqq__",
                "__fyr_rk__",
                "__fqtr_rk__",
                "gvkey",
            ],
            descending=[False, False, False, False, False, False, False, False, False, False, True],
        )
        .unique(subset=["permno", "effective_date"], keep="last", maintain_order=True)
        .sort(["permno", "effective_date"])
    )

    # 6) Enforce strictly increasing datadate along effective_date (discard late-arriving older quarters)
    linked = linked.with_columns(
        pl.col("datadate").cum_max().shift(1).over("permno").alias("__prev_max_dd__")
    ).filter(
        pl.col("__prev_max_dd__").is_null() | (pl.col("datadate") > pl.col("__prev_max_dd__"))
    )

    # 7) Compute strictly causal TTM, YoY growth, profitability, and SUE per permno
    rev_expr = pl.coalesce([pl.col("revtq").cast(pl.Float64), pl.col("saleq").cast(pl.Float64)])
    atq_expr = pl.col("atq").cast(pl.Float64)
    ceqq_expr = pl.col("ceqq").cast(pl.Float64)
    cogsq_expr = pl.col("cogsq").cast(pl.Float64)
    niq_expr = pl.col("niq").cast(pl.Float64)
    eps_expr = pl.col("epspiq").cast(pl.Float64)
    ajex_expr = pl.col("ajexq").cast(pl.Float64)

    q = (
        linked.sort(["permno", "effective_date"])
        .with_columns(
            rev_expr.alias("__rev_q__"),
            atq_expr.alias("__atq__"),
            ceqq_expr.alias("__ceqq__"),
            cogsq_expr.alias("__cogsq__"),
            niq_expr.alias("__niq__"),
            pl.when(eps_expr.is_not_null() & ajex_expr.is_not_null() & (ajex_expr > 0.0))
            .then(eps_expr / ajex_expr)
            .otherwise(pl.lit(None, dtype=pl.Float64))
            .alias("__eps_adj__"),
            (pl.col("datadate") - pl.col("datadate").shift(3).over("permno"))
            .dt.total_days()
            .alias("__span_3q__"),
            (pl.col("datadate") - pl.col("datadate").shift(4).over("permno"))
            .dt.total_days()
            .alias("__span_4q__"),
        )
        .with_columns(
            # Valid 4-quarter TTM span (roughly 240..410 calendar days)
            (pl.col("__span_3q__").is_not_null() & (pl.col("__span_3q__") >= 240) & (pl.col("__span_3q__") <= 410)).alias("__ok_ttm__"),
            # Valid YoY lag span (roughly 320..410 calendar days)
            (pl.col("__span_4q__").is_not_null() & (pl.col("__span_4q__") >= 320) & (pl.col("__span_4q__") <= 410)).alias("__ok_yoy__"),
        )
        .with_columns(
            pl.when(pl.col("__ok_ttm__"))
            .then(pl.col("__niq__").rolling_sum(window_size=4, min_samples=4).over("permno"))
            .otherwise(pl.lit(None, dtype=pl.Float64))
            .alias("niq_ttm"),
            pl.when(pl.col("__ok_ttm__"))
            .then(pl.col("__rev_q__").rolling_sum(window_size=4, min_samples=4).over("permno"))
            .otherwise(pl.lit(None, dtype=pl.Float64))
            .alias("__rev_ttm__"),
            pl.when(pl.col("__ok_ttm__"))
            .then(pl.col("__cogsq__").rolling_sum(window_size=4, min_samples=4).over("permno"))
            .otherwise(pl.lit(None, dtype=pl.Float64))
            .alias("__cogs_ttm__"),
            pl.col("__atq__").shift(4).over("permno").alias("__atq_lag4__"),
            pl.col("__rev_q__").shift(4).over("permno").alias("__rev_lag4__"),
            pl.col("__eps_adj__").shift(4).over("permno").alias("__eps_lag4__"),
        )
        .with_columns(
            pl.when(pl.col("__atq__").is_not_null() & (pl.col("__atq__") > 0.0) & pl.col("__rev_ttm__").is_not_null() & pl.col("__cogs_ttm__").is_not_null())
            .then((pl.col("__rev_ttm__") - pl.col("__cogs_ttm__")) / pl.col("__atq__"))
            .otherwise(pl.lit(None, dtype=pl.Float64))
            .alias("gpa"),
            pl.when(pl.col("__atq__").is_not_null() & (pl.col("__atq__") > 0.0) & pl.col("niq_ttm").is_not_null())
            .then(pl.col("niq_ttm") / pl.col("__atq__"))
            .otherwise(pl.lit(None, dtype=pl.Float64))
            .alias("roa"),
            pl.when(pl.col("__ok_yoy__") & pl.col("__atq__").is_not_null() & pl.col("__atq_lag4__").is_not_null() & (pl.col("__atq_lag4__") > 0.0))
            .then((pl.col("__atq__") - pl.col("__atq_lag4__")) / pl.col("__atq_lag4__"))
            .otherwise(pl.lit(None, dtype=pl.Float64))
            .alias("asset_growth"),
            pl.when(pl.col("__ok_yoy__") & pl.col("__rev_q__").is_not_null() & pl.col("__rev_lag4__").is_not_null() & (pl.col("__rev_lag4__").abs() > 1e-6))
            .then((pl.col("__rev_q__") - pl.col("__rev_lag4__")) / pl.col("__rev_lag4__").abs())
            .otherwise(pl.lit(None, dtype=pl.Float64))
            .alias("sales_growth"),
            pl.when(pl.col("__ok_yoy__") & pl.col("__eps_adj__").is_not_null() & pl.col("__eps_lag4__").is_not_null())
            .then(pl.col("__eps_adj__") - pl.col("__eps_lag4__"))
            .otherwise(pl.lit(None, dtype=pl.Float64))
            .alias("__d_eps__"),
        )
        .with_columns(
            pl.col("__d_eps__")
            .rolling_std(window_size=8, min_samples=4)
            .over("permno")
            .alias("__d_eps_std__"),
        )
        .with_columns(
            pl.when(pl.col("__d_eps__").is_not_null() & pl.col("__d_eps_std__").is_not_null() & (pl.col("__d_eps_std__") > 1e-8))
            .then(pl.col("__d_eps__") / pl.col("__d_eps_std__"))
            .otherwise(pl.lit(None, dtype=pl.Float64))
            .alias("sue"),
        )
        .select(
            [
                "permno",
                "effective_date",
                pl.col("datadate").cast(pl.Date).alias("comp_datadate"),
                "is_rdq_fallback",
                pl.col("__ceqq__").alias("ceqq"),
                "niq_ttm",
                "gpa",
                "roa",
                "asset_growth",
                "sales_growth",
                "sue",
            ]
        )
        .sort(["permno", "effective_date"])
    )

    audit = {
        "n_filtered": n_filtered,
        "n_rdq_fallback": n_rdq_fallback,
        "n_rdq_lt_datadate": n_rdq_lt_dd,
        "n_linked": n_linked,
        "n_pit_rows": len(q),
    }
    return q, audit


def join_compustat_to_daily(
    df_daily: pl.DataFrame,
    fundq_pit_df: pl.DataFrame,
    staleness_cal_days: int = FUNDQ_STALENESS_CAL_DAYS,
) -> pl.DataFrame:
    """Backward as-of join PIT Compustat onto daily CRSP panel with 180-day staleness cap."""
    daily_s = df_daily.sort(["permno", "dlycaldt"])
    pit_s = fundq_pit_df.sort(["permno", "effective_date"])

    joined = daily_s.join_asof(
        pit_s,
        left_on="dlycaldt",
        right_on="effective_date",
        by="permno",
        strategy="backward",
    )

    is_fresh = (
        pl.col("effective_date").is_not_null()
        & ((pl.col("dlycaldt") - pl.col("effective_date")).dt.total_days() <= staleness_cal_days)
    )

    stale_mask_exprs = [
        pl.when(is_fresh).then(pl.col(c)).otherwise(pl.lit(None, dtype=pl.Float64)).alias(c)
        for c in _COMP_STALE_COLS
    ]

    out = (
        joined.with_columns(
            *stale_mask_exprs,
            pl.when(is_fresh).then(pl.col("is_rdq_fallback").fill_null(False)).otherwise(pl.lit(False)).alias("comp_is_rdq_fallback"),
        )
        .drop("is_rdq_fallback")
        .with_columns(
            # Verified unit conversion: Compustat $millions * 1e6 / CRSP mktcap ($)
            pl.when(pl.col("ceqq").is_not_null() & (pl.col("ceqq") > 0.0) & pl.col("mktcap").is_not_null() & (pl.col("mktcap") > 0.0))
            .then((pl.col("ceqq") * 1e6) / pl.col("mktcap"))
            .otherwise(pl.lit(None, dtype=pl.Float64))
            .alias("bm"),
            pl.when(pl.col("niq_ttm").is_not_null() & pl.col("mktcap").is_not_null() & (pl.col("mktcap") > 0.0))
            .then((pl.col("niq_ttm") * 1e6) / pl.col("mktcap"))
            .otherwise(pl.lit(None, dtype=pl.Float64))
            .alias("ey"),
        )
        .drop(["effective_date", "ceqq", "niq_ttm"])
    )

    # Cross-sectional GaussRank strictly on can_open per date
    mask_col = "can_open" if "can_open" in out.columns else "in_universe"
    in_u = compute_gauss_rank_cross_sectional(
        out.filter(pl.col(mask_col)),
        feature_cols=COMP_RAW_FEATURE_COLUMNS,
        date_col="dlycaldt",
        tie_col="permno",
        prefix="gr_",
    )
    gr_cols = ["permno", "dlycaldt", *[f"gr_{c}" for c in COMP_RAW_FEATURE_COLUMNS]]
    return out.join(in_u.select(gr_cols), on=["permno", "dlycaldt"], how="left").sort(
        ["dlycaldt", "permno"]
    )
