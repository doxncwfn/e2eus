"""Phase 1.5: Strictly point-in-time Compustat Short Interest (sec_shortint) & HTB upgrade."""

from __future__ import annotations

from datetime import date

import numpy as np
import polars as pl

from e2eus.config import (
    HTB_SHORTINT_QUANTILE,
    SHORTINT_LAG_TRADING_DAYS,
    SHORTINT_RAW_FEATURE_COLUMNS,
    SHORTINT_STALENESS_CAL_DAYS,
)
from e2eus.features import compute_gauss_rank_cross_sectional
from e2eus.fundamentals import shift_dates_by_trading_days

_FAR_FUTURE_DATE = date(9999, 12, 31)


def prepare_shortint_pit(
    si_df: pl.DataFrame,
    ccm_df: pl.DataFrame,
    trading_calendar: np.ndarray,
    end_date: date | None = None,
    lag_trading_days: int = SHORTINT_LAG_TRADING_DAYS,
) -> pl.DataFrame:
    """Link raw ``shortint`` (NEVER ``shortintadj``) to CRSP ``permno`` via CCM with +10 trading day lag.

    Rules:
      - Drop null ``gvkey`` or null ``shortint`` rows.
      - NEVER read or use ``shortintadj`` (backward-looking split adjustment causes look-ahead).
      - Effective date: ``datadate + lag_trading_days`` trading days (default ``10``).
      - When ``end_date`` is provided, strictly drop any row with ``effective_date > end_date``.
      - CCM link: ``linktype in ('LU', 'LC')``, ``linkprim in ('P', 'C')``,
        ``linkdt <= effective_date <= linkenddt``, preferring exact ``iid == liid`` match.
      - Deduplicate ``(permno, effective_date)`` deterministically.
    """
    # Select strictly raw shortint columns; intentionally ignore shortintadj & splitadjdate
    keep_si = ["gvkey", "iid", "datadate", "shortint"]
    si = si_df.select([c for c in keep_si if c in si_df.columns]).filter(
        pl.col("gvkey").is_not_null()
        & pl.col("datadate").is_not_null()
        & pl.col("shortint").is_not_null()
    ).with_columns(
        pl.col("gvkey").cast(pl.String),
        pl.col("datadate").cast(pl.Date),
        pl.col("shortint").cast(pl.Float64).alias("shortint_raw"),
        (pl.col("iid").cast(pl.String).fill_null("") if "iid" in si_df.columns else pl.lit("")).alias("__si_iid__"),
    )

    if len(si) == 0:
        return pl.DataFrame(
            schema={
                "permno": pl.Int32,
                "effective_date": pl.Date,
                "si_datadate": pl.Date,
                "shortint_raw": pl.Float64,
            }
        )

    cal_list = trading_calendar.tolist() if isinstance(trading_calendar, np.ndarray) else list(trading_calendar)
    cal_int = np.asarray(
        pl.Series(cal_list, dtype=pl.Date).to_physical().to_numpy(),
        dtype=np.int32,
    )
    cal_int = np.unique(cal_int)
    dd_int = si["datadate"].to_physical().to_numpy().astype(np.int32)
    eff_int = shift_dates_by_trading_days(dd_int, cal_int, n_days=lag_trading_days)

    si = (
        si.with_columns(pl.Series("__eff_int__", eff_int, dtype=pl.Int32))
        .filter(pl.col("__eff_int__") >= 0)
        .with_columns(pl.col("__eff_int__").cast(pl.Date).alias("effective_date"))
        .drop("__eff_int__")
    )
    if end_date is not None:
        si = si.filter(pl.col("effective_date") <= pl.lit(end_date))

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
            pl.col("liid").cast(pl.String).fill_null("").alias("__liid__") if "liid" in ccm_df.columns else pl.lit("").alias("__liid__"),
            pl.col("linktype").cast(pl.String),
            pl.col("linkprim").cast(pl.String),
            pl.col("linkdt").cast(pl.Date).fill_null(date(1900, 1, 1)),
            pl.col("linkenddt").cast(pl.Date).fill_null(_FAR_FUTURE_DATE),
        )
    )

    linked = (
        si.join(ccm, on="gvkey", how="inner")
        .filter(
            (pl.col("effective_date") >= pl.col("linkdt"))
            & (pl.col("effective_date") <= pl.col("linkenddt"))
        )
    )
    if len(linked) == 0:
        return pl.DataFrame(
            schema={
                "permno": pl.Int32,
                "effective_date": pl.Date,
                "si_datadate": pl.Date,
                "shortint_raw": pl.Float64,
            }
        )

    out = (
        linked.with_columns(
            (pl.col("__si_iid__") == pl.col("__liid__")).cast(pl.Int8).alias("__iid_match__"),
            pl.when(pl.col("linkprim") == "P").then(1).otherwise(0).alias("__lp_rk__"),
            pl.when(pl.col("linktype") == "LC").then(1).otherwise(0).alias("__lt_rk__"),
        )
        .sort(
            ["permno", "effective_date", "datadate", "__iid_match__", "__lp_rk__", "__lt_rk__", "gvkey"],
            descending=[False, False, False, False, False, False, True],
        )
        .unique(subset=["permno", "effective_date"], keep="last")
        .select(
            [
                "permno",
                "effective_date",
                pl.col("datadate").alias("si_datadate"),
                "shortint_raw",
            ]
        )
        .sort(["permno", "effective_date"])
    )
    return out


def join_shortint_to_daily(
    df_daily: pl.DataFrame,
    df_clean_splits: pl.DataFrame,
    si_pit_df: pl.DataFrame,
    staleness_cal_days: int = SHORTINT_STALENESS_CAL_DAYS,
    htb_quantile: float = HTB_SHORTINT_QUANTILE,
) -> pl.DataFrame:
    """Backward as-of join PIT Short Interest with forward split adjustment (strictly <= t) & HTB upgrade.

    Never uses ``dlycumfacpr`` or ``shortintadj``: builds forward cumulative split factor
    ``fwd_cum_split[t] = exp(cum_sum(ln(dlyfacprc)))`` from start of history to ``t`` only,
    then adjusts raw ``shortint`` across ``(si_datadate, t]``.
    """
    # Strictly causal forward cumulative split factor per permno
    splits = (
        df_clean_splits.filter(pl.col("dlydelflg") == "N")
        .select(
            [
                "permno",
                "dlycaldt",
                pl.when(pl.col("dlyfacprc").is_not_null() & (pl.col("dlyfacprc") > 0.0))
                .then(pl.col("dlyfacprc").cast(pl.Float64))
                .otherwise(pl.lit(1.0))
                .alias("__fac__"),
            ]
        )
        .sort(["permno", "dlycaldt"])
        .with_columns(
            pl.col("__fac__").log().cum_sum().over("permno").exp().alias("__fwd_cum_split__")
        )
        .select(["permno", "dlycaldt", "__fwd_cum_split__"])
    )

    # Attach fwd_cum_split at settlement si_datadate (backward as-of)
    si_with_split = (
        si_pit_df.sort(["permno", "si_datadate"])
        .join_asof(
            splits.rename({"dlycaldt": "__split_dt__", "__fwd_cum_split__": "__fwd_cum_split_si__"}),
            left_on="si_datadate",
            right_on="__split_dt__",
            by="permno",
            strategy="backward",
        )
        .with_columns(pl.col("__fwd_cum_split_si__").fill_null(1.0))
        .drop("__split_dt__")
        .sort(["permno", "effective_date"])
    )

    # Attach fwd_cum_split at date t onto daily panel, then join_asof PIT shortint
    daily_s = (
        df_daily.sort(["permno", "dlycaldt"])
        .join(splits, on=["permno", "dlycaldt"], how="left")
        .with_columns(pl.col("__fwd_cum_split__").fill_null(1.0))
        .join_asof(
            si_with_split,
            left_on="dlycaldt",
            right_on="effective_date",
            by="permno",
            strategy="backward",
        )
    )

    # Staleness cap: 45 calendar days from settlement si_datadate
    is_fresh = (
        pl.col("si_datadate").is_not_null()
        & ((pl.col("dlycaldt") - pl.col("si_datadate")).dt.total_days() <= staleness_cal_days)
    )

    # Staleness warning when short interest source ends far before panel max date (e.g. 2025 cutoff)
    max_si_dt = si_with_split["si_datadate"].max() if len(si_with_split) > 0 else None
    max_px_dt = df_daily["dlycaldt"].max() if len(df_daily) > 0 else None
    if max_si_dt is not None and max_px_dt is not None:
        gap_days = (max_px_dt - max_si_dt).days
        if gap_days > staleness_cal_days:
            import warnings
            warnings.warn(
                f"Short interest coverage drought: max si_datadate={max_si_dt} lags panel max_date={max_px_dt} by {gap_days}d (> {staleness_cal_days}d).",
                RuntimeWarning,
                stacklevel=2,
            )

    # Forward split-adjusted shortint at date t strictly from splits in (si_datadate, t]
    si_pit_t_expr = (
        pl.when(is_fresh & pl.col("shortint_raw").is_not_null() & (pl.col("__fwd_cum_split_si__") > 0.0))
        .then(pl.col("shortint_raw") * (pl.col("__fwd_cum_split__") / pl.col("__fwd_cum_split_si__")))
        .otherwise(pl.lit(None, dtype=pl.Float64))
    )

    shares_ok = pl.col("shares_out").is_not_null() & (pl.col("shares_out") > 0.0)
    adv_sh_ok = pl.col("adv_20_shares").is_not_null() & (pl.col("adv_20_shares") > 0.0)

    out = (
        daily_s.with_columns(si_pit_t_expr.alias("shortint_pit_t"))
        .with_columns(
            pl.when(pl.col("shortint_pit_t").is_not_null() & shares_ok)
            .then(pl.col("shortint_pit_t") / pl.col("shares_out"))
            .otherwise(pl.lit(None, dtype=pl.Float64))
            .alias("sir"),
            pl.when(pl.col("shortint_pit_t").is_not_null() & adv_sh_ok)
            .then(pl.col("shortint_pit_t") / pl.col("adv_20_shares"))
            .otherwise(pl.lit(None, dtype=pl.Float64))
            .alias("dtc"),
        )
        .with_columns(
            pl.col("sir").is_not_null().cast(pl.Int8).alias("has_shortint"),
        )
        .drop(["effective_date", "shortint_raw", "__fwd_cum_split__", "__fwd_cum_split_si__"])
    )

    # Exact trading-day lag changes in SIR (1m = 21 trading days, 3m = 63 trading days)
    cal = out.select("dlycaldt").unique().sort("dlycaldt")
    cal_lag = cal.with_columns(
        pl.col("dlycaldt").shift(21).alias("__dt_m21__"),
        pl.col("dlycaldt").shift(63).alias("__dt_m63__"),
    )
    sir_lut = out.select(["permno", "dlycaldt", "sir"])
    out = (
        out.join(cal_lag, on="dlycaldt", how="left")
        .join(
            sir_lut.rename({"dlycaldt": "__dt_m21__", "sir": "__sir_m21__"}),
            on=["permno", "__dt_m21__"],
            how="left",
        )
        .join(
            sir_lut.rename({"dlycaldt": "__dt_m63__", "sir": "__sir_m63__"}),
            on=["permno", "__dt_m63__"],
            how="left",
        )
        .with_columns(
            (pl.col("sir") - pl.col("__sir_m21__")).alias("d_sir_1m"),
            (pl.col("sir") - pl.col("__sir_m63__")).alias("d_sir_3m"),
        )
        .drop(["__dt_m21__", "__dt_m63__", "__sir_m21__", "__sir_m63__"])
    )

    # Cross-sectional GaussRank strictly on can_open per date
    mask_col = "can_open" if "can_open" in out.columns else "in_universe"
    in_u = compute_gauss_rank_cross_sectional(
        out.filter(pl.col(mask_col)),
        feature_cols=SHORTINT_RAW_FEATURE_COLUMNS,
        date_col="dlycaldt",
        tie_col="permno",
        prefix="gr_",
    )
    gr_cols = ["permno", "dlycaldt", *[f"gr_{c}" for c in SHORTINT_RAW_FEATURE_COLUMNS]]
    out = out.join(in_u.select(gr_cols), on=["permno", "dlycaldt"], how="left")

    # Upgraded HTB short-only flag: top decile of SIR or DTC when has_shortint == 1;
    # fall back to Phase 1 is_htb heuristic when has_shortint == 0.
    cuts = (
        out.filter(pl.col(mask_col) & (pl.col("has_shortint") == 1))
        .group_by("dlycaldt")
        .agg(
            pl.col("sir").quantile(htb_quantile).alias("__sir_q90__"),
            pl.col("dtc").quantile(htb_quantile).alias("__dtc_q90__"),
        )
    )
    fallback_htb = pl.col("is_htb").fill_null(False) if "is_htb" in out.columns else pl.lit(False)
    out = (
        out.join(cuts, on="dlycaldt", how="left")
        .with_columns(
            pl.when(pl.col("has_shortint") == 1)
            .then(
                (
                    (pl.col("__sir_q90__").is_not_null() & (pl.col("sir") >= pl.col("__sir_q90__")))
                    | (pl.col("__dtc_q90__").is_not_null() & (pl.col("dtc") >= pl.col("__dtc_q90__")))
                ).fill_null(False)
            )
            .otherwise(fallback_htb)
            .alias("htb_shortint")
        )
        .drop(["__sir_q90__", "__dtc_q90__"])
        .sort(["dlycaldt", "permno"])
    )
    return out
