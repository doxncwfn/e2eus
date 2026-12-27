"""Orchestrators for Phase 1 strictly causal pipeline and full Data Audit."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import polars as pl

from e2eus.config import (
    DEFAULT_CCM_PATH,
    DEFAULT_DATA_PATH,
    DEFAULT_FF48_PATH,
    DEFAULT_FUNDQ_PATH,
    DEFAULT_SHORTINT_PATH,
    DEFAULT_STKDELISTS_PATH,
    ELIGIBLE_CONDITIONAL_TYPES,
    ELIGIBLE_ISSUER_TYPES,
    ELIGIBLE_TRADING_STATUS,
    HORIZON,
    LOCKED_TEST_START,
    PHASE2_DEFAULT_END_DATE,
    SHORTINT_LAG_TRADING_DAYS,
    START_DATE,
)
from e2eus.features import compute_features
from e2eus.fundamentals import join_compustat_to_daily, prepare_compustat_pit
from e2eus.ingestion import load_and_clean_ciz
from e2eus.labels import (
    compute_exposures,
    compute_forward_returns,
    residualize_and_build_targets,
)
from e2eus.short_interest import join_shortint_to_daily, prepare_shortint_pit
from e2eus.universe import build_universe


def run_phase1_features_and_exposures(
    parquet_path: str | Path = DEFAULT_DATA_PATH,
    ff48_path: str | Path = DEFAULT_FF48_PATH,
    start_date: date = START_DATE,
    end_date: date | None = None,
    permnos: list[int] | None = None,
    delist_stress_100pct: bool = False,
    held_permnos_by_date: dict[date, set[int]] | None = None,
    delist_reasons_path: str | Path | None = None,
) -> pl.DataFrame:
    """Run strictly causal Phase 1 steps (<= end_date): ingestion, universe, features, exposures X_t.

    This entrypoint is used directly by the Section 8.2 Prefix-Invariance Leakage Test.
    """
    eff_delist_path = delist_reasons_path if delist_reasons_path is not None else (
        DEFAULT_STKDELISTS_PATH if DEFAULT_STKDELISTS_PATH.exists() else None
    )
    df_clean = load_and_clean_ciz(
        parquet_path=parquet_path,
        start_date=start_date,
        end_date=end_date,
        permnos=permnos,
        delist_stress_100pct=delist_stress_100pct,
        delist_reasons_path=eff_delist_path,
    )
    df_univ = build_universe(df_clean, held_permnos_by_date=held_permnos_by_date)
    df_feat = compute_features(df_clean, df_univ, ff48_path=ff48_path)
    df_exp = compute_exposures(df_clean, df_feat)
    return df_exp


def run_phase1_5_features_and_exposures(
    parquet_path: str | Path = DEFAULT_DATA_PATH,
    ff48_path: str | Path = DEFAULT_FF48_PATH,
    ccm_path: str | Path = DEFAULT_CCM_PATH,
    fundq_path: str | Path = DEFAULT_FUNDQ_PATH,
    shortint_path: str | Path = DEFAULT_SHORTINT_PATH,
    start_date: date = START_DATE,
    end_date: date | None = PHASE2_DEFAULT_END_DATE,
    permnos: list[int] | None = None,
    allow_locked_test: bool = False,
    leak_align_datadate: bool = False,
    shortint_lag_days: int = SHORTINT_LAG_TRADING_DAYS,
    fundq_df_override: pl.DataFrame | None = None,
    shortint_df_override: pl.DataFrame | None = None,
    return_pit_audit: bool = False,
) -> pl.DataFrame | tuple[pl.DataFrame, dict[str, Any]]:
    """Run strictly causal Phase 1.5 pipeline (CRSP + Compustat PIT + Short Interest PIT).

    Hard-blocks dates >= 2018-01-01 when ``allow_locked_test=False``.
    """
    if not allow_locked_test:
        if end_date is None or end_date >= LOCKED_TEST_START:
            raise ValueError(
                f"Locked test period blocked in Phase 1.5: end_date={end_date} >= {LOCKED_TEST_START}"
            )

    df_clean = load_and_clean_ciz(
        parquet_path=parquet_path,
        start_date=start_date,
        end_date=end_date,
        permnos=permnos,
    )
    df_univ = build_universe(df_clean)
    df_feat = compute_features(df_clean, df_univ, ff48_path=ff48_path)
    df_exp = compute_exposures(df_clean, df_feat)

    trading_cal = df_clean.select("dlycaldt").unique().sort("dlycaldt")["dlycaldt"].to_numpy()
    ccm_df = pl.read_parquet(str(ccm_path))

    # Load Compustat strictly <= end_date (keep 1988+ history for TTM / YoY / 8q SUE warm-up)
    if fundq_df_override is not None:
        fq_raw = fundq_df_override
    else:
        fq_lf = pl.scan_parquet(str(fundq_path))
        if end_date is not None:
            fq_lf = fq_lf.filter(pl.col("datadate") <= pl.lit(end_date))
        fq_raw = fq_lf.collect()

    fq_pit, fq_audit = prepare_compustat_pit(
        fq_raw,
        ccm_df,
        trading_calendar=trading_cal,
        end_date=end_date,
        leak_align_datadate=leak_align_datadate,
    )
    df_merged = join_compustat_to_daily(df_exp, fq_pit)

    # Load Short Interest strictly <= end_date (NEVER select shortintadj)
    if shortint_df_override is not None:
        si_raw = shortint_df_override
    else:
        si_lf = pl.scan_parquet(str(shortint_path)).select(["gvkey", "iid", "datadate", "shortint"])
        if end_date is not None:
            si_lf = si_lf.filter(pl.col("datadate") <= pl.lit(end_date))
        si_raw = si_lf.collect()

    si_pit = prepare_shortint_pit(
        si_raw,
        ccm_df,
        trading_calendar=trading_cal,
        end_date=end_date,
        lag_trading_days=shortint_lag_days,
    )
    df_merged = join_shortint_to_daily(df_merged, df_clean, si_pit)

    if return_pit_audit:
        pit_audit = {
            "compustat": fq_audit,
            "n_shortint_pit_rows": len(si_pit),
            "shortint_lag_trading_days": shortint_lag_days,
            "leak_align_datadate": leak_align_datadate,
        }
        return df_merged, pit_audit
    return df_merged


def _collect_imputed_delistings_in_universe(
    df_clean: pl.DataFrame,
    df_final: pl.DataFrame,
) -> list[dict[str, Any]]:
    """List every imputed performance delisting whose permno was in the universe."""
    # Map each permno to its last active in_universe date and count of affected delist-truncated rows
    univ_hist = (
        df_final.filter(pl.col("in_universe"))
        .group_by("permno")
        .agg(
            pl.col("dlycaldt").max().alias("last_in_universe_date"),
            pl.col("label_delist_truncated").sum().alias("n_affected_univ_rows"),
        )
    )
    imputed = (
        df_clean.filter(pl.col("is_delist_imputed"))
        .join(univ_hist, on="permno", how="inner")
        .sort(["dlycaldt", "permno"])
    )
    cases: list[dict[str, Any]] = []
    for r in imputed.to_dicts():
        # Include any imputed delisting that was either active in universe near delist
        # (truncated label) or whose last_in_universe_date is recorded
        last_dt = r["last_in_universe_date"]
        del_dt = r["dlycaldt"]
        gap_days = (del_dt - last_dt).days if (last_dt is not None and del_dt is not None) else None
        if r["n_affected_univ_rows"] > 0 or (gap_days is not None and gap_days <= 30):
            cases.append(
                {
                    "permno": int(r["permno"]),
                    "ticker": r["eff_ticker"],
                    "delist_date": str(del_dt),
                    "last_in_universe_date": str(last_dt),
                    "gap_calendar_days": int(gap_days) if gap_days is not None else None,
                    "eff_primaryexch": r["eff_primaryexch"],
                    "dlyprcflg": r["dlyprcflg"],
                    "dlyretmissflg": r["dlyretmissflg"],
                    "dlydistretflg": r["dlydistretflg"],
                    "imputed_ret": float(r["dlyret_clean"]),
                    "n_affected_univ_rows": int(r["n_affected_univ_rows"]),
                }
            )
    return cases


def reconcile_universe_labels(df_in_univ: pl.DataFrame) -> dict[str, Any]:
    """Exactly reconcile in_universe rows = valid + unfilled + censored + sum(other_by_reason)."""
    status_counts_df = df_in_univ.group_by("label_status").len().sort("label_status")
    status_counts = {r["label_status"]: int(r["len"]) for r in status_counts_df.to_dicts()}

    univ_rows_total = len(df_in_univ)
    label_valid = status_counts.get("valid", 0)
    label_unfilled = status_counts.get("unfilled", 0)
    label_censored = status_counts.get("censored", 0)
    other_by_reason = {
        k: v for k, v in sorted(status_counts.items()) if k not in ("valid", "unfilled", "censored")
    }
    label_other_total = sum(other_by_reason.values())
    reconciled_sum = label_valid + label_unfilled + label_censored + label_other_total
    if reconciled_sum != univ_rows_total:
        raise AssertionError(
            f"Label reconciliation failed: total={univ_rows_total} vs "
            f"valid+unfilled+censored+other={reconciled_sum} (counts={status_counts})"
        )
    return {
        "univ_rows_total": univ_rows_total,
        "label_valid_in_universe": label_valid,
        "label_unfilled_in_universe": label_unfilled,
        "label_censored_in_universe": label_censored,
        "label_other_total_in_universe": label_other_total,
        "label_other_by_reason": other_by_reason,
        "label_reconciliation_diff": univ_rows_total - reconciled_sum,
    }


def run_phase1_full(
    parquet_path: str | Path = DEFAULT_DATA_PATH,
    ff48_path: str | Path = DEFAULT_FF48_PATH,
    start_date: date = START_DATE,
    end_date: date | None = None,
    horizon: int = HORIZON,
    delist_stress_100pct: bool = False,
    held_permnos_by_date: dict[date, set[int]] | None = None,
    delist_reasons_path: str | Path | None = None,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Run full Phase 1 pipeline (Sections 1-4) and return panel + Data Audit Summary."""
    eff_delist_path = delist_reasons_path if delist_reasons_path is not None else (
        DEFAULT_STKDELISTS_PATH if DEFAULT_STKDELISTS_PATH.exists() else None
    )
    df_clean = load_and_clean_ciz(
        parquet_path=parquet_path,
        start_date=start_date,
        end_date=end_date,
        delist_stress_100pct=delist_stress_100pct,
        delist_reasons_path=eff_delist_path,
    )
    df_univ = build_universe(df_clean, held_permnos_by_date=held_permnos_by_date)
    df_feat = compute_features(df_clean, df_univ, ff48_path=ff48_path)
    df_exp = compute_exposures(df_clean, df_feat)

    target_keys = df_univ.select(["permno", "dlycaldt"])
    df_fwd = compute_forward_returns(df_clean, horizon=horizon, target_keys=target_keys)
    df_panel = df_exp.join(df_fwd, on=["permno", "dlycaldt"], how="left")
    df_final, res_stats = residualize_and_build_targets(df_panel, horizon=horizon)

    # Universe daily stats
    univ_daily = (
        df_univ.filter(pl.col("in_universe"))
        .group_by("dlycaldt")
        .agg(
            pl.len().alias("n_univ"),
            pl.col("is_htb").sum().alias("n_htb"),
        )
        .sort("dlycaldt")
    )
    exit_count = int(df_univ["is_exiting"].sum())

    # Filter exclusion audit counts (Item 1) on NS/EQTY/COM/US/NAQ active rows
    base_common_active = df_clean.filter(
        (pl.col("dlydelflg") == "N")
        & (pl.col("sharetype") == "NS")
        & (pl.col("securitytype") == "EQTY")
        & (pl.col("securitysubtype") == "COM")
        & (pl.col("usincflg") == "Y")
        & pl.col("primaryexch").is_in(["N", "A", "Q"])
    )
    excl_issuertype = int(
        base_common_active.filter(~pl.col("issuertype").is_in(list(ELIGIBLE_ISSUER_TYPES)))
        .select(pl.len())
        .item()
    )
    excl_conditionaltype = int(
        base_common_active.filter(~pl.col("conditionaltype").is_in(list(ELIGIBLE_CONDITIONAL_TYPES)))
        .select(pl.len())
        .item()
    )
    excl_tradingstatus = int(
        base_common_active.filter(~pl.col("tradingstatusflg").is_in(list(ELIGIBLE_TRADING_STATUS)))
        .select(pl.len())
        .item()
    )
    ba_common_active = int(
        df_clean.filter(
            (pl.col("dlydelflg") == "N")
            & pl.col("is_common_raw")
            & (pl.col("dlyprcflg") == "BA")
        )
        .select(pl.len())
        .item()
    )
    missing_open_common_active = int(
        df_clean.filter(
            (pl.col("dlydelflg") == "N")
            & pl.col("is_common_raw")
            & pl.col("dlyopen").is_null()
        )
        .select(pl.len())
        .item()
    )

    # Delisting summary (Item 2)
    del_common = df_clean.filter((pl.col("dlydelflg") == "Y") & pl.col("eff_is_common"))
    total_del_all = int((df_clean["dlydelflg"] == "Y").sum())
    total_del_common = len(del_common)
    imputed_del_common = int(del_common["is_delist_imputed"].sum())
    imputed_del_by_exch = (
        del_common.filter(pl.col("is_delist_imputed"))
        .group_by("eff_primaryexch")
        .len()
        .sort("eff_primaryexch")
        .to_dicts()
    )
    imputed_in_univ_cases = _collect_imputed_delistings_in_universe(df_clean, df_final)
    delist_reason_mode = str(df_clean["delist_reason_mode"][0]) if len(df_clean) > 0 else "unknown"
    delist_reason_note = (
        "CIZ stkdelists delactiontype/delreasontype joined and mapped to legacy 500-599."
        if delist_reason_mode == "ciz_reason_codes"
        else "CIZ stkdelists reason codes not available locally; using dsf_v2 proxy (DP/DM & dist=NO)."
    )

    zero_or_null_sic_univ = int(
        df_final.filter(pl.col("in_universe") & (pl.col("siccd").is_null() | (pl.col("siccd") == 0)))
        .select(pl.len())
        .item()
    )
    ff48_nulls = int(df_final["ff48"].is_null().sum())

    # Exact label reconciliation (Item 5)
    in_u_final = df_final.filter(pl.col("in_universe"))
    reconcile = reconcile_universe_labels(in_u_final)
    label_delist_trunc_univ = int(in_u_final["label_delist_truncated"].sum())
    label_rolled_univ = int(in_u_final["label_rolled_forward"].sum())
    label_gap_spanned_univ = (
        int(in_u_final["label_gap_spanned"].sum()) if "label_gap_spanned" in in_u_final.columns else 0
    )
    exit_only_rows = int(df_final["exit_only"].sum()) if "exit_only" in df_final.columns else 0

    raw_date_min = df_clean["dlycaldt"].min()
    raw_date_max = df_clean["dlycaldt"].max()
    univ_date_min = univ_daily["dlycaldt"].min() if len(univ_daily) > 0 else None
    univ_date_max = univ_daily["dlycaldt"].max() if len(univ_daily) > 0 else None

    audit: dict[str, Any] = {
        "raw_rows_ingested": len(df_clean),
        "raw_date_range": (str(raw_date_min), str(raw_date_max)),
        "univ_date_range": (str(univ_date_min), str(univ_date_max)),
        "univ_trading_days": len(univ_daily),
        "univ_size_min": int(univ_daily["n_univ"].min()) if len(univ_daily) > 0 else 0,
        "univ_size_median": float(univ_daily["n_univ"].median()) if len(univ_daily) > 0 else 0.0,
        "univ_size_max": int(univ_daily["n_univ"].max()) if len(univ_daily) > 0 else 0,
        "univ_htb_median": float(univ_daily["n_htb"].median()) if len(univ_daily) > 0 else 0.0,
        "univ_exit_events": exit_count,
        "excl_issuertype_non_acor_corp": excl_issuertype,
        "excl_conditionaltype_non_rw": excl_conditionaltype,
        "excl_tradingstatus_non_a": excl_tradingstatus,
        "delist_reason_mode": delist_reason_mode,
        "delist_reason_note": delist_reason_note,
        "delist_stress_100pct": delist_stress_100pct,
        "total_delistings_all": total_del_all,
        "total_delistings_common": total_del_common,
        "imputed_delistings_common": imputed_del_common,
        "imputed_delistings_by_exch": imputed_del_by_exch,
        "imputed_delistings_in_universe_count": len(imputed_in_univ_cases),
        "imputed_delistings_in_universe": imputed_in_univ_cases,
        "ba_rows_common_active": ba_common_active,
        "missing_open_common_active": missing_open_common_active,
        "zero_or_null_sic_in_universe": zero_or_null_sic_univ,
        "ff48_nulls": ff48_nulls,
        "label_delist_truncated_in_universe": label_delist_trunc_univ,
        "label_rolled_forward_in_universe": label_rolled_univ,
        "label_gap_spanned_in_universe": label_gap_spanned_univ,
        "exit_only_rows": exit_only_rows,
        **reconcile,
        **res_stats,
    }
    return df_final, audit
