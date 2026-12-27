"""Phase 1 Data Hygiene, Pre-Phase 2 Hardening & Label/Residualization Unit Tests."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from e2eus.config import (
    DEFAULT_DATA_PATH,
    DEFAULT_FF48_PATH,
    LOCKED_TEST_START,
    PHASE2_DEFAULT_END_DATE,
    START_DATE,
)
from e2eus.ff48 import map_sic_to_ff48, parse_siccodes48
from e2eus.ingestion import (
    apply_ciz_hygiene,
    load_and_clean_ciz,
    nasdaq_vol_divisor_expr,
)
from e2eus.labels import (
    STATUS_CENSORED,
    STATUS_OTHER_DELIST_NULL_RET,
    STATUS_OTHER_EXIT_NULL_RET,
    STATUS_OTHER_MID_NULL_RET,
    STATUS_UNFILLED,
    STATUS_VALID,
    _compute_fwd_returns_kernel,
    build_exposure_matrix,
    compute_forward_returns,
    qr_residualize_cross_section,
    residualize_and_build_targets,
)
from e2eus.loader import drop_locked_exit_labels, guard_phase2_dates, load_phase2_panel
from e2eus.pipeline import reconcile_universe_labels, run_phase1_full
from e2eus.universe import build_universe, compute_hysteresis_on_ranked


def _make_raw_ciz_df(
    rows: list[dict], extra_schema: dict | None = None
) -> pl.DataFrame:
    """Build a minimal valid CIZ DataFrame matching dsf_v2 column names/dtypes."""
    defaults = {
        "ticker": "TEST",
        "siccd": 7370,
        "sharetype": "NS",
        "securitytype": "EQTY",
        "securitysubtype": "COM",
        "usincflg": "Y",
        "issuertype": "CORP",
        "primaryexch": "N",
        "conditionaltype": "RW",
        "tradingstatusflg": "A",
        "dlyprc": 10.0,
        "dlyopen": 10.0,
        "dlyhigh": 10.5,
        "dlylow": 9.5,
        "dlyclose": 10.0,
        "dlyret": 0.01,
        "dlyprcflg": "TR",
        "dlydelflg": "N",
        "dlyretmissflg": "NA",
        "dlydistretflg": "NO",
        "dlyvol": 1_000_000.0,
        "dlycap": 100_000.0,
        "dlyprevcap": 99_000.0,
        "dlyfacprc": 1.0,
    }
    schema = {
        "permno": pl.Int32,
        "dlycaldt": pl.Date,
        "ticker": pl.String,
        "siccd": pl.Int32,
        "sharetype": pl.String,
        "securitytype": pl.String,
        "securitysubtype": pl.String,
        "usincflg": pl.String,
        "issuertype": pl.String,
        "primaryexch": pl.String,
        "conditionaltype": pl.String,
        "tradingstatusflg": pl.String,
        "dlyprc": pl.Float64,
        "dlyopen": pl.Float64,
        "dlyhigh": pl.Float64,
        "dlylow": pl.Float64,
        "dlyclose": pl.Float64,
        "dlyret": pl.Float64,
        "dlyprcflg": pl.String,
        "dlydelflg": pl.String,
        "dlyretmissflg": pl.String,
        "dlydistretflg": pl.String,
        "dlyvol": pl.Float64,
        "dlycap": pl.Float64,
        "dlyprevcap": pl.Float64,
        "dlyfacprc": pl.Float64,
    }
    if extra_schema:
        schema.update(extra_schema)
    full_rows = [{**defaults, **r} for r in rows]
    return pl.DataFrame(full_rows, schema=schema)


def test_ff48_parser_and_mapping() -> None:
    ranges, names = parse_siccodes48(DEFAULT_FF48_PATH)
    assert len(names) == 48
    assert len(ranges) > 100
    assert 48 in names

    df = pl.DataFrame({"siccd": [100, 7370, 0, None, 9999, -5]})
    mapped = map_sic_to_ff48(df, DEFAULT_FF48_PATH)
    assert mapped["ff48"].null_count() == 0
    vals = mapped["ff48"].to_list()
    assert vals[0] == 1  # Agric
    assert vals[2] == 48  # siccd == 0 -> Other
    assert vals[3] == 48  # null -> Other
    assert vals[4] == 48  # unmapped -> Other
    assert vals[5] == 48  # negative -> Other


def test_nasdaq_volume_divisor_breakpoints() -> None:
    df = pl.DataFrame(
        {
            "dlycaldt": [
                date(2001, 1, 31),
                date(2001, 2, 1),
                date(2001, 12, 31),
                date(2002, 1, 2),
                date(2003, 12, 31),
                date(2004, 1, 2),
                date(2000, 6, 15),
                date(2000, 6, 15),
            ],
            "eff_primaryexch": ["Q", "Q", "Q", "Q", "Q", "Q", "N", "A"],
        }
    )
    divs = df.select(nasdaq_vol_divisor_expr().alias("div"))["div"].to_list()
    assert divs == [2.0, 1.8, 1.8, 1.6, 1.6, 1.0, 1.0, 1.0]


def test_real_historical_delistings_no_double_counting_and_sivb_imputation() -> None:
    pnos = [23317, 11042, 80599, 68304, 11786]
    df = load_and_clean_ciz(
        DEFAULT_DATA_PATH,
        start_date=date(2001, 1, 1),
        end_date=date(2023, 6, 1),
        permnos=pnos,
    )
    del_rows = df.filter(pl.col("dlydelflg") == "Y").sort("permno")
    by_pno = {r["permno"]: r for r in del_rows.to_dicts()}

    for pno, expected_ret, expected_exch in [
        (23317, -0.200000, "N"),  # ENE
        (11042, -0.448980, "Q"),  # WCOM
        (80599, -0.600000, "N"),  # LEH
        (68304, -0.017267, "N"),  # BSC
    ]:
        row = by_pno[pno]
        assert row["eff_primaryexch"] == expected_exch
        assert row["eff_is_common"] is True
        assert row["is_delist_imputed"] is False
        assert row["dlyret_clean"] == pytest.approx(expected_ret, abs=1e-6)

    sivb = by_pno[11786]
    assert sivb["dlycaldt"] == date(2023, 3, 13)
    assert sivb["dlyret"] is None
    assert sivb["eff_primaryexch"] == "Q"
    assert sivb["eff_ticker"] == "SIVB"
    assert sivb["eff_is_common"] is True
    assert sivb["is_delist_imputed"] is True
    assert sivb["dlyret_clean"] == pytest.approx(-0.55, abs=1e-12)

    # Stress flag: -100% imputation
    df_stress = load_and_clean_ciz(
        DEFAULT_DATA_PATH,
        start_date=date(2023, 3, 1),
        end_date=date(2023, 3, 31),
        permnos=[11786],
        delist_stress_100pct=True,
    )
    sivb_stress = df_stress.filter(pl.col("dlydelflg") == "Y").to_dicts()[0]
    assert sivb_stress["is_delist_imputed"] is True
    assert sivb_stress["dlyret_clean"] == pytest.approx(-1.00, abs=1e-12)


def test_synthetic_delisting_imputation_rules() -> None:
    rows = [
        {
            "permno": 1,
            "dlycaldt": date(2020, 1, 2),
            "primaryexch": "N",
            "dlydelflg": "N",
            "dlyret": 0.01,
        },
        {
            "permno": 1,
            "dlycaldt": date(2020, 1, 3),
            "primaryexch": "X",
            "sharetype": "N/A",
            "securitytype": "N/A",
            "dlydelflg": "Y",
            "dlyret": None,
            "dlyprcflg": "DP",
            "dlydistretflg": "NO",
        },
        {
            "permno": 2,
            "dlycaldt": date(2020, 1, 2),
            "primaryexch": "A",
            "dlydelflg": "N",
            "dlyret": 0.01,
        },
        {
            "permno": 2,
            "dlycaldt": date(2020, 1, 3),
            "primaryexch": "X",
            "sharetype": "N/A",
            "securitytype": "N/A",
            "dlydelflg": "Y",
            "dlyret": None,
            "dlyprcflg": "DM",
            "dlydistretflg": "NO",
        },
        {
            "permno": 3,
            "dlycaldt": date(2020, 1, 2),
            "primaryexch": "Q",
            "dlydelflg": "N",
            "dlyret": 0.01,
        },
        {
            "permno": 3,
            "dlycaldt": date(2020, 1, 3),
            "primaryexch": "X",
            "sharetype": "N/A",
            "securitytype": "N/A",
            "dlydelflg": "Y",
            "dlyret": None,
            "dlyprcflg": "DP",
            "dlydistretflg": "NO",
        },
        {
            "permno": 4,
            "dlycaldt": date(2020, 1, 2),
            "primaryexch": "N",
            "dlydelflg": "N",
            "dlyret": 0.01,
        },
        {
            "permno": 4,
            "dlycaldt": date(2020, 1, 3),
            "primaryexch": "X",
            "sharetype": "N/A",
            "securitytype": "N/A",
            "dlydelflg": "Y",
            "dlyret": None,
            "dlyprcflg": "DA",
            "dlydistretflg": "D1",
        },
        {
            "permno": 5,
            "dlycaldt": date(2020, 1, 2),
            "primaryexch": "Q",
            "dlydelflg": "N",
            "dlyret": 0.01,
        },
        {
            "permno": 5,
            "dlycaldt": date(2020, 1, 3),
            "primaryexch": "X",
            "sharetype": "N/A",
            "securitytype": "N/A",
            "dlydelflg": "Y",
            "dlyret": -0.42,
            "dlyprcflg": "DP",
            "dlydistretflg": "NO",
        },
    ]
    cleaned = apply_ciz_hygiene(_make_raw_ciz_df(rows))
    dl = {r["permno"]: r for r in cleaned.filter(pl.col("dlydelflg") == "Y").to_dicts()}

    assert dl[1]["is_delist_imputed"] is True and dl[1][
        "dlyret_clean"
    ] == pytest.approx(-0.30)
    assert dl[2]["is_delist_imputed"] is True and dl[2][
        "dlyret_clean"
    ] == pytest.approx(-0.30)
    assert dl[3]["is_delist_imputed"] is True and dl[3][
        "dlyret_clean"
    ] == pytest.approx(-0.55)
    assert dl[4]["is_delist_imputed"] is False and dl[4]["dlyret_clean"] is None
    assert dl[5]["is_delist_imputed"] is False and dl[5][
        "dlyret_clean"
    ] == pytest.approx(-0.42)


def test_ciz_delisting_reason_mapping_and_stress_100pct() -> None:
    """Item 2: Verify real CIZ v2 delactiontype/delreasontype mapping and -100% stress flag."""
    extra_schema = {"delactiontype": pl.String, "delreasontype": pl.String}
    rows = [
        # Perf via delreasontype='BKPY' (NYSE) -> impute -0.30 (stress: -1.00)
        {
            "permno": 10,
            "dlycaldt": date(2021, 1, 4),
            "primaryexch": "N",
            "delactiontype": None,
            "delreasontype": None,
        },
        {
            "permno": 10,
            "dlycaldt": date(2021, 1, 5),
            "primaryexch": "X",
            "dlydelflg": "Y",
            "dlyret": None,
            "dlyprcflg": "DA",
            "delactiontype": "GDR",
            "delreasontype": "BKPY",
        },
        # Perf via delactiontype='GLI' (Nasdaq) -> impute -0.55 (stress: -1.00)
        {
            "permno": 11,
            "dlycaldt": date(2021, 1, 4),
            "primaryexch": "Q",
            "delactiontype": None,
            "delreasontype": None,
        },
        {
            "permno": 11,
            "dlycaldt": date(2021, 1, 5),
            "primaryexch": "X",
            "dlydelflg": "Y",
            "dlyret": None,
            "dlyprcflg": "DP",
            "delactiontype": "GLI",
            "delreasontype": "UNAV",
        },
        # Non-performance merger ('MER'/'UNAV') with missing dlyret -> MUST NOT impute even if dlyprcflg=='DP'
        {
            "permno": 12,
            "dlycaldt": date(2021, 1, 4),
            "primaryexch": "Q",
            "delactiontype": None,
            "delreasontype": None,
        },
        {
            "permno": 12,
            "dlycaldt": date(2021, 1, 5),
            "primaryexch": "X",
            "dlydelflg": "Y",
            "dlyret": None,
            "dlyprcflg": "DP",
            "delactiontype": "MER",
            "delreasontype": "UNAV",
        },
        # Perf delisting with NON-NULL dlyret -> keep verbatim (zero double-counting)
        {
            "permno": 13,
            "dlycaldt": date(2021, 1, 4),
            "primaryexch": "Q",
            "delactiontype": None,
            "delreasontype": None,
        },
        {
            "permno": 13,
            "dlycaldt": date(2021, 1, 5),
            "primaryexch": "X",
            "dlydelflg": "Y",
            "dlyret": -0.22,
            "dlyprcflg": "DP",
            "delactiontype": "DRP",
            "delreasontype": "BKR",
        },
    ]
    raw = _make_raw_ciz_df(rows, extra_schema=extra_schema)

    clean = apply_ciz_hygiene(raw, delist_stress_100pct=False)
    dl = {r["permno"]: r for r in clean.filter(pl.col("dlydelflg") == "Y").to_dicts()}
    assert dl[10]["delist_reason_mode"] == "ciz_reason_codes"
    assert dl[10]["is_delist_imputed"] is True and dl[10][
        "dlyret_clean"
    ] == pytest.approx(-0.30)
    assert dl[11]["is_delist_imputed"] is True and dl[11][
        "dlyret_clean"
    ] == pytest.approx(-0.55)
    assert dl[12]["is_delist_imputed"] is False and dl[12]["dlyret_clean"] is None
    assert dl[13]["is_delist_imputed"] is False and dl[13][
        "dlyret_clean"
    ] == pytest.approx(-0.22)

    stress = apply_ciz_hygiene(raw, delist_stress_100pct=True)
    dl_s = {
        r["permno"]: r for r in stress.filter(pl.col("dlydelflg") == "Y").to_dicts()
    }
    assert dl_s[10]["dlyret_clean"] == pytest.approx(-1.00)
    assert dl_s[11]["dlyret_clean"] == pytest.approx(-1.00)
    assert dl_s[12]["dlyret_clean"] is None
    assert dl_s[13]["dlyret_clean"] == pytest.approx(-0.22)


def test_issuertype_conditionaltype_tradingstatus_filters() -> None:
    """Item 1: Require issuertype in (ACOR, CORP), conditionaltype == 'RW', tradingstatusflg == 'A'."""
    rows = [
        {
            "permno": 1,
            "dlycaldt": date(2020, 1, 2),
            "issuertype": "CORP",
            "conditionaltype": "RW",
            "tradingstatusflg": "A",
        },
        {
            "permno": 2,
            "dlycaldt": date(2020, 1, 2),
            "issuertype": "ACOR",
            "conditionaltype": "RW",
            "tradingstatusflg": "A",
        },
        {
            "permno": 3,
            "dlycaldt": date(2020, 1, 2),
            "issuertype": "REIT",
            "conditionaltype": "RW",
            "tradingstatusflg": "A",
        },
        {
            "permno": 4,
            "dlycaldt": date(2020, 1, 2),
            "issuertype": "CORP",
            "conditionaltype": "NW",
            "tradingstatusflg": "A",
        },
        {
            "permno": 5,
            "dlycaldt": date(2020, 1, 2),
            "issuertype": "CORP",
            "conditionaltype": "RW",
            "tradingstatusflg": "H",
        },
        {
            "permno": 6,
            "dlycaldt": date(2020, 1, 2),
            "issuertype": "CORP",
            "conditionaltype": "RW",
            "tradingstatusflg": "S",
        },
    ]
    cleaned = apply_ciz_hygiene(_make_raw_ciz_df(rows))
    flags = {r["permno"]: r["is_common_raw"] for r in cleaned.to_dicts()}
    assert flags == {1: True, 2: True, 3: False, 4: False, 5: False, 6: False}


def test_ingest_starts_1992_01_universe_starts_early_1993() -> None:
    """Item 3: Default ingest starts 1992-01 so universe warms up and starts in early 1993."""
    assert START_DATE == date(1992, 1, 1)
    _, audit = run_phase1_full(
        parquet_path=DEFAULT_DATA_PATH,
        ff48_path=DEFAULT_FF48_PATH,
        start_date=START_DATE,
        end_date=date(1993, 2, 1),
    )
    assert audit["raw_date_range"][0].startswith("1992-01-")
    # 1992 has 254 trading days -> 252 prior valid days is reached on 1992-12-30
    assert "1992-12-28" <= audit["univ_date_range"][0] <= "1993-01-05"
    assert audit["univ_trading_days"] >= 20


def test_forward_return_h5_edge_cases() -> None:
    o1 = np.array([10.0, 10.0, 10.2, 10.3, 10.4, 10.5, 10.8, 11.0])
    c1 = np.array([10.0, 10.2, 10.3, 10.4, 10.5, 10.6, 11.0, 11.1])
    r1 = np.array([0.0, 0.02, 0.01, 0.005, 0.01, -0.005, 0.03, 0.01])
    dl1 = np.zeros(8, dtype=bool)
    ba1 = np.zeros(8, dtype=bool)
    p1 = np.full(8, 1, dtype=np.int32)

    expected_std = (c1[1] / o1[1]) * np.prod(1.0 + r1[2:6]) * (
        (1.0 + r1[6]) / (c1[6] / o1[6])
    ) - 1.0
    fwd, unf, dlt, rol, cen, st, _, _ = _compute_fwd_returns_kernel(
        p1, o1, c1, r1, dl1, ba1, horizon=5
    )
    assert fwd[0] == pytest.approx(expected_std, rel=1e-12)
    assert not unf[0] and not dlt[0] and not rol[0] and not cen[0]
    assert st[0] == STATUS_VALID

    dl2 = np.zeros(6, dtype=bool)
    dl2[4] = True
    r2 = np.array([0.0, 0.02, 0.01, -0.10, -0.55, 0.0])
    o2 = np.array([10.0, 10.0, 10.2, 9.0, np.nan, np.nan])
    c2 = np.array([10.0, 10.2, 10.3, 9.2, np.nan, np.nan])
    ba2 = np.zeros(6, dtype=bool)
    p2 = np.full(6, 2, dtype=np.int32)
    expected_dl = (c2[1] / o2[1]) * (1.0 + r2[2]) * (1.0 + r2[3]) * (1.0 + r2[4]) - 1.0
    fwd, unf, dlt, rol, cen, st, _, _ = _compute_fwd_returns_kernel(
        p2, o2, c2, r2, dl2, ba2, horizon=5
    )
    assert fwd[0] == pytest.approx(expected_dl, rel=1e-12)
    assert not unf[0] and dlt[0] and not rol[0] and st[0] == STATUS_VALID

    o3 = o1.copy()
    o3[1] = np.nan
    fwd, unf, dlt, rol, cen, st, _, _ = _compute_fwd_returns_kernel(
        p1, o3, c1, r1, dl1, ba1, horizon=5
    )
    assert np.isnan(fwd[0]) and unf[0] is np.True_ and st[0] == STATUS_UNFILLED

    o4 = o1.copy()
    o4[6] = np.nan
    expected_roll = (c1[1] / o1[1]) * np.prod(1.0 + r1[2:7]) * (
        (1.0 + r1[7]) / (c1[7] / o1[7])
    ) - 1.0
    fwd, unf, dlt, rol, cen, st, _, _ = _compute_fwd_returns_kernel(
        p1, o4, c1, r1, dl1, ba1, horizon=5
    )
    assert fwd[0] == pytest.approx(expected_roll, rel=1e-12)
    assert not unf[0] and not dlt[0] and rol[0] is np.True_ and st[0] == STATUS_VALID

    dl5 = np.zeros(8, dtype=bool)
    dl5[7] = True
    r5 = r1.copy()
    r5[7] = -0.30
    o5 = o1.copy()
    o5[6] = np.nan
    o5[7] = np.nan
    expected_roll_dl = (c1[1] / o1[1]) * np.prod(1.0 + r5[2:8]) - 1.0
    fwd, unf, dlt, rol, cen, st, _, _ = _compute_fwd_returns_kernel(
        p1, o5, c1, r5, dl5, ba1, horizon=5
    )
    assert fwd[0] == pytest.approx(expected_roll_dl, rel=1e-12)
    assert rol[0] is np.True_ and dlt[0] is np.True_ and st[0] == STATUS_VALID


def test_universe_label_reconciliation_exact() -> None:
    """Item 5: Exact partition univ_rows == valid + unfilled + censored + sum(other_by_reason)."""
    start = date(2020, 1, 2)
    rows = []

    def add_stock(
        pno: int,
        rets: list[float | None],
        opens: list[float | None],
        dels: list[str] | None = None,
    ):
        for i, r in enumerate(rets):
            dl = dels[i] if dels else "N"
            rows.append(
                {
                    "permno": pno,
                    "dlycaldt": start + timedelta(days=i),
                    "dlyopen": opens[i],
                    "dlyclose": 10.0 if opens[i] is not None else None,
                    "dlyret": r,
                    "dlydelflg": dl,
                    "dlyprcflg": "DA" if dl == "Y" else "TR",
                    "dlydistretflg": "D1" if dl == "Y" else "NO",
                }
            )

    # 1: valid (8 days)
    add_stock(1, [0.01] * 8, [10.0] * 8)
    # 2: unfilled at t=0 (O[1] missing)
    add_stock(2, [0.01] * 8, [10.0, None, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0])
    # 3: censored at t=0 (only 5 days total)
    add_stock(3, [0.01] * 5, [10.0] * 5)
    # 4: other_delist_null_ret (delisted at t=3 with null dlyret and DA/D1 so not imputed)
    add_stock(
        4, [0.01, 0.01, 0.01, None], [10.0, 10.0, 10.0, None], ["N", "N", "N", "Y"]
    )
    # 5: other_mid_null_ret (null ret at t=3)
    add_stock(5, [0.01, 0.01, 0.01, None, 0.01, 0.01, 0.01], [10.0] * 7)
    # 6: other_exit_null_ret (null ret at t=6)
    add_stock(6, [0.01, 0.01, 0.01, 0.01, 0.01, 0.01, None], [10.0] * 7)

    clean = apply_ciz_hygiene(_make_raw_ciz_df(rows))
    t0_keys = pl.DataFrame(
        {"permno": [1, 2, 3, 4, 5, 6], "dlycaldt": [start] * 6}
    ).with_columns(pl.col("permno").cast(pl.Int32))
    fwd = compute_forward_returns(clean, horizon=5, target_keys=t0_keys)
    by_pno = {r["permno"]: r["label_status"] for r in fwd.to_dicts()}
    assert by_pno == {
        1: "valid",
        2: "unfilled",
        3: "censored",
        4: "other_delist_null_ret",
        5: "other_mid_null_ret",
        6: "other_exit_null_ret",
    }

    rec = reconcile_universe_labels(fwd)
    assert rec["univ_rows_total"] == 6
    assert rec["label_valid_in_universe"] == 1
    assert rec["label_unfilled_in_universe"] == 1
    assert rec["label_censored_in_universe"] == 1
    assert rec["label_other_total_in_universe"] == 3
    assert rec["label_other_by_reason"] == {
        "other_delist_null_ret": 1,
        "other_exit_null_ret": 1,
        "other_mid_null_ret": 1,
    }
    assert rec["label_reconciliation_diff"] == 0


def test_hysteresis_buffer_transitions() -> None:
    d1, d2, d3, d4 = (
        date(2020, 1, 2),
        date(2020, 1, 3),
        date(2020, 1, 6),
        date(2020, 1, 7),
    )
    ranked = pl.DataFrame(
        {
            "dlycaldt": [d1, d1, d2, d2, d3, d3, d4, d4],
            "permno": [101, 102, 101, 102, 101, 102, 101, 102],
            "adv_rank": [1000, 1001, 1001, 1001, 1200, 1000, 1201, 1001],
        }
    )
    out = compute_hysteresis_on_ranked(ranked, entry_rank=1000, exit_rank=1200)
    res = {
        (r["dlycaldt"], r["permno"]): (r["in_universe"], r["is_exiting"])
        for r in out.to_dicts()
    }

    assert res[(d1, 101)] == (True, False)
    assert res[(d2, 101)] == (True, False)
    assert res[(d3, 101)] == (True, False)
    assert res[(d4, 101)] == (False, True)

    assert res[(d1, 102)] == (False, False)
    assert res[(d2, 102)] == (False, False)
    assert res[(d3, 102)] == (True, False)
    assert res[(d4, 102)] == (True, False)


def test_can_open_vs_exit_only_split() -> None:
    """Step 0.1: Universe splits into can_open (passes filters + 1000/1200 buffer) vs exit_only (held, not can_open)."""
    start = date(2020, 1, 2)
    dates = [start + timedelta(days=i) for i in range(280)]
    rows = []
    for pno in range(1, 7):
        for i, dt in enumerate(dates):
            prc = 10.0
            prcflg = "TR"
            vol = 500_000.0
            if pno == 1:
                vol = 600_000.0
                if i >= 278:
                    # Stock 1 entered earlier, then dips < $5 on 278 (and BA on 279)
                    # It is NO LONGER can_open; held -> exit_only; not held -> dropped
                    prc = 4.0
                    prcflg = "BA" if i == 279 else "TR"
            if pno == 2 and i >= 250:
                vol = 700_000.0
                prcflg = "BA"
            if pno == 3:
                vol = 550_000.0 if i < 255 else 1_000.0
            rows.append(
                {
                    "permno": pno,
                    "dlycaldt": dt,
                    "dlyprc": prc,
                    "dlyopen": prc,
                    "dlyclose": prc,
                    "dlyvol": vol,
                    "dlyprcflg": prcflg,
                }
            )

    cleaned = apply_ciz_hygiene(_make_raw_ciz_df(rows))
    # Stock 1 is held on 278 (exit_only) and released on 279 (weight = 0)
    # Stock 3 fell out of buffer, held on 278 (exit_only), released on 279
    held = {dates[278]: {1, 3}, dates[279]: set()}
    univ = build_universe(cleaned, entry_rank=3, exit_rank=3, held_permnos_by_date=held)

    d278 = {
        r["permno"]: r for r in univ.filter(pl.col("dlycaldt") == dates[278]).to_dicts()
    }
    d279 = {
        r["permno"]: r for r in univ.filter(pl.col("dlycaldt") == dates[279]).to_dicts()
    }

    # Stock 1 failed price < $5 on 278 -> NOT can_open, held -> exit_only (stays in risk universe)
    assert d278[1]["can_open"] is False and d278[1]["in_universe"] is False
    assert d278[1]["exit_only"] is True and d278[1]["in_risk_universe"] is True
    assert d278[1]["is_exiting"] is True
    # Released (weight = 0) on 279 -> removed from risk universe
    assert 1 not in d279

    # Stock 2 blocked before entry -> absent
    assert 2 not in d278 and 2 not in d279

    # Stock 3 outside buffer: held on 278 -> exit_only, released on 279 -> absent
    assert (
        d278[3]["can_open"] is False
        and d278[3]["exit_only"] is True
        and d278[3]["in_risk_universe"] is True
    )
    assert 3 not in d279


def test_drop_locked_exit_labels() -> None:
    """Step 0.2: Drop/mask any label whose label_exit_date >= 2018-01-01."""
    df = pl.DataFrame(
        {
            "dlycaldt": [date(2017, 12, 22), date(2017, 12, 26), date(2017, 12, 29)],
            "label_exit_date": [date(2017, 12, 29), date(2018, 1, 2), None],
            "fwd_ret_5d": [0.01, 0.02, None],
            "r_res": [0.005, 0.015, None],
            "y_rank": [0.1, 0.5, None],
            "y_win": [0.005, 0.015, None],
            "y_vol": [0.2, 0.4, None],
            "label_status": ["valid", "valid", "censored"],
            "label_status_code": pl.Series(
                [STATUS_VALID, STATUS_VALID, STATUS_CENSORED], dtype=pl.Int8
            ),
            "label_censored": [False, False, True],
        }
    )
    out = drop_locked_exit_labels(df, cutoff=date(2018, 1, 1))
    assert out["fwd_ret_5d"].to_list() == [0.01, None, None]
    assert out["r_res"].to_list() == [0.005, None, None]
    assert out["y_rank"].to_list() == [0.1, None, None]
    assert out["label_status"].to_list() == ["valid", "censored", "censored"]
    assert out["label_exit_date"].to_list() == [date(2017, 12, 29), None, None]


def test_mid_window_gap_spanning_return() -> None:
    """Step 0.3: Compound across missing mid-window return when next return's dlyprevdt spans the gap."""
    start = date(2020, 1, 2)
    dts = [start + timedelta(days=i) for i in range(7)]
    # Synthetic permno 1: missing ret at idx=3, valid P1 ret at idx=4 with dlyprevdt == dts[2]
    # Synthetic permno 2: missing ret at idx=3, valid ret at idx=4 with dlyprevdt == dts[3] (does NOT span gap)
    df = pl.DataFrame(
        {
            "permno": pl.Series([1] * 7 + [2] * 7, dtype=pl.Int32),
            "dlycaldt": dts + dts,
            "dlyprevdt": [
                None,
                dts[0],
                dts[1],
                None,
                dts[2],
                dts[4],
                dts[5],
                None,
                dts[0],
                dts[1],
                None,
                dts[3],
                dts[4],
                dts[5],
            ],
            "dlyopen": [10.0] * 14,
            "dlyclose": [10.0] * 14,
            "dlyret_clean": [
                0.0,
                0.01,
                0.02,
                None,
                0.05,
                -0.01,
                0.02,
                0.0,
                0.01,
                0.02,
                None,
                0.05,
                -0.01,
                0.02,
            ],
            "dlydelflg": ["N"] * 14,
            "dlyprcflg": ["TR"] * 14,
        }
    )
    keys = pl.DataFrame(
        {"permno": pl.Series([1, 2], dtype=pl.Int32), "dlycaldt": [start, start]}
    )
    out = compute_forward_returns(df, horizon=5, target_keys=keys).sort("permno")
    r1 = out.row(0, named=True)
    r2 = out.row(1, named=True)

    expected_p1 = 1.0 * (1.0 + 0.02) * (1.0 + 0.05) * (1.0 - 0.01) * (1.0 + 0.02) - 1.0
    assert r1["label_status"] == "valid"
    assert r1["label_gap_spanned"] is True
    assert r1["fwd_ret_5d"] == pytest.approx(expected_p1, rel=1e-12)
    assert r1["label_exit_date"] == dts[6]

    assert r2["label_status"] == "other_mid_null_ret"
    assert r2["label_gap_spanned"] is False
    assert r2["fwd_ret_5d"] is None

    # Real CRSP gap-spanning case: permno 10044, null ret on 1999-08-23, P1 return on 1999-08-24 spanning 1999-08-20
    real_df = load_and_clean_ciz(
        DEFAULT_DATA_PATH,
        start_date=date(1999, 8, 16),
        end_date=date(1999, 8, 31),
        permnos=[10044],
    )
    real_keys = pl.DataFrame(
        {"permno": pl.Series([10044], dtype=pl.Int32), "dlycaldt": [date(1999, 8, 19)]}
    )
    real_out = compute_forward_returns(real_df, horizon=5, target_keys=real_keys).row(
        0, named=True
    )
    assert real_out["label_gap_spanned"] is True
    assert real_out["label_status"] == "valid"


def test_delist_reason_join_or_proxy_report(tmp_path) -> None:
    """Step 0.4: Join external CIZ delisting reason codes if provided; otherwise report proxy."""
    # Proxy mode (default on US.parquet without stkdelists)
    df_proxy = load_and_clean_ciz(
        DEFAULT_DATA_PATH,
        start_date=date(2023, 3, 1),
        end_date=date(2023, 3, 31),
        permnos=[11786],
    )
    assert df_proxy["delist_reason_mode"][0] == "dsf_v2_proxy"

    # External reason table marking SIVB as non-performance MRG -> mode switches & NOT imputed
    reason_path = tmp_path / "stkdelists.parquet"
    pl.DataFrame(
        {
            "permno": pl.Series([11786], dtype=pl.Int32),
            "delistingdt": [date(2023, 3, 13)],
            "delactiontype": ["MRG"],
            "delreasontype": ["MVE"],
        }
    ).write_parquet(reason_path)
    df_joined = load_and_clean_ciz(
        DEFAULT_DATA_PATH,
        start_date=date(2023, 3, 1),
        end_date=date(2023, 3, 31),
        permnos=[11786],
        delist_reasons_path=reason_path,
    )
    assert df_joined["delist_reason_mode"][0] == "ciz_reason_codes"
    sivb = df_joined.filter(pl.col("dlydelflg") == "Y").row(0, named=True)
    assert sivb["is_delist_imputed"] is False


def test_ba_exclusion_and_htb_screen() -> None:
    start = date(2020, 1, 2)
    dates = [start + timedelta(days=i) for i in range(280)]
    rows = []
    for pno in range(1, 11):
        for i, dt in enumerate(dates):
            ret = 0.01 if (pno != 1 or i < 250) else (0.08 if i % 2 == 0 else -0.08)
            mktcap_k = 10_000.0 if pno == 1 else 1_000_000.0
            vol = 500_000.0 if pno != 2 else 100_000.0
            # Stock 3 has BA before & throughout entry eligibility (i >= 250) -> blocked from entry
            prcflg = "BA" if (pno == 3 and i >= 250) else "TR"
            rows.append(
                {
                    "permno": pno,
                    "dlycaldt": dt,
                    "dlyret": ret,
                    "dlyvol": vol,
                    "dlycap": mktcap_k,
                    "dlyprevcap": mktcap_k,
                    "dlyprcflg": prcflg,
                }
            )
    cleaned = apply_ciz_hygiene(_make_raw_ciz_df(rows))
    univ = build_universe(cleaned, entry_rank=10, exit_rank=12)
    last_day = univ.filter(pl.col("dlycaldt") == dates[-1])
    by_pno = {r["permno"]: r for r in last_day.to_dicts()}

    assert 3 not in by_pno
    assert by_pno[1]["is_htb"] is True
    assert by_pno[2]["is_htb"] is True
    assert by_pno[4]["is_htb"] is False


def test_phase2_loader_blocks_2018_plus_by_default() -> None:
    """Item 6: Block dates >= 2018-01-01 in Phase 2 loader by default."""
    assert LOCKED_TEST_START == date(2018, 1, 1)
    assert PHASE2_DEFAULT_END_DATE == date(2017, 12, 31)

    df_ok = pl.DataFrame({"dlycaldt": [date(2017, 12, 29)]})
    df_bad = pl.DataFrame({"dlycaldt": [date(2017, 12, 29), date(2018, 1, 2)]})

    assert len(guard_phase2_dates(df_ok)) == 1
    with pytest.raises(ValueError, match="2018-01-01"):
        guard_phase2_dates(df_bad)
    assert len(guard_phase2_dates(df_bad, allow_locked_test=True)) == 2

    with pytest.raises(ValueError, match="2018-01-01"):
        load_phase2_panel(end_date=date(2018, 1, 1))

    # Default end_date clamps to 2017-12-31 (test fast small window)
    df_p2, _ = load_phase2_panel(start_date=date(2016, 1, 1), end_date=None)
    assert df_p2["dlycaldt"].max() <= date(2017, 12, 31)


def test_qr_residualization_non_singular_and_orthogonality() -> None:
    rng = np.random.default_rng(42)
    n = 200
    beta = rng.normal(1.0, 0.3, size=n)
    log_mc = rng.normal(21.0, 1.5, size=n)
    vol60 = np.abs(rng.normal(0.30, 0.10, size=n)) + 0.05
    ff48 = rng.choice(np.array([1, 2, 5, 48], dtype=np.int16), size=n)

    x, present = build_exposure_matrix(beta, log_mc, vol60, ff48)
    assert list(present) == [1, 2, 5, 48]
    assert x.shape == (n, 3 + 4)

    y = 0.02 * beta - 0.005 * log_mc + 0.03 * vol60 + rng.normal(0.0, 0.04, size=n)
    r_res, _, orth_err, dollar_err = qr_residualize_cross_section(x, y)
    assert orth_err < 1e-10
    assert dollar_err < 1e-10

    x_collinear = np.column_stack([x, 2.0 * beta - 0.5 * log_mc])
    r_res2, _, orth_err2, dollar_err2 = qr_residualize_cross_section(x_collinear, y)
    assert np.all(np.isfinite(r_res2))
    assert orth_err2 < 1e-10
    assert dollar_err2 < 1e-10

    panel = pl.DataFrame(
        {
            "dlycaldt": [date(2020, 1, 2)] * n,
            "permno": np.arange(1, n + 1, dtype=np.int32),
            "in_universe": [True] * n,
            "fwd_ret_5d": y,
            "beta_252d": beta,
            "log_mktcap": log_mc,
            "vol_60d": vol60,
            "ff48": ff48,
            "sigma_h_res": vol60 / np.sqrt(252.0) * np.sqrt(5.0),
        }
    )
    out, stats = residualize_and_build_targets(panel)
    assert stats["max_orth_err"] < 1e-10
    assert stats["max_dollar_err"] < 1e-10
    assert out["r_res"].null_count() == 0
    assert out["y_rank"].null_count() == 0
    assert out["y_win"].null_count() == 0
    assert out["y_vol"].null_count() == 0
    assert abs(float(out["y_rank"].mean())) < 1e-6
    assert abs(float(out["y_rank"].std()) - 1.0) < 0.05
    assert float(out["y_win"].max()) < float(out["r_res"].max())
    assert float(out["y_win"].min()) > float(out["r_res"].min())


def test_real_stkdelists_deldlydt_and_shortint_warning() -> None:
    """Verify real stkdelists.parquet joins via deldlydt and matches real CIZ performance codes (SVB -55%)."""
    from e2eus.config import DEFAULT_STKDELISTS_PATH

    if not DEFAULT_STKDELISTS_PATH.exists():
        pytest.skip("stkdelists.parquet not cached")
    df = load_and_clean_ciz(
        DEFAULT_DATA_PATH,
        start_date=date(2023, 3, 1),
        end_date=date(2023, 3, 31),
        permnos=[11786, 90090],
        delist_reasons_path=DEFAULT_STKDELISTS_PATH,
    )
    dls = df.filter(pl.col("dlydelflg") == "Y").sort("permno")
    assert len(dls) == 2
    for row in dls.to_dicts():
        assert row["delist_reason_mode"] == "ciz_reason_codes"
        assert row["is_delist_imputed"] is True
        assert row["dlyret_clean"] == pytest.approx(-0.55, abs=1e-12)
