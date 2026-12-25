"""Phase 1.5 unit tests: CCM links, Compustat PIT (rdq+1td / 90d fallback / 180d stale), Short Interest & HTB."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from e2eus.fundamentals import join_compustat_to_daily, prepare_compustat_pit
from e2eus.short_interest import join_shortint_to_daily, prepare_shortint_pit


def _cal_days(start: date, n: int) -> list[date]:
    """Build simple weekday trading calendar starting at ``start``."""
    out: list[date] = []
    cur = start
    while len(out) < n:
        if cur.weekday() < 5:
            out.append(cur)
        cur += timedelta(days=1)
    return out


def test_ccm_link_bounds_and_priority() -> None:
    cal = _cal_days(date(2015, 1, 1), 120)
    ccm = pl.DataFrame(
        {
            "gvkey": ["000001", "000001", "000001", "000002", "000003"],
            "lpermno": pl.Series([100, 100, 101, 200, 300], dtype=pl.Int32),
            "lpermco": pl.Series([10, 10, 10, 20, 30], dtype=pl.Int32),
            "liid": ["01", "02", "01", "01", "01"],
            "linktype": ["LC", "LC", "LU", "NR", "LC"],  # NR must be dropped
            "linkprim": ["P", "C", "C", "P", "P"],
            "linkdt": [date(2010, 1, 1), date(2010, 1, 1), date(2010, 1, 1), date(2010, 1, 1), date(2016, 1, 1)],
            "linkenddt": [date(2015, 6, 30), date(2015, 6, 30), None, None, None],  # 000003 not active yet
        }
    )
    si = pl.DataFrame(
        {
            "gvkey": ["000001", "000002", "000003", None],
            "iid": ["01", "01", "01", "01"],
            "datadate": [date(2015, 1, 15)] * 4,
            "shortint": [1_000_000.0, 2_000_000.0, 3_000_000.0, 4_000_000.0],
            "shortintadj": [9_999_999.0] * 4,  # MUST be ignored!
        }
    )
    si_pit = prepare_shortint_pit(si, ccm, cal, lag_trading_days=10)
    # 000002 excluded (linktype=NR), 000003 excluded (linkdt > effective_date), null gvkey dropped
    # 000001 links to both permno 100 (P, iid=01) and permno 101 (C, null linkenddt)
    pnos = sorted(si_pit["permno"].to_list())
    assert pnos == [100, 101]
    assert all(v == pytest.approx(1_000_000.0) for v in si_pit["shortint_raw"].to_list())


def test_compustat_rdq_plus_1td_90d_fallback_and_staleness() -> None:
    cal = _cal_days(date(2014, 1, 1), 600)
    ccm = pl.DataFrame(
        {
            "gvkey": ["000001", "000002", "000003"],
            "lpermno": pl.Series([1, 2, 3], dtype=pl.Int32),
            "liid": ["01", "01", "01"],
            "linktype": ["LC", "LC", "LC"],
            "linkprim": ["P", "P", "P"],
            "linkdt": [date(2010, 1, 1)] * 3,
            "linkenddt": [None] * 3,
        }
    )
    # permno 1: valid rdq = Friday 2015-05-01 -> effective = Monday 2015-05-04 (next trading day)
    # permno 2: null rdq, datadate = 2015-03-31 -> effective = 2015-06-29 (+90 cal days)
    # permno 3: erroneous rdq < datadate -> fallback datadate + 90 cal days
    fq = pl.DataFrame(
        {
            "gvkey": ["000001", "000002", "000003"],
            "datadate": [date(2015, 3, 31)] * 3,
            "rdq": [date(2015, 5, 1), None, date(2015, 3, 1)],
            "indfmt": ["INDL"] * 3,
            "datafmt": ["STD"] * 3,
            "popsrc": ["D"] * 3,
            "consol": ["C"] * 3,
            "curcdq": ["USD"] * 3,
            "atq": [1000.0] * 3,
            "ceqq": [500.0] * 3,
            "revtq": [200.0] * 3,
            "saleq": [200.0] * 3,
            "cogsq": [100.0] * 3,
            "niq": [25.0] * 3,
            "epspiq": [1.0] * 3,
            "ajexq": [1.0] * 3,
        }
    )
    pit, audit = prepare_compustat_pit(fq, ccm, cal)
    by_p = {r["permno"]: r for r in pit.to_dicts()}

    assert audit["n_rdq_fallback"] == 2
    assert audit["n_rdq_lt_datadate"] == 1
    assert by_p[1]["effective_date"] == date(2015, 5, 4) and by_p[1]["is_rdq_fallback"] is False
    assert by_p[2]["effective_date"] == date(2015, 3, 31) + timedelta(days=90) and by_p[2]["is_rdq_fallback"] is True
    assert by_p[3]["effective_date"] == date(2015, 3, 31) + timedelta(days=90) and by_p[3]["is_rdq_fallback"] is True

    # Test 180-day staleness cap & unit conversion (ceqq * 1e6 / mktcap)
    daily = pl.DataFrame(
        {
            "permno": pl.Series([1, 1, 1], dtype=pl.Int32),
            "dlycaldt": [date(2015, 5, 1), date(2015, 5, 4), date(2015, 11, 10)],  # before rdq+1td, on rdq+1td, >180d stale
            "mktcap": [1_000_000_000.0] * 3,
            "can_open": [True, True, True],
        }
    )
    joined = join_compustat_to_daily(daily, pit, staleness_cal_days=180).sort("dlycaldt")
    bms = joined["bm"].to_list()
    assert bms[0] is None  # not available yet on rdq itself
    assert bms[1] == pytest.approx(500.0 * 1e6 / 1e9, rel=1e-12)  # 0.50
    assert bms[2] is None  # 190 calendar days after effective_date -> masked stale


def test_shortint_lag_10td_pit_split_adjust_and_staleness() -> None:
    cal = _cal_days(date(2015, 1, 2), 90)
    ccm = pl.DataFrame(
        {
            "gvkey": ["000001"],
            "lpermno": pl.Series([10], dtype=pl.Int32),
            "liid": ["01"],
            "linktype": ["LC"],
            "linkprim": ["P"],
            "linkdt": [date(2010, 1, 1)],
            "linkenddt": [None],
        }
    )
    # Settlement datadate = cal[0] (2015-01-02); +10 trading days = cal[10]
    si = pl.DataFrame(
        {
            "gvkey": ["000001"],
            "iid": ["01"],
            "datadate": [cal[0]],
            "shortint": [1_000_000.0],
            "shortintadj": [99_000_000.0],  # backward-adjusted trap: MUST NEVER be used!
        }
    )
    si_pit = prepare_shortint_pit(si, ccm, cal, lag_trading_days=10)
    assert si_pit["effective_date"][0] == cal[10]

    # 2-for-1 split strictly inside (datadate, t] at cal[15]; ANOTHER 3-for-1 split at cal[25] (must NOT leak to cal[15]!)
    facs = [1.0] * len(cal)
    facs[15] = 2.0
    facs[25] = 3.0
    splits = pl.DataFrame(
        {
            "permno": pl.Series([10] * len(cal), dtype=pl.Int32),
            "dlycaldt": cal,
            "dlyfacprc": facs,
            "dlydelflg": ["N"] * len(cal),
        }
    )
    # shrout*1000 = 10M pre-split, 20M after cal[15], 60M after cal[25]
    shares = [10_000_000.0 if i < 15 else (20_000_000.0 if i < 25 else 60_000_000.0) for i in range(len(cal))]
    daily = pl.DataFrame(
        {
            "permno": pl.Series([10] * len(cal), dtype=pl.Int32),
            "dlycaldt": cal,
            "shares_out": shares,
            "adv_20_shares": [500_000.0] * len(cal),
            "can_open": [True] * len(cal),
            "is_htb": [False] * len(cal),
        }
    )
    out = join_shortint_to_daily(daily, splits, si_pit, staleness_cal_days=45).sort("dlycaldt")

    # cal[9] (before +10td lag): missing, has_shortint == 0, sir is None (NOT zero-imputed!)
    r9 = out.row(9, named=True)
    assert r9["has_shortint"] == 0 and r9["sir"] is None

    # cal[10] (exact +10td lag, before split): shortint_pit_t = 1M, SIR = 1M/10M = 0.10
    r10 = out.row(10, named=True)
    assert r10["has_shortint"] == 1
    assert r10["shortint_pit_t"] == pytest.approx(1_000_000.0, rel=1e-12)
    assert r10["sir"] == pytest.approx(0.10, rel=1e-12)

    # cal[15] (after 2-for-1 split, BEFORE future 3-for-1 split at cal[25]):
    # shortint_pit_t = 2M, SIR stays EXACTLY 2M / 20M = 0.10!
    r15 = out.row(15, named=True)
    assert r15["shortint_pit_t"] == pytest.approx(2_000_000.0, rel=1e-12)
    assert r15["sir"] == pytest.approx(0.10, rel=1e-12)

    # cal[25] (after 3-for-1 split): shortint_pit_t = 6M, SIR stays 6M / 60M = 0.10
    r25 = out.row(25, named=True)
    assert r25["shortint_pit_t"] == pytest.approx(6_000_000.0, rel=1e-12)
    assert r25["sir"] == pytest.approx(0.10, rel=1e-12)

    # Staleness cap (> 45 calendar days after cal[0]): masked to None
    stale_idx = next(i for i, d in enumerate(cal) if (d - cal[0]).days > 45)
    rs = out.row(stale_idx, named=True)
    assert rs["has_shortint"] == 0 and rs["sir"] is None and rs["dtc"] is None


def test_htb_shortint_top_decile_and_fallback() -> None:
    dt = date(2015, 3, 2)
    cal = np.array([dt - timedelta(days=20), dt], dtype=object)
    ccm = pl.DataFrame(
        {
            "gvkey": [f"{i:06d}" for i in range(1, 11)],
            "lpermno": pl.Series(list(range(1, 11)), dtype=pl.Int32),
            "liid": ["01"] * 10,
            "linktype": ["LC"] * 10,
            "linkprim": ["P"] * 10,
            "linkdt": [date(2010, 1, 1)] * 10,
            "linkenddt": [None] * 10,
        }
    )
    # Stocks 1..10 have shortint; stock 11 has NO shortint (must fall back to Phase 1 is_htb=True)
    si = pl.DataFrame(
        {
            "gvkey": [f"{i:06d}" for i in range(1, 11)],
            "iid": ["01"] * 10,
            "datadate": [dt - timedelta(days=20)] * 10,
            "shortint": [float(i * 100_000) for i in range(1, 11)],
        }
    )
    si_pit = prepare_shortint_pit(si, ccm, cal, lag_trading_days=1)
    splits = pl.DataFrame(
        {
            "permno": pl.Series(list(range(1, 12)), dtype=pl.Int32),
            "dlycaldt": [dt] * 11,
            "dlyfacprc": [1.0] * 11,
            "dlydelflg": ["N"] * 11,
        }
    )
    daily = pl.DataFrame(
        {
            "permno": pl.Series(list(range(1, 12)), dtype=pl.Int32),
            "dlycaldt": [dt] * 11,
            "shares_out": [10_000_000.0] * 11,
            "adv_20_shares": [1_000_000.0] * 11,
            "can_open": [True] * 11,
            "is_htb": [False] * 10 + [True],  # only stock 11 flagged by Phase 1 fallback
        }
    )
    out = join_shortint_to_daily(daily, splits, si_pit, htb_quantile=0.90).sort("permno")
    flags = {r["permno"]: (r["has_shortint"], r["htb_shortint"]) for r in out.to_dicts()}
    assert flags[10] == (1, True)   # top decile SIR/DTC
    assert flags[1] == (1, False)   # bottom decile
    assert flags[11] == (0, True)   # missing shortint -> Phase 1 is_htb fallback
