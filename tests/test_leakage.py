"""Section 8.2 Mandatory Leakage Verification Suite: Prefix-Invariance, Planted-Leak & Label-Shuffle."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest
from scipy.stats import rankdata

from e2eus.config import (
    COMP_RAW_FEATURE_COLUMNS,
    DEFAULT_CCM_PATH,
    DEFAULT_DATA_PATH,
    DEFAULT_FF48_PATH,
    DEFAULT_FUNDQ_PATH,
    DEFAULT_SHORTINT_PATH,
    RAW_FEATURE_COLUMNS,
    SHORTINT_RAW_FEATURE_COLUMNS,
    VSCALED_RETURN_COLUMNS,
)
from e2eus.fundamentals import shift_dates_by_trading_days
from e2eus.ingestion import load_and_clean_ciz
from e2eus.labels import compute_forward_returns, residualize_and_build_targets
from e2eus.pipeline import (
    run_phase1_5_features_and_exposures,
    run_phase1_features_and_exposures,
)

_WINDOW_START = date(1999, 1, 1)
_WINDOW_END = date(2004, 6, 30)

# 5 distinct historical truncation dates spanning ALL pre-2004 Nasdaq volume divisor breakpoints
_TRUNCATION_DATES = (
    date(2000, 6, 30),  # divisor 2.0
    date(2001, 6, 29),  # divisor 1.8
    date(2002, 9, 30),  # divisor 1.6
    date(2003, 12, 31),  # last day of divisor 1.6
    date(2004, 3, 31),  # divisor 1.0
)

_FLOAT_CHECK_COLS = (
    "adv_20",
    "vol_20_ann",
    "mktcap",
    "quoted_half_spread_20d",
    *RAW_FEATURE_COLUMNS,
    *[f"gr_{c}" for c in RAW_FEATURE_COLUMNS],
    *[f"vscaled_{c}" for c in VSCALED_RETURN_COLUMNS],
    "beta_252d",
    "log_mktcap",
    "sigma_h_res",
)

_EXACT_CHECK_COLS = (
    "permno",
    "dlycaldt",
    "adv_rank",
    "in_universe",
    "is_exiting",
    "is_htb",
    "ff48",
)


@pytest.fixture(scope="module")
def full_window_panel() -> pl.DataFrame:
    """Build the full 1999-01-01..2004-06-30 strictly causal panel once per test module."""
    return run_phase1_features_and_exposures(
        parquet_path=DEFAULT_DATA_PATH,
        ff48_path=DEFAULT_FF48_PATH,
        start_date=_WINDOW_START,
        end_date=_WINDOW_END,
    ).sort(["dlycaldt", "permno"])


def _assert_prefix_invariant(
    full_df: pl.DataFrame,
    trunc_df: pl.DataFrame,
    t_star: date,
    float_cols: tuple[str, ...] = _FLOAT_CHECK_COLS,
    exact_cols: tuple[str, ...] = _EXACT_CHECK_COLS,
    rtol: float = 1e-12,
    atol: float = 1e-12,
) -> None:
    """Assert exact prefix equality for all t <= t_star."""
    lhs = full_df.filter(pl.col("dlycaldt") <= t_star).sort(["dlycaldt", "permno"])
    rhs = trunc_df.filter(pl.col("dlycaldt") <= t_star).sort(["dlycaldt", "permno"])

    assert len(lhs) == len(rhs), f"Row count mismatch at t*={t_star}: full={len(lhs)} vs trunc={len(rhs)}"
    assert len(lhs) > 0, f"Empty prefix at t*={t_star}"

    for c in exact_cols:
        assert lhs[c].equals(rhs[c]), f"Exact mismatch in column '{c}' at t*={t_star}"

    for c in float_cols:
        a = np.asarray(lhs[c].cast(pl.Float64).fill_nan(None).to_numpy(), dtype=np.float64)
        b = np.asarray(rhs[c].cast(pl.Float64).fill_nan(None).to_numpy(), dtype=np.float64)
        np.testing.assert_allclose(
            a,
            b,
            rtol=rtol,
            atol=atol,
            equal_nan=True,
            err_msg=f"Prefix-invariance violated in '{c}' at t*={t_star}",
        )


def test_prefix_invariance_5_dates(full_window_panel: pl.DataFrame) -> None:
    """Primary Section 8.2 test: rebuild from scratch on 5 truncated raw histories."""
    for t_star in _TRUNCATION_DATES:
        trunc_panel = run_phase1_features_and_exposures(
            parquet_path=DEFAULT_DATA_PATH,
            ff48_path=DEFAULT_FF48_PATH,
            start_date=_WINDOW_START,
            end_date=t_star,
        )
        _assert_prefix_invariant(full_window_panel, trunc_panel, t_star=t_star)


def test_planted_leak_fails_prefix_invariance() -> None:
    """Planted-leak assertion: 1-day look-ahead MUST trigger prefix-invariance failure."""
    t_star = date(2001, 6, 29)
    sub_start = date(2001, 6, 1)
    sub_end = date(2001, 7, 10)
    pnos = [10001, 10107, 14593]  # small subset for speed

    def build_with_leak(end_dt: date) -> pl.DataFrame:
        df = load_and_clean_ciz(
            DEFAULT_DATA_PATH,
            start_date=sub_start,
            end_date=end_dt,
            permnos=pnos,
        )
        return df.sort(["permno", "dlycaldt"]).with_columns(
            pl.col("dlyret_clean").shift(-1).over("permno").alias("leaky_feat")
        )

    full_leaky = build_with_leak(sub_end)
    trunc_leaky = build_with_leak(t_star)

    with pytest.raises(AssertionError, match="leaky_feat"):
        _assert_prefix_invariant(
            full_leaky,
            trunc_leaky,
            t_star=t_star,
            float_cols=("leaky_feat",),
            exact_cols=("permno", "dlycaldt"),
        )


def test_label_shuffle_ic_within_null_band(full_window_panel: pl.DataFrame) -> None:
    """Secondary Section 8.2 check: 200 fixed seeds (incl. 2026); |mean(z)| < 3/sqrt(200) and share(|z|>2) < 10%."""
    df_clean = load_and_clean_ciz(
        DEFAULT_DATA_PATH,
        start_date=_WINDOW_START,
        end_date=_WINDOW_END,
    )
    keys = full_window_panel.select(["permno", "dlycaldt"])
    fwd = compute_forward_returns(df_clean, horizon=5, target_keys=keys)
    panel = full_window_panel.join(fwd, on=["permno", "dlycaldt"], how="left")
    res_panel, res_stats = residualize_and_build_targets(panel, horizon=5)

    assert res_stats["max_orth_err"] < 1e-8
    assert res_stats["max_dollar_err"] < 1e-9

    valid = (
        res_panel.filter(
            pl.col("in_universe")
            & pl.col("r_res").is_not_null()
            & pl.col("gr_ret_5d").is_not_null()
        )
        .select(["dlycaldt", "gr_ret_5d", "r_res"])
        .sort("dlycaldt")
    )

    dates = valid["dlycaldt"].to_numpy()
    feat = valid["gr_ret_5d"].to_numpy()
    y = valid["r_res"].to_numpy()

    boundaries = [0]
    if len(dates) > 1:
        boundaries.extend((np.flatnonzero(dates[1:] != dates[:-1]) + 1).tolist())
    boundaries.append(len(dates))

    # Pre-rank and normalize each cross-section once (exact Spearman equivalence)
    days_f: list[np.ndarray] = []
    days_y: list[np.ndarray] = []
    total_obs = 0
    for i in range(len(boundaries) - 1):
        s = boundaries[i]
        e = boundaries[i + 1]
        if e - s < 20:
            continue
        rf = rankdata(feat[s:e])
        ry = rankdata(y[s:e])
        rf = rf - rf.mean()
        ry = ry - ry.mean()
        nf = float(np.linalg.norm(rf))
        ny = float(np.linalg.norm(ry))
        if nf > 0.0 and ny > 0.0:
            days_f.append(rf / nf)
            days_y.append(ry / ny)
            total_obs += e - s

    n_days = len(days_f)
    assert n_days > 100
    sqrt_nt = float(np.sqrt(total_obs))

    # 200 fixed seeds starting at 2026 (preserving seed 2026 without cherry-picking)
    seeds = range(2026, 2226)
    z_scores = np.empty(len(seeds), dtype=np.float64)
    for k, seed in enumerate(seeds):
        rng = np.random.default_rng(seed)
        ic_sum = 0.0
        for rf, ry in zip(days_f, days_y):
            perm_y = rng.permutation(ry)
            ic_sum += float(np.dot(rf, perm_y))
        mean_ic = ic_sum / float(n_days)
        z_scores[k] = mean_ic * sqrt_nt

    mean_z = float(np.mean(z_scores))
    share_gt_2 = float(np.mean(np.abs(z_scores) > 2.0))
    bound = 3.0 / float(np.sqrt(len(seeds)))
    print(
        f"\n[label-shuffle 200 seeds] mean_z={mean_z:+.4f} (bound=+/-{bound:.4f}), "
        f"share(|z|>2)={share_gt_2:.3%}, seed_2026_z={z_scores[0]:+.4f}"
    )
    assert abs(mean_z) < bound, f"Mean z {mean_z:+.4f} exceeds +/-{bound:.4f}"
    assert share_gt_2 < 0.10, f"Share |z|>2 is {share_gt_2:.3%} >= 10%"


# ---- Phase 1.5 Mandatory Leakage Tests (Compustat & Short Interest, strictly < 2018-01-01) ----

_P15_START = date(2002, 1, 1)
_P15_END = date(2008, 6, 30)
_P15_TRUNC_DATES = (
    date(2003, 6, 30),
    date(2004, 12, 31),
    date(2005, 9, 30),
    date(2006, 12, 29),
    date(2007, 12, 31),
)
_P15_FLOAT_COLS = (
    *COMP_RAW_FEATURE_COLUMNS,
    *[f"gr_{c}" for c in COMP_RAW_FEATURE_COLUMNS],
    *SHORTINT_RAW_FEATURE_COLUMNS,
    *[f"gr_{c}" for c in SHORTINT_RAW_FEATURE_COLUMNS],
)
_P15_EXACT_COLS = (
    "permno",
    "dlycaldt",
    "has_shortint",
    "htb_shortint",
)


def test_phase1_5_prefix_invariance_5_dates() -> None:
    """Primary Phase 1.5 test: truncate CRSP, Compustat, and Short Interest at 5 dates < 2018."""
    full_df = run_phase1_5_features_and_exposures(
        parquet_path=DEFAULT_DATA_PATH,
        ff48_path=DEFAULT_FF48_PATH,
        ccm_path=DEFAULT_CCM_PATH,
        fundq_path=DEFAULT_FUNDQ_PATH,
        shortint_path=DEFAULT_SHORTINT_PATH,
        start_date=_P15_START,
        end_date=_P15_END,
        allow_locked_test=False,
    ).sort(["dlycaldt", "permno"])

    for t_star in _P15_TRUNC_DATES:
        trunc_df = run_phase1_5_features_and_exposures(
            parquet_path=DEFAULT_DATA_PATH,
            ff48_path=DEFAULT_FF48_PATH,
            ccm_path=DEFAULT_CCM_PATH,
            fundq_path=DEFAULT_FUNDQ_PATH,
            shortint_path=DEFAULT_SHORTINT_PATH,
            start_date=_P15_START,
            end_date=t_star,
            allow_locked_test=False,
        ).sort(["dlycaldt", "permno"])
        _assert_prefix_invariant(
            full_df,
            trunc_df,
            t_star=t_star,
            float_cols=_P15_FLOAT_COLS,
            exact_cols=_P15_EXACT_COLS,
            rtol=1e-12,
            atol=1e-12,
        )


def test_phase1_5_planted_leak_compustat_datadate() -> None:
    """Planted leak: aligning fundq on datadate instead of rdq+1td MUST fail prefix-invariance."""
    t_star = date(2005, 6, 30)
    sub_start = date(2003, 1, 1)
    sub_end = date(2005, 9, 30)

    full_leaky = run_phase1_5_features_and_exposures(
        parquet_path=DEFAULT_DATA_PATH,
        ff48_path=DEFAULT_FF48_PATH,
        ccm_path=DEFAULT_CCM_PATH,
        fundq_path=DEFAULT_FUNDQ_PATH,
        shortint_path=DEFAULT_SHORTINT_PATH,
        start_date=sub_start,
        end_date=sub_end,
        allow_locked_test=False,
        leak_align_datadate=True,
    )
    # Truncate raw fundq to filings genuinely announced on/before t_star (true PIT availability)
    fq_pit_avail = pl.scan_parquet(str(DEFAULT_FUNDQ_PATH)).filter(
        (pl.col("datadate") <= t_star)
        & (
            (pl.col("rdq").is_not_null() & (pl.col("rdq") < t_star))
            | (pl.col("rdq").is_null() & ((pl.col("datadate") + timedelta(days=90)) <= t_star))
        )
    ).collect()
    trunc_df = run_phase1_5_features_and_exposures(
        parquet_path=DEFAULT_DATA_PATH,
        ff48_path=DEFAULT_FF48_PATH,
        ccm_path=DEFAULT_CCM_PATH,
        fundq_path=DEFAULT_FUNDQ_PATH,
        shortint_path=DEFAULT_SHORTINT_PATH,
        start_date=sub_start,
        end_date=t_star,
        allow_locked_test=False,
        leak_align_datadate=True,
        fundq_df_override=fq_pit_avail,
    )
    with pytest.raises(AssertionError):
        _assert_prefix_invariant(
            full_leaky,
            trunc_df,
            t_star=t_star,
            float_cols=("bm", "gpa", "roa"),
            exact_cols=("permno", "dlycaldt"),
        )


def test_phase1_5_planted_leak_shortint_no_lag() -> None:
    """Planted leak: removing +10 trading day Short Interest lag MUST fail prefix-invariance."""
    # 2005-06-20 falls strictly between mid-month settlement 2005-06-15 and dissemination 2005-06-29
    t_star = date(2005, 6, 20)
    sub_start = date(2003, 1, 1)
    sub_end = date(2005, 7, 31)

    cal_full = (
        pl.scan_parquet(str(DEFAULT_DATA_PATH))
        .filter((pl.col("dlycaldt") >= sub_start) & (pl.col("dlycaldt") <= sub_end))
        .select("dlycaldt")
        .unique()
        .sort("dlycaldt")
        .collect()["dlycaldt"]
        .to_physical()
        .to_numpy()
        .astype(np.int32)
    )
    t_star_int = int(pl.Series([t_star], dtype=pl.Date).to_physical().item())

    # Full run with leak (lag=0)
    full_leaky = run_phase1_5_features_and_exposures(
        parquet_path=DEFAULT_DATA_PATH,
        ff48_path=DEFAULT_FF48_PATH,
        ccm_path=DEFAULT_CCM_PATH,
        fundq_path=DEFAULT_FUNDQ_PATH,
        shortint_path=DEFAULT_SHORTINT_PATH,
        start_date=sub_start,
        end_date=sub_end,
        allow_locked_test=False,
        shortint_lag_days=0,
    )
    # Truncate raw shortint to reports genuinely disseminated by t_star (datadate + 10td <= t_star)
    si_all = (
        pl.scan_parquet(str(DEFAULT_SHORTINT_PATH))
        .select(["gvkey", "iid", "datadate", "shortint"])
        .filter(pl.col("datadate") <= t_star)
        .collect()
    )
    eff_int = shift_dates_by_trading_days(
        si_all["datadate"].to_physical().to_numpy().astype(np.int32),
        cal_full,
        n_days=10,
    )
    si_pit_avail = si_all.filter(pl.Series((eff_int >= 0) & (eff_int <= t_star_int)))
    trunc_df = run_phase1_5_features_and_exposures(
        parquet_path=DEFAULT_DATA_PATH,
        ff48_path=DEFAULT_FF48_PATH,
        ccm_path=DEFAULT_CCM_PATH,
        fundq_path=DEFAULT_FUNDQ_PATH,
        shortint_path=DEFAULT_SHORTINT_PATH,
        start_date=sub_start,
        end_date=t_star,
        allow_locked_test=False,
        shortint_lag_days=0,
        shortint_df_override=si_pit_avail,
    )
    with pytest.raises(AssertionError):
        _assert_prefix_invariant(
            full_leaky,
            trunc_df,
            t_star=t_star,
            float_cols=("sir", "dtc"),
            exact_cols=("permno", "dlycaldt", "has_shortint"),
        )
