"""Frozen Phase 1 configuration constants per docs/specs/v3_1.md."""

from __future__ import annotations

from datetime import date
from pathlib import Path

# Data asset paths (POSIX symlinks to /Users/doxncwfn/Quant/data/)
DEFAULT_DATA_PATH = Path("data/US.parquet")
DEFAULT_FF48_PATH = Path("data/Siccodes48.txt")
DEFAULT_CCM_PATH = Path("data/ccm_lnkhist.parquet")
DEFAULT_FUNDQ_PATH = Path("data/compustat_fundq_pit.parquet")
DEFAULT_SHORTINT_PATH = Path("data/compustat_shortint.parquet")
DEFAULT_STKDELISTS_PATH = Path("data/stkdelists.parquet")

# Phase 1.5: Compustat & Short Interest strictly PIT parameters
FUNDQ_RDQ_FALLBACK_CAL_DAYS = 90
FUNDQ_STALENESS_CAL_DAYS = 180
SHORTINT_LAG_TRADING_DAYS = 10
SHORTINT_STALENESS_CAL_DAYS = 45
HTB_SHORTINT_QUANTILE = 0.90

COMP_RAW_FEATURE_COLUMNS = (
    "bm",
    "ey",
    "gpa",
    "roa",
    "asset_growth",
    "sales_growth",
    "sue",
)

SHORTINT_RAW_FEATURE_COLUMNS = (
    "sir",
    "dtc",
    "d_sir_1m",
    "d_sir_3m",
)

# Section 1 (Pre-Phase 2 Item 3): Ingest from 1992-01 so 252d history warms up in 1992
# and the active universe starts in early 1993.
START_DATE = date(1992, 1, 1)

# Section 8.1 (Pre-Phase 2 Item 6): Locked test boundary (>= 2018-01-01 blocked in Phase 2 loader)
LOCKED_TEST_START = date(2018, 1, 1)
PHASE2_DEFAULT_END_DATE = date(2017, 12, 31)

# Pre-Phase 2 Item 1: Security & trading status eligibility constants
ELIGIBLE_ISSUER_TYPES = ("ACOR", "CORP")
ELIGIBLE_CONDITIONAL_TYPES = ("RW",)
ELIGIBLE_TRADING_STATUS = ("A",)

# Section 1: Pre-2004 Nasdaq volume adjustment divisors
# References:
#   - Gao & Ritter (2010), "The Marketing of Seasoned Equity Offerings", JFE
#   - Anderson & Dyl (2005), "Market Structure and Trading Volume", JFE
# Breakpoints (applied strictly when effective primary exchange == 'Q'):
#   - Prior to 2001-02-01: divide Nasdaq volume by 2.0 (dealer double-counting)
#   - 2001-02-01 to 2001-12-31: divide by 1.8 (post-SuperSOES / decimalization transition)
#   - 2002-01-01 to 2003-12-31: divide by 1.6 (transitional inter-dealer reporting)
#   - 2004-01-01 onward: divisor 1.0 (no adjustment)
NASDAQ_DIV_CUTOFF_1 = date(2001, 2, 1)
NASDAQ_DIV_CUTOFF_2 = date(2002, 1, 1)
NASDAQ_DIV_CUTOFF_3 = date(2004, 1, 1)
NASDAQ_DIV_PRE_FEB2001 = 2.0
NASDAQ_DIV_FEB_DEC2001 = 1.8
NASDAQ_DIV_2002_2003 = 1.6
NASDAQ_DIV_POST_2003 = 1.0

# Section 1 (Pre-Phase 2 Item 2): Performance-only delisting return fallback
# Imputed ONLY when dlyret is NULL on a performance-related delisting (CIZ -> legacy SIZ 500-599).
DELIST_FALLBACK_NYSE_AMEX = -0.30
DELIST_FALLBACK_NASDAQ = -0.55
DELIST_STRESS_RETURN = -1.00

# CIZ delisting action/reason code mapping to legacy SIZ 500-599 (performance-related)
# Non-performance reasons (MER, GEX) are intentionally excluded.
CIZ_PERF_DELACTION_TYPES = ("GDR", "GLI", "LOS")
CIZ_PERF_DELREASON_TYPES = (
    "FING",  # Financial / failure to meet listing standards
    "INSC",  # Insufficient capital / assets / surplus
    "LP",    # Low price
    "DELQ",  # Delinquent filing
    "BKPY",  # Bankruptcy / Chapter 7 or 11
    "CORQ",  # Corporate governance / requirement failure
    "INSF",  # Insufficient float / stockholders
    "MTMK",  # Market value / market makers
    "MVOT",  # Market value other
    "SHLD",  # Insufficient shareholders
    "PUBI",  # Public interest / regulatory
    "EQRQ",  # Equity requirement
    "FARG",  # Filing / audit requirement
    "DERE",  # Deregistration
    "FDCV",  # Filing delinquency / conversion
    "SERQ",  # Security requirement
    "MVB",   # Market value below minimum
    "VIO",   # Violation of listing rules
    "MVPAC", # Market value / price
)

# Section 2: Point-in-time universe & hysteresis buffer
MIN_RAW_PRICE = 5.0
MIN_HISTORY_DAYS = 252
ADV_WINDOW = 20
ENTRY_RANK = 1000
EXIT_RANK = 1200

# Section 2.5: Hard-to-Borrow (HTB) short-only screen
HTB_MKTCAP_QUANTILE = 0.10
HTB_VOL_ANN_THRESHOLD = 0.80
HTB_ADV_MIN = 2_000_000.0

# Section 3: Return / volatility / microstructure windows
RETURN_WINDOWS = (1, 5, 10, 20, 60)
MOM_12_2_WINDOW = 231  # t-252 to t-21 inclusive (231 trading-day compounding span)
MOM_12_2_LAG = 21
VOL_WINDOWS = (5, 20, 60)
PARKINSON_WINDOW = 20
AMIHUD_WINDOW = 20
CS_SPREAD_WINDOW = 20
TRADING_DAYS_PER_YEAR = 252.0

# Section 4: Tradable label & exposure windows
HORIZON = 5
BETA_WINDOW = 252
BETA_MIN_OBS = 126
SIGMA_RES_WINDOW = 60
WINSOR_LOWER_Q = 0.01
WINSOR_UPPER_Q = 0.99

# Section 1: Required CRSP CIZ (dsf_v2) columns (projection pushdown)
REQUIRED_CIZ_COLUMNS = (
    "permno",
    "dlycaldt",
    "dlyprevdt",
    "ticker",
    "siccd",
    "sharetype",
    "securitytype",
    "securitysubtype",
    "usincflg",
    "issuertype",
    "primaryexch",
    "conditionaltype",
    "tradingstatusflg",
    "dlyprc",
    "dlyopen",
    "dlyhigh",
    "dlylow",
    "dlyclose",
    "dlybid",
    "dlyask",
    "dlyret",
    "dlyprcflg",
    "dlydelflg",
    "dlyretmissflg",
    "dlyretdurflg",
    "dlydistretflg",
    "dlyvol",
    "shrout",
    "dlycap",
    "dlyprevcap",
    "dlyfacprc",
)

# Phase 2 Step 1 & Step 4: Backtest / Optimizer default cost & borrow parameters
DEFAULT_AUM = 25_000_000.0
DEFAULT_ETA = 0.5
LINEAR_SPREAD_FLOOR = 0.0003  # 3 bps half-spread floor
COMMISSION_RATE = 0.0002      # 2 bps commission
DEFAULT_BORROW_ANNUAL = 0.005 # 50 bps annualized
DEFAULT_PARTICIPATION = 0.05  # 5% of ADV_20

# Section 3: Feature column lists
RAW_FEATURE_COLUMNS = (
    "ret_1d",
    "ret_5d",
    "ret_10d",
    "ret_20d",
    "ret_60d",
    "mom_12_2",
    "ind_rel_1d",
    "ind_rel_5d",
    "ind_rel_20d",
    "ff48_lag_1d",
    "ff48_lag_5d",
    "vol_5d",
    "vol_20d",
    "vol_60d",
    "parkinson_20d",
    "rel_vol",
    "amihud_20d",
    "clv",
    "cs_spread",
)

VSCALED_RETURN_COLUMNS = (
    "ret_1d",
    "ret_5d",
    "ret_10d",
    "ret_20d",
    "ret_60d",
    "mom_12_2",
)
