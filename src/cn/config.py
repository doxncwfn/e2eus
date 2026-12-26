"""Frozen v1.0 configuration constants for src/cn (docs/specs/cn/v1_0.md)."""

from __future__ import annotations

from datetime import date
from pathlib import Path

# Data paths (gitignored local cache)
DATA_ROOT = Path("data/cn")
RAW_DIR = DATA_ROOT / "raw"
QLIB_DIR = RAW_DIR / "qlib"
QLIB_BIN_DIR = QLIB_DIR / "qlib_bin"
BAO_DIR = RAW_DIR / "baostock"
BAO_DAILY_DIR = BAO_DIR / "daily"
BAO_INDUSTRY_PATH = BAO_DIR / "industry_pit.parquet"
CSI1000_WEIGHTS_PATH = RAW_DIR / "csi1000_weights.parquet"
CACHE_DIR = DATA_ROOT / "cache"
RAW_PANEL_PATH = CACHE_DIR / "cn_daily_raw_2014_2026.parquet"
BENCHMARK_PATH = CACHE_DIR / "sh000852_2014_2026.parquet"
DEV_PANEL_H5_PATH = CACHE_DIR / "cn_dev_panel_h5.parquet"
REPORTS_DIR = Path("docs/reports/cn")
TRIALS_LOG_PATH = REPORTS_DIR / "trials.jsonl"

# Upstream URLs
QLIB_RELEASE_BASE = "https://github.com/chenditc/investment_data/releases/latest/download"
DOLTHUB_SQL_URL = "https://www.dolthub.com/api/v1alpha1/chenditc/investment_data/master"

# Temporal boundaries (SSE trading calendar)
WARMUP_START = date(2014, 1, 2)
CSI1000_LAUNCH = date(2015, 5, 29)  # first full 1,000-constituent snapshot (2014-10..2015-04 had only 3 stray rows)
DEV_START = date(2015, 6, 1)
ML_OOS_START = date(2017, 1, 1)
DEV_END = date(2024, 6, 30)
VAULT_START = date(2024, 7, 1)
FETCH_END_DATE = date(2026, 12, 25)

# Market & annualization constants
TRADING_DAYS_PER_YEAR = 242
DEFAULT_HORIZON = 5
BENCHMARK_SYMBOL = "SH000852"
BENCHMARK_INDEX_CODE = "000852.SH"
BENCHMARK_BAO_CODE = "sh.000852"
CANARY_DELISTED: tuple[str, ...] = (
    "SH600005",
    "SH600074",
    "SH600614",
    "SZ000018",
    "SZ002260",
)

# Universe & microstructure
MIN_LISTING_DAYS = 60
MIN_ADV_20_RMB = 20_000_000.0
DELIST_STRESS_PENALTY = 0.005  # -50 bps base delisting liquidation penalty
DELIST_GAP_DAYS = 15           # calendar days before dataset end to treat final bar as terminal
CHINEXT_REFORM_DATE = date(2020, 8, 24)
WEIGHT_FALLBACK_GAP_DAYS = 45

# Execution & asymmetric cost model
DEFAULT_AUM = 10_000_000.0     # 10M RMB
COMMISSION_RATE = 0.0002       # 2 bps each way
STAMP_CUT_DATE = date(2023, 8, 28)
STAMP_PRE = 0.0010             # 10 bps sell-only pre-2023-08-28
STAMP_POST = 0.0005            # 5 bps sell-only on/after 2023-08-28
SPREAD_FLOOR = 0.0003          # 3 bps half-spread floor
DEFAULT_ETA = 0.5              # sqrt market impact multiplier
MAX_ACTIVE_WEIGHT = 0.01       # +/- 1.0% per stock
MAX_INDUSTRY_ACTIVE = 0.02     # +/- 2.0% CSRC-L1 active weight
MAX_SIZE_ACTIVE = 0.15
MAX_BETA_ACTIVE = 0.10
MAX_PARTICIPATION = 0.05       # 5% of ADV_20 RMB

# Exposure & target windows
BETA_WINDOW_DAYS = 252
BETA_MIN_OBS = 60
VOL_60_WINDOW = 60
VOL_20_WINDOW = 20
HUBER_CLIP = 4.0

# 36 strictly causal A-share features across 5 orthogonal families (Pure Qlib + CSI1000 weights v1.0)
REVERSAL_FEATURES: tuple[str, ...] = (
    "ret_1d",
    "ret_3d",
    "ret_5d",
    "ret_10d",
    "ret_20d",
    "ret_60d",
    "ret_120_20d",
    "overnight_ret_5d",
    "intraday_ret_5d",
    "res_mom_20d",
)

TURNOVER_FEATURES: tuple[str, ...] = (
    "turn_5d",
    "turn_20d",
    "turn_ratio_5_20",
    "turn_vol_20d",
    "log_adv_20d",
    "amihud_20d",
    "vol_price_corr_20d",
    "vwap_close_ratio_5d",
    "vwap_open_ratio_5d",
    "smart_money_proxy_20d",
)

VOL_FEATURES: tuple[str, ...] = (
    "vol_20d",
    "vol_60d",
    "vol_ratio_20_60",
    "idio_vol_20d",
    "parkinson_vol_20d",
    "ret_skew_20d",
    "max_ret_20d",
    "downside_vol_ratio_20d",
)

MICRO_FEATURES: tuple[str, ...] = (
    "limit_up_cnt_20d",
    "limit_down_cnt_20d",
    "dist_to_high_20d",
    "upper_shadow_5d",
    "lower_shadow_5d",
    "close_pos_in_bar_5d",
)

SIZE_FEATURES: tuple[str, ...] = (
    "log_float_mktcap",
    "size_x_mom_20d",
)

ALL_FEATURES: tuple[str, ...] = (
    REVERSAL_FEATURES
    + TURNOVER_FEATURES
    + VOL_FEATURES
    + MICRO_FEATURES
    + SIZE_FEATURES
)
assert len(ALL_FEATURES) == 36, f"Expected 36 features, got {len(ALL_FEATURES)}"

FEATURE_GROUPS: dict[str, tuple[str, ...]] = {
    "reversal": REVERSAL_FEATURES,
    "turnover": TURNOVER_FEATURES,
    "volatility": VOL_FEATURES,
    "microstructure": MICRO_FEATURES,
    "size": SIZE_FEATURES,
}

# ---------------------------------------------------------------------------
# v2.0a Zero-Token Survivorship-Free Paths & Intraday 5m Constants
# (Appended without altering any frozen v1.0/v1.1 constants)
# ---------------------------------------------------------------------------
VALUATION_PIT_PATH = CACHE_DIR / "cn_valuation_pit_2014_2026.parquet"
STOCK_BASIC_PATH = CACHE_DIR / "cn_stock_basic_2026.parquet"
INTRADAY_5M_PATH = CACHE_DIR / "cn_intraday_5m_features_2014_2026.parquet"
INTRADAY_MANIFEST_PATH = CACHE_DIR / "dwjoeikr_ingest_manifest.json"

CRYUSHIO_HF_BASE = "https://huggingface.co/datasets/CryUshio/ashare-market-base/resolve/main"
DWJOEIKR_HF_BASE = "https://huggingface.co/datasets/dwjoeikr/cn-ashare-1min/resolve/main"
DWJOEIKR_HF_API = "https://huggingface.co/api/datasets/dwjoeikr/cn-ashare-1min/tree/main"

INTRADAY_RAW_FEATURES: tuple[str, ...] = (
    "open_30m_ret",
    "close_30m_ret",
    "midday_ret",
    "intraday_rv_5m",
    "intraday_rv_jump",
    "first_30m_vol_share",
    "afternoon_vol_share",
    "vwap_skew_5m",
    "signed_vol_imb_5m",
    "close_to_vwap_last30m",
)
INTRADAY_MA5_SOURCES: tuple[str, ...] = (
    "open_30m_ret",
    "close_30m_ret",
    "intraday_rv_jump",
    "afternoon_vol_share",
    "signed_vol_imb_5m",
)
INTRADAY_MA5_FEATURES: tuple[str, ...] = tuple(f"{c}_ma5" for c in INTRADAY_MA5_SOURCES)
INTRADAY_FEATURES: tuple[str, ...] = INTRADAY_RAW_FEATURES + INTRADAY_MA5_FEATURES
assert len(INTRADAY_FEATURES) == 15, f"Expected 15 intraday features, got {len(INTRADAY_FEATURES)}"
