"""Frozen v1.0 configuration constants for src/crypto (docs/specs/crypto/v1_0.md)."""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

# Data paths (gitignored local cache)
DATA_ROOT = Path("data/crypto")
RAW_DIR = DATA_ROOT / "raw"
CACHE_DIR = DATA_ROOT / "cache"
RAW_PANEL_PATH = CACHE_DIR / "um_8h_raw_2020_2026.parquet"
REPORTS_DIR = Path("docs/reports/crypto")
TRIALS_LOG_PATH = REPORTS_DIR / "trials.jsonl"

# Binance Vision S3 & live REST endpoints
S3_LIST_URL = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
BINANCE_VISION_BASE = "https://data.binance.vision"
FAPI_BASE_URL = "https://fapi.binance.com"

# Temporal boundaries (UTC)
START_DATE = date(2020, 1, 1)
METRICS_START_DATE = date(2020, 9, 1)
DEV_START = datetime(2021, 1, 1, 0, 0, tzinfo=UTC)
DEV_END = datetime(2025, 6, 30, 16, 0, tzinfo=UTC)
VAULT_START = datetime(2025, 7, 1, 0, 0, tzinfo=UTC)

# Bar grid (crypto trades 365 days/year, 3 x 8h bars/day)
BAR_HOURS = 8
BARS_PER_DAY = 3
DAYS_PER_YEAR = 365
BARS_PER_YEAR = DAYS_PER_YEAR * BARS_PER_DAY  # 1095

# Universe hysteresis & short-squeeze guard
MIN_HISTORY_BARS = 90          # 30 days
ADV_WINDOW_BARS = 42           # 14 days
ENTRY_RANK = 60
EXIT_RANK = 80
MIN_ADV_USD = 5_000_000.0
EXIT_ADV_USD = 2_500_000.0
METRICS_DISCOVERY_ADV_USD = 2_000_000.0
DELIST_GAP_DAYS = 7

# Short-squeeze exclusion guard (block new shorts)
SQUEEZE_RET_24H_MAX = 0.40
SQUEEZE_FUNDING_8H_MIN = -0.0050  # -50 bps per 8h

# Execution & cost parameters (Indie $100k, VIP0 taker primary)
DEFAULT_AUM = 100_000.0
TAKER_FEE = 0.0005             # 5 bps
MAKER_FEE = 0.0002             # 2 bps
SPREAD_FLOOR = 0.0001          # 1 bps half-spread floor
DEFAULT_ETA = 0.5              # sqrt impact multiplier
DELIST_STRESS_PENALTY = 0.005  # -50 bps conservative delist exit penalty
W_MAX = 0.03
MAX_GROSS_LEV = 2.0
MAX_PARTICIPATION = 0.02       # 2% of 8h quote volume

# Exposure / residualization windows (bars)
BETA_WINDOW_BARS = 90          # 30 days
BETA_MIN_OBS = 45              # 15 days
VOL_WINDOW_BARS = 42           # 14 days
HUBER_CLIP = 4.0

# Stablecoin / FX / commodity / index pegs excluded from cross-sectional universe
EXCLUDED_SYMBOLS: frozenset[str] = frozenset(
    {
        "USDCUSDT",
        "FDUSDUSDT",
        "TUSDUSDT",
        "BUSDUSDT",
        "USDPUSDT",
        "EURUSDT",
        "PAXGUSDT",
        "XAUUSDT",
        "XAGUSDT",
        "BTCDOMUSDT",
        "DEFIUSDT",
        "FOOTBALLUSDT",
        "BLUEBIRDUSDT",
        "BNXUSDT",
    }
)

# Feature taxonomy (41 strictly causal features across 5 orthogonal families)
CARRY_FEATURES: tuple[str, ...] = (
    "funding_8h",
    "funding_24h",
    "funding_72h",
    "funding_7d",
    "funding_mom_24h_7d",
    "funding_z_30d",
    "funding_minus_basis",
    "funding_interval_count_24h",
)

BASIS_FEATURES: tuple[str, ...] = (
    "basis_8h",
    "basis_24h",
    "basis_7d",
    "basis_vol_7d",
    "basis_mom_24h_7d",
)

POSITIONING_FEATURES: tuple[str, ...] = (
    "log_oi_usd",
    "d_oi_8h",
    "d_oi_24h",
    "d_oi_72h",
    "d_oi_7d",
    "oi_to_vol_24h",
    "price_x_oi_24h",
    "top_pos_ls",
    "d_top_pos_ls_24h",
    "smart_minus_retail_ls",
)

ORDERFLOW_FEATURES: tuple[str, ...] = (
    "taker_buy_ratio_8h",
    "taker_buy_ratio_24h",
    "taker_buy_ratio_72h",
    "vol_imb_24h",
    "d_taker_ls_24h",
    "trade_intensity_14d",
    "amihud_14d",
    "parkinson_vol_7d",
)

MOMENTUM_FEATURES: tuple[str, ...] = (
    "ret_8h",
    "ret_24h",
    "ret_72h",
    "ret_7d",
    "ret_14d",
    "ret_30d",
    "btc_res_mom_7d",
    "btc_res_mom_14d",
    "idio_vol_14d",
    "ret_skew_14d",
)

ALL_FEATURES: tuple[str, ...] = (
    CARRY_FEATURES
    + BASIS_FEATURES
    + POSITIONING_FEATURES
    + ORDERFLOW_FEATURES
    + MOMENTUM_FEATURES
)
assert len(ALL_FEATURES) == 41, f"Expected 41 features, got {len(ALL_FEATURES)}"

FEATURE_GROUPS: dict[str, tuple[str, ...]] = {
    "carry": CARRY_FEATURES,
    "basis": BASIS_FEATURES,
    "positioning": POSITIONING_FEATURES,
    "orderflow": ORDERFLOW_FEATURES,
    "momentum": MOMENTUM_FEATURES,
}
