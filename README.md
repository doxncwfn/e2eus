# e2eus — Point-in-Time Cross-Sectional Alpha & Conic Portfolio Optimization (US Equities & Crypto Perpetuals)

> **Thesis:** A production-rigor quantitative research framework testing whether public daily/8h OHLCV + accounting/exchange-summary data can sustain market-neutral alpha net of realistic transaction costs across **US Equities (`src/e2eus`, `1993–2023`)** and **Binance USD-M Perpetuals (`src/crypto`, `2020–2026`)**. Both tracks achieved strong, factor-neutral Dev Sharpe (`+1.74` to `+1.99` US; `+1.45` Crypto) with **zero conic solver failures (`11,500+` bars)**, yet hit hard structural ceilings in modern `2018–2026` out-of-sample regimes—demonstrating why strict PIT verification, bug auditing, and pre-registered kill gates are the true edge.

---

## At-a-Glance Results

| Track | Window & Status | Model / Engine | Gross S | Net S (1x) | Net S (2x) | Max DD | Factor R² | Verdict |
|---|---|---|---:|---:|---:|---:|---:|---|
| **US Equities** (`H=5`) | `2005–2017` (*Dev OOS, `phase2_freeze`*) | LGBM (`is_htb`, **`10.58x`** cum) | +3.45 | **+2.17** | — | -7.5% | — | Dev Peak |
| **US Equities** (`H=5`) | `2005–2017` (*Dev OOS, 58.7x TO*) | LGBM (`htb_si`, `Clarabel`) | +2.74 | **+1.74** | — | -9.1% | 5.49% | Dev PASS |
| **US Equities** (`H=5`) | `2018–2023` (*Locked One-Shot Test*) | Frozen `M_locked=3.0x` | +0.13 | **-0.02** | — | -9.6% | 1.96% | **FAIL** |
| **US Equities** (`H=20`) | `2005–2017` (*Dev*) | `v4.1` (`Rank-IC×MAD`, `0.5%` cap) | +1.88 | **+1.04** | — | -12.5% | — | Dev Ref |
| **US Equities** (`H=20`) | `2018–2023` (*Contaminated Dev*) | `v4.1` (`w_max=0.5%`, `lam>=1`) | +0.97 | **+0.53** | +0.19 | -7.6% | 5.69% | **Frozen (FAIL)** |
| **US Equities** | `2024–2025` (*Untouched Vault*) | *Never read in this study* | — | — | — | — | — | **SEALED** |
| **Crypto Perps** (`H=3`) | `2021–2025H1` (*Dev Full*) | `v1.3` (`LGBM H3`, `WStd`, `opt_c=1.0`) | +2.83 | **+1.45** | +0.77 | -19.9% | 0.10% | Dev `11/13` |
| **Crypto Perps** (`H=3`) | `2022–2025H1` (*Dev Ex-2021*) | `v1.3` (`VIP0 Taker 5bps`, `$100k`) | +2.69 | **+1.32** | +0.63 | -19.9% | 0.10% | `DD/Vol 1.21` |
| **Crypto Perps** (`H=3`) | `2025-07..2026-12` (*One-Shot Vault*) | Frozen `v1.3` (`1,806/0/0/0` opt) | -1.18 | **-1.95** | -1.23 | -58.9% | 1.02% | **HARD KILL** |

---

## Flagship Figures

### 1. US Equities (`H = 5`): `2005–2017` Dev (`10.58x` / `8.29x`) vs. `2018–2023` Locked Test (`FAIL`)
![US Equities H=5 Dev vs Locked Test](docs/figures/fig1_us_h5_dev_tcn_and_locked_test.png)

### 2. US Equities (`H = 20`): Fixing OLS Outlier Freezes & Short-Tail Concentration (`v4.0 → v4.1`)
![US Equities v4.0 to v4.1 Fixes](docs/figures/fig2_us_v4_calibration_and_tail_fix.png)

### 3. Crypto Perps: Step 0 Hygiene Audit (`+2 ms` Jitter & `62` Zombies) & Ex-2021 Reality Check
![Crypto Hygiene Audit and Ex-2021 Reality Check](docs/figures/fig3_crypto_hygiene_audit_and_ex2021.png)

### 4. Crypto One-Shot Untouched Vault (`2025-07..2026-12`): Anatomy of a `HARD KILL`
![Crypto One-Shot Vault HARD KILL](docs/figures/fig5_crypto_vault_hard_kill.png)

*(All 6 figures—including US `H=5` TCN Kill Gate & Locked Test, Crypto Translation Waterfall, and Cross-Market Synthesis—are in [docs/figures/](docs/figures/).)*

---

## Four Real-World Bugs Caught & Verified by CI

1. **`2017–2021` OLS Calibration Freeze (`src/e2eus/calibration.py`):** Single-stock right-tail squeezes flipped trailing OLS slope negative, freezing `cal_beta == 0` on `36.8%` of `2018–2023` days (`86.5%` in `2021`). Replaced with `Robust Rank-IC × MAD` (`2.0%` avg; `0.0%` in `2019`/`2021`).
2. **`2019/2023` Single-Name Short Concentration (`src/e2eus/optimizer.py`):** `w_max = 2.0%` + `lam = 0.25` allowed 10 shorts to cause `-1,412 bps` (`2019`) and `-1,345 bps` (`2023`). Tightening `w_max = 0.50%` + `lam >= 1.0` cut tail losses by `64–70%`.
3. **Binance `+2 ms` Funding Clock Jitter (`src/crypto/ingest.py`):** Raw Binance Vision `fundingRate` timestamps carry `+1..+10 ms` jitter, shifting `18.3%` of `BTCUSDT` settlements forward into bar `t+1`. Fixed with `-60,000 ms` snap (`100.00%` `fc == 1`, verified in `tests/crypto/test_funding_causality.py`).
4. **`62` Zero-Volume Zombie Perps & Mid-History Gaps (`src/crypto/universe.py`):** Delisted perps (`FTTUSDT`: `2,879` flat `1.59` bars) leaked into `in_universe`. Stripped `>= 3`-bar zero-volume runs (`53,247` Dev rows), added `segment_id` resets, and enforced `-50 bps` liquidation penalties—removing `-0.24` to `-0.39` fake Sharpe.

---

## Repository Layout

```text
e2eus/
├── src/
│   ├── e2eus/           # US Equities PIT pipeline, QR labels, calibration, Clarabel optimizer, TCN
│   └── crypto/          # Binance USD-M 926-symbol S3 ingest, 41 causal features, WStd, Clarabel backtest
├── tests/
│   ├── us/              # Prefix-invariance, leakage, hygiene, optimizer, TCN, v4.0/v4.1 tests
│   └── crypto/          # Funding jitter/causality, zombie/gap reset, zero-vol guard, WStd, opt_c tests
├── scripts/
│   ├── us/              # Phase 1–4, v4.0, v4.1 runners
│   ├── crypto/          # Phase 1–3, funding patch, v1.0–v1.3, one-shot Vault runners
│   └── generate_publication_figures.py
├── docs/
│   ├── specs/           # Frozen specs (us/, crypto/)
│   ├── reports/         # us/, crypto/, and trial ledgers (.jsonl)
│   └── figures/         # 6 publication-grade figures (300 DPI PNG + SVG) + figure_manifest.json
└── pyproject.toml
```

---

## Reproducibility & Verification

Requires Python `3.12` and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync

# Run full crypto + US verification suite (25 tests: causality, hygiene, optimizer, WStd, opt_c)
uv run pytest tests/crypto/ tests/us/test_v4_1.py tests/us/test_v4.py tests/us/test_optimizer.py -v

# Regenerate all 6 publication figures (300 DPI PNG + SVG) & figure_manifest.json
uv run python scripts/generate_publication_figures.py
```

---

## Data & Licensing Notice

Raw licensed WRDS/CRSP/Compustat datasets (`data/US.parquet`, `compustat_fundq_pit.parquet`, `compustat_shortint.parquet`), bulk Binance S3 caches (`data/crypto/`), and large derived `.parquet`/`.csv` artifacts are **strictly gitignored** and never committed. Only pipeline code, specifications, unit tests, trial ledgers, markdown reports, and publication figures are tracked in git.
