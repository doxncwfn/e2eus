# e2eus — Point-in-Time Cross-Sectional Alpha & Conic Portfolio Optimization (US Equities, Crypto Perpetuals & China A-Shares)

> **Thesis:** A production-rigor quantitative research framework testing whether public daily/8h OHLCV + accounting/exchange-summary data can sustain alpha net of realistic transaction costs across **US Equities (`src/e2eus`, `1993–2025`)**, **Binance USD-M Perpetuals (`src/crypto`, `2020–2026`)**, and **China A-Shares `CSI 1000` (`src/cn`, `2015–2026`)**. After a full adversarial forensic audit and clean 33-fold re-train (`v2.0a.2`, `0.00e+00` real-data future-shock diff across all 3 markets, `105/105` tests passing), US (`-0.02` Sharpe locked test) and Crypto (`-1.51` clean Vault Sharpe, `-1.95` pre-audit) hit hard structural ceilings, while **China A-Shares `CSI 1000` Long-Only Index-Enhanced (`v2.0a.2`, `track2_mh_eq_e5_l16`, vs causal `CSI 1000` Total Return `bench_ret_tr`)** achieved **`+15.13%/yr`, `IR +3.54`, `DD -3.24%` on Dev** (`-50%` delist stress: `+15.09%/yr`, `IR +3.53`) and **`+7.15%/yr`, `IR +1.38`, `DD -8.62%` on Contaminated Dev** (`indie_3M_k200` `100`-sh lots: **`+7.22%/yr`, `IR +1.36`**; `indie_1M_k200`: `IR +1.25`; `fill_vwap_10M`: **`IR +0.98`**, `-2.06%/yr` VWAP drag) — now deployed for **`2027-01+` forward paper trading** on GitHub Actions (`paper-ledger` branch).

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
| **Crypto Perps** (`H=3`) | `2025-07..2026-12` (*One-Shot Vault, clean*) | Frozen `v1.3` (`df_mkt` + REST Dec fund) | -0.67 | **-1.51** | — | -53.6% | 1.02% | **HARD KILL** |
| **CN `CSI 1000`** (`H=5`, *Index-Enh*) | `2017–2024H1` (*Dev OOS, `13.4x` TO*) | `v1.1` (`LGBM Rank`, `w=0.5%`, `lam=8`) | +14.53%* | **+2.46**† | **+1.83**† | -4.64%‡ | `|β| 0.0003` | **Dev `13/13`** |
| **CN `CSI 1000`** (`H=5`, *Index-Enh*) | `2024-07..2026-12` (*One-Shot Vault*) | Frozen `v1.1` (`+48.2%` vs `+29.5%`) | +7.61%* | **+0.97**† | **+0.73**† | -7.97%‡ | `|β| 0.0002` | **POSITIVE** |
| **CN `CSI 1000`** (`MH`, *Index-Enh*) | `2017–2024H1` (*Dev OOS, clean TR*) | `v2.0a.2` (`51f`, `EMA=5`, `lam=16`) | +15.13%* | **+3.54**† | — | -3.24%‡ | `K=20 PCA` | **FROZEN** |
| **CN `CSI 1000`** (`MH`, *Index-Enh*) | `2024-07..2026-12` (*Contam Dev, TR*) | `v2.0a.2` (`3M +1.36`, `vwap +0.98`) | +7.15%* | **+1.38**† | — | -8.62%‡ | `0 fails` | **PASS `open/3M`** |
| **CN `CSI 1000`** (`MH`, *Paper*) | `2027-01+` (*True Untouched OOS*) | Frozen `v2.0a.2` (GH Actions cron) | — | — | — | — | — | **LIVE** (`paper-ledger`) |

*\*Annualized excess return vs. `bench_ret_tr` (causal lagged-`T-1` cap-weighted CSI 1000 Total Return) for `v2.0a.2`; vs. price-only `SH000852` for legacy `v1.1` · †Net Information Ratio · ‡Max Active Drawdown. `2024-07..2026-12` was unsealed once in `v1.1` and is permanently labeled **Contaminated Dev** for `v2.0a`+; forward paper trading (`2027-01+`) is the true untouched OOS gate. (Pre-audit `v2.0a.1` vs `SH000852` price index showed `+8.88%`, `IR +1.75` CtDev; Crypto Vault pre-audit showed `-1.95` Sharpe due to `can_open`-only exit penalties and missing `2026-12` funding.)*

---

## Flagship Figures

### 1. US Equities (`H = 5`): `2005–2017` Dev (`10.58x` / `8.29x`) vs. `2018–2023` Locked Test (`FAIL`)
![US Equities H=5 Dev vs Locked Test](docs/figures/us/h5_dev_vs_locked_test.png)

### 2. US Equities (`H = 20`): Fixing OLS Outlier Freezes & Short-Tail Concentration (`v4.0 → v4.1`)
![US Equities v4.0 to v4.1 Fixes](docs/figures/us/v4_calibration_and_tail_fix.png)

### 3. Crypto Perps: Step 0 Hygiene Audit (`+2 ms` Jitter & `62` Zombies) & Ex-2021 Reality Check
![Crypto Hygiene Audit and Ex-2021 Reality Check](docs/figures/crypto/hygiene_audit_and_ex2021.png)

### 4. Crypto One-Shot Untouched Vault (`2025-07..2026-12`): Anatomy of a `HARD KILL`
![Crypto One-Shot Vault HARD KILL](docs/figures/crypto/vault_hard_kill.png)

### 5. China A-Shares `CSI 1000` (`v2.0a.1` Frozen, `2017–2026`): Intraday `5m` + Multi-Horizon + Fill/Lot Realism
![China A-Share CSI 1000 v2.0a.1 PnL and Realism](docs/figures/cn/csi1000_v2_0a1_pnl_realism.png)

*(All 5 flagship figures are organized under [docs/figures/](docs/figures/) by track: `us/`, `crypto/`, `cn/`.)*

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
│   ├── crypto/          # Binance USD-M 926-symbol S3 ingest, 41 causal features, WStd, Clarabel backtest
│   └── cn/              # China A-share CSI 1000 Qlib+CryUshio+dwjoeikr, 51f, T+1/limits, live paper
├── tests/
│   ├── us/              # Prefix-invariance, leakage, hygiene, optimizer, TCN, v4.0/v4.1 tests
│   ├── crypto/          # Funding jitter/causality, zombie/gap reset, zero-vol guard, WStd, opt_c tests
│   └── cn/              # Vault lock, limits, T+1, rtol=1e-12 leakage, realism lots, live paper (30 tests)
├── scripts/
│   ├── us/              # Phase 1–4, v4.0, v4.1 runners
│   ├── crypto/          # Phase 1–3, funding patch, v1.0–v1.3, one-shot Vault runners
│   ├── cn/              # Phase 1–4, v1.1, v2.0a/v2.0a.1, Phase 2.5 realism, frozen bundle exporter
│   └── generate_publication_figures.py
├── docs/
│   ├── specs/           # Frozen specs (us/, crypto/, cn/)
│   ├── reports/         # us/, crypto/, cn/, and trial ledgers (.jsonl)
│   └── figures/         # 5 flagship 300 DPI PNGs grouped by track (us/, crypto/, cn/)
└── pyproject.toml
```

---

## Reproducibility & Verification

Requires Python `3.12` and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync

# Run full CN verification suite (36 tests: hygiene, leakage, realism lots, live paper, forensic fixes)
uv run pytest tests/cn/ -v

# Run full Crypto verification suite (17 tests: causality, zombie, df_mkt exit, symmetric delist)
uv run pytest tests/crypto/ -v

# Run full US verification suite (52 tests: hygiene, stkdelists, leakage, optimizer, TCN)
OMP_NUM_THREADS=1 uv run pytest tests/us/ --ignore=tests/us/test_tcn.py -v
OMP_NUM_THREADS=1 uv run pytest tests/us/test_tcn.py -v

# Regenerate all 6 publication figures (300 DPI PNG + SVG) & figure_manifest.json
uv run python scripts/generate_publication_figures.py
```

---

## Data & Licensing Notice

Raw licensed WRDS/CRSP/Compustat datasets (`data/US.parquet`, `compustat_fundq_pit.parquet`, `compustat_shortint.parquet`), bulk Binance S3 caches (`data/crypto/`), and large derived `.parquet`/`.csv` artifacts are **strictly gitignored** and never committed. Only pipeline code, specifications, unit tests, trial ledgers, markdown reports, and publication figures are tracked in git.
